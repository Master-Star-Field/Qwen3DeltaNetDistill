import numpy as np
import scipy.linalg

import torch
from torch import nn

from occ_distill.data.prepare import load_records
from occ_distill.models.blocks import State, narrow_block, block_forward, masks_and_rope
from occ_distill.runtime.events import ROOT, emit, status, atomic_json


def strong_rrqr(gram, keep=64, threshold=1.5, max_swaps=20):
    values, vectors = np.linalg.eigh(gram.astype(np.float64))
    matrix = np.sqrt(np.maximum(values, 0))[:, None] * vectors.T
    _, triangular, permutation = scipy.linalg.qr(matrix, mode="economic", pivoting=True)
    metric = float("inf")
    swaps = 0

    for iteration in range(max_swaps + 1):
        a = triangular[:keep, :keep]
        b = triangular[:keep, keep:]

        if np.min(np.abs(np.diag(a))) < 1e-12:
            break

        dependence = scipy.linalg.solve_triangular(a, b)
        inverse_rows = scipy.linalg.solve_triangular(a, np.eye(keep))
        gamma = np.linalg.norm(triangular[keep:, keep:], axis=0)
        rho = np.sqrt(dependence**2 + np.outer(np.linalg.norm(inverse_rows, axis=1), gamma) ** 2)
        metric = float(rho.max())

        if metric <= threshold or iteration == max_swaps:
            break

        left, right = np.unravel_index(rho.argmax(), rho.shape)
        right += keep
        permutation[left], permutation[right] = permutation[right], permutation[left]
        _, triangular = scipy.linalg.qr(matrix[:, permutation], mode="economic")
        swaps += 1

    return np.sort(permutation[:keep]).copy(), {
        "max_metric": metric,
        "swaps": swaps,
        "threshold": threshold,
    }


@torch.no_grad()
def collect(teacher):
    status(
        "Collecting initialization statistics",
        message="32K tokens, all three blocks at all eight placements",
    )
    directory = ROOT / "data/calibration-cache"
    directory.mkdir(parents=True, exist_ok=True)
    stats, hooks = {}, []
    current_post = {}

    for layer_idx, layer in enumerate(teacher.layers):
        if layer.block_type != "linear_attention":
            continue

        stats[layer_idx] = {
            "qk": torch.zeros(16, 128, 128, device="cuda"),
            "value": torch.zeros(4096, device="cuda"),
            "ffn": torch.zeros(9216, device="cuda"),
        }

        def qk_hook(q, k, index=layer_idx):
            q = q.reshape(-1, 16, 128).transpose(0, 1).float()
            k = k.reshape(-1, 16, 128).transpose(0, 1).float()
            stats[index]["qk"].add_(q.transpose(1, 2) @ q + k.transpose(1, 2) @ k)

        def value_hook(module, args, index=layer_idx):
            stats[index]["value"].add_(args[0].reshape(-1, 4096).float().square().sum(0))

        def ffn_hook(module, args, index=layer_idx):
            stats[index]["ffn"].add_(args[0].reshape(-1, 9216).float().square().sum(0))

        def post_hook(module, args, index=layer_idx):
            current_post[index] = args[0].detach()

        layer.linear_attn.collect_qk = qk_hook
        hooks.extend(
            [
                layer.linear_attn.out_proj.register_forward_pre_hook(value_hook),
                layer.mlp.down_proj.register_forward_pre_hook(ffn_hook),
                layer.post_attention_layernorm.register_forward_pre_hook(post_hook),
            ]
        )

    for record_idx, record in enumerate(load_records("calibration")):
        ids = torch.tensor([record["ids"]], device="cuda")
        lengths = torch.tensor([ids.shape[1]], device="cuda")
        state = State()
        saved = [[] for _ in range(8)]

        for offset in range(0, ids.shape[1], 2048):
            hidden, valid, attention, rope = masks_and_rope(
                teacher, ids[:, offset : offset + 2048], lengths, offset
            )

            for group in range(8):
                entry = {"x": hidden.cpu(), "post": [], "out": []}

                for within in range(3):
                    idx = 4 * group + within
                    hidden = block_forward(
                        teacher.layers[idx], hidden, state, valid, attention, rope
                    )
                    entry["post"].append(current_post[idx].cpu())
                    entry["out"].append(hidden.cpu())

                saved[group].append(entry)

                if group < 7:
                    hidden = block_forward(
                        teacher.layers[4 * group + 3], hidden, state, valid, attention, rope
                    )

            state.detach()

        for group in range(8):
            path = directory / f"group-{group}"
            path.mkdir(exist_ok=True)
            torch.save(saved[group], path / f"record-{record_idx:05d}.pt")

        emit("calibration_sequence", record=record_idx, tokens=ids.numel())

    for hook in hooks:
        hook.remove()

    for layer in teacher.layers:
        if layer.block_type == "linear_attention":
            layer.linear_attn.collect_qk = None

    torch.save(
        {
            index: {name: value.cpu() for name, value in item.items()}
            for index, item in stats.items()
        },
        directory / "stats.pt",
    )
    (directory / "READY").touch()

    return stats


class Fit:
    def __init__(self, matrix):
        self.matrix = matrix
        width = matrix.in_features
        self.gram = torch.zeros(width, width, device="cuda", dtype=torch.float32)
        self.cross = torch.zeros(width, matrix.out_features, device="cuda", dtype=torch.float32)
        self.count = 0

    def add(self, features, target):
        u = features.reshape(-1, self.matrix.in_features).float()
        y = target.reshape(-1, self.matrix.out_features).float()
        self.gram.addmm_(u.T, u)
        self.cross.addmm_(u.T, y)
        self.count += u.shape[0]

    def solve(self):
        regularizer = max(0.001 * float(self.gram.diag().mean()), 1e-8)
        matrix = self.gram.double()
        rhs = self.cross.double() - matrix @ self.matrix.weight.T.double()
        matrix.diagonal().add_(regularizer)
        factor = torch.linalg.cholesky(matrix)
        correction = torch.cholesky_solve(rhs, factor)
        residual = float((matrix @ correction - rhs).norm() / rhs.norm().clamp_min(1e-12))
        self.matrix.weight.add_(correction.T.float())
        assert torch.isfinite(self.matrix.weight).all()

        return {"lambda": regularizer, "solve_relative_residual": residual, "tokens": self.count}


@torch.no_grad()
def compensate(block, records, within):
    captured = {}

    def features(name):
        def hook(module, args):
            captured[name] = args[0]

        return hook

    hooks = [
        block.linear_attn.out_proj.register_forward_pre_hook(features("gdn")),
        block.mlp.down_proj.register_forward_pre_hook(features("ffn")),
        block.post_attention_layernorm.register_forward_pre_hook(features("post")),
    ]
    reports = {}

    for stage, matrix in [("gdn", block.linear_attn.out_proj), ("ffn", block.mlp.down_proj)]:
        fit = Fit(matrix)

        for sequence in records:
            state = State()

            for chunk in sequence:
                x = chunk["actual"].cuda()
                valid = torch.ones(x.shape[:2], device="cuda", dtype=torch.bool)

                with torch.autocast("cuda", dtype=torch.bfloat16):
                    block_forward(block, x, state, valid)

                if stage == "gdn":
                    target = chunk["post"][within].cuda().float() - x.float()
                else:
                    target = chunk["out"][within].cuda().float() - captured["post"].float()

                fit.add(captured[stage], target)
                state.detach()

        reports[stage] = fit.solve()
        del fit

    squared, denominator = 0.0, 0.0

    for sequence in records:
        state = State()

        for chunk in sequence:
            x = chunk["actual"].cuda()
            valid = torch.ones(x.shape[:2], device="cuda", dtype=torch.bool)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = block_forward(block, x, state, valid)

            target = chunk["out"][within].cuda().float()
            squared += float((output.float() - target).square().sum())
            denominator += float((target - x.float()).square().sum())
            chunk["actual"] = output.cpu()
            state.detach()

    reports["relative_change_mse"] = squared / max(denominator, 1e-8)

    for hook in hooks:
        hook.remove()

    return reports


@torch.no_grad()
def initialize(teacher, config):
    directory = ROOT / "data/calibration-cache"
    stats = (
        torch.load(directory / "stats.pt", weights_only=True)
        if (directory / "READY").exists()
        else collect(teacher)
    )
    groups = nn.ModuleList()
    selections = {}

    for group in range(8):
        status(
            "Initializing compressed groups",
            message=f"Group {group}: selecting channels and fitting output projections",
            group=group,
        )
        records = [
            torch.load(path, weights_only=True)
            for path in sorted((directory / f"group-{group}").glob("record-*.pt"))
        ]

        for sequence in records:
            for chunk in sequence:
                chunk["actual"] = chunk["x"]

        blocks = nn.ModuleList()

        for within in range(3):
            idx = 4 * group + within
            teacher_block = teacher.layers[idx]
            q, qr_reports = [], []

            for head in range(16):
                indices, report = strong_rrqr(stats[idx]["qk"][head].cpu().numpy())
                q.extend((indices + head * 128).tolist())
                qr_reports.append(report)

            value_score = stats[idx][
                "value"
            ].cuda() * teacher_block.linear_attn.out_proj.weight.float().square().sum(0)
            local_v = (
                torch.argsort(value_score.reshape(32, 128).sum(0), descending=True, stable=True)[
                    :64
                ]
                .sort()
                .values
            )
            v = torch.cat([local_v + 128 * head for head in range(32)])
            ffn_score = stats[idx][
                "ffn"
            ].cuda() * teacher_block.mlp.down_proj.weight.float().square().sum(0)
            f = torch.argsort(ffn_score, descending=True, stable=True)[:4096].sort().values
            block = narrow_block(teacher_block, config, torch.tensor(q), v, f, idx)
            report = compensate(block, records, within)
            selections[str(idx)] = {
                "q_indices": q,
                "value_indices": v.tolist(),
                "ffn_indices": f.tolist(),
                "rrqr": qr_reports,
                "fit": report,
            }
            blocks.append(block)
            emit(
                "initialized_block",
                group=group,
                layer=idx,
                message=f"Reconstruction error {report['relative_change_mse']:.5f}",
                fit=report,
            )

        groups.append(blocks)
        del records
        atomic_json(ROOT / "runs/channel-selection.json", selections)

    assert sum(parameter.numel() for parameter in groups.parameters()) == 1262742528

    return groups
