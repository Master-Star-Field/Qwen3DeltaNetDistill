"""Isolate erase, write and forgetting on the final two passes of #26."""

import math
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from occ_distill.training import ffn_study as study
from occ_distill.training import rank_probe as probe

KINDS = ("erase", "write", "both", "decay", "split")
PLAN = dict(kinds=list(KINDS), logit=0.15, visits=[1, 2], directions=[-1, 1])


def coefficients(logits, kind, shift):
    if kind not in KINDS or not math.isfinite(shift):
        raise ValueError("Unsupported memory control")
    e = shift if kind in ("erase", "both", "split") else 0
    w = -shift if kind == "split" else shift if kind in ("write", "both") else 0
    decay = math.exp(shift) if kind == "decay" else 1.0
    return (logits.float() + e).sigmoid(), (logits.float() + w).sigmoid(), decay


def gate_scan(kind, shift, view, x, cache, attention_mask):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    if cache is None or view.layer_idx in cache.recurrent:
        raise ValueError("Expected single prefill")
    if attention_mask is not None:
        x = x * attention_mask.unsqueeze(-1).to(x.dtype)
    b, t, _ = x.shape
    raw = view.in_proj_qkv(x).transpose(1, 2)
    joined = F.pad(raw, (view.conv_kernel_size - 1, 0))
    mixed = F.silu(F.conv1d(joined, view.conv1d.weight, groups=view.conv_dim)).transpose(1, 2)
    q, k, v = mixed.split((view.key_dim, view.key_dim, view.value_dim), dim=-1)
    q = q.reshape(b, t, view.num_k_heads, view.head_k_dim).contiguous()
    k = k.reshape_as(q).contiguous()
    v = v.reshape(b, t, view.num_v_heads, view.head_v_dim).contiguous()
    raw_beta = view.in_proj_b(x)
    e, w, decay = coefficients(raw_beta, kind, shift)
    # FLA computes e*(v' - k^T S). Reweight v only, never modify the keys.
    if kind in ("erase", "write", "split") and shift != 0:
        v = (v.float() * (w / e.clamp_min(1e-30)).unsqueeze(-1)).to(v.dtype)
    beta = (
        e.to(raw_beta.dtype)
        if kind not in ("write", "decay") and shift != 0
        else raw_beta.sigmoid()
    )
    g = -view.A_log.float().exp() * F.softplus(view.in_proj_a(x).float() + view.dt_bias.float())
    out, state = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v.contiguous(),
        beta=beta.contiguous(),
        g=(g * decay).contiguous(),
        initial_state=None,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    cache.recurrent[view.layer_idx] = state
    z = view.in_proj_z(x).reshape(-1, view.head_v_dim)
    features = view.norm(out.reshape(-1, view.head_v_dim), z).reshape(b, t, view.value_dim)
    return view.out_proj(features)


class Switch(nn.Module):
    def __init__(self, parent, kind, shift):
        super().__init__()
        self.parent, self.kind, self.shift = parent, kind, shift

    def forward(self, hidden, position_embeddings=None, attention_mask=None, cache=None):
        from occ_distill.models.blocks import gdn_forward

        initial = hidden
        for d in self.parent.schedule:
            scan = gdn_forward
            if d:
                hidden = torch.lerp(
                    hidden, initial, self.parent.input_mix[d - 1].to(hidden.dtype).tanh()
                )
                scan = partial(gate_scan, self.kind, self.shift)
            hidden = self.parent._iterate(hidden, d, cache, attention_mask, scan)
        return hidden


@torch.no_grad()
def run(cfg):
    teacher, parent, train, dev, report, evaluate = study.common(cfg, "gate_study", PLAN)

    def model(kind, shift):
        return [[Switch(row[0], kind, shift)] for row in parent]

    evaluate("full", parent)
    cal = probe.score(teacher, parent, train, cfg)
    parity = probe.score(teacher, model("both", 0), dev, cfg)
    error = max(
        abs(a[k] - b[k])
        for a, b in zip(report["results"]["full"]["rows"], parity["rows"], strict=True)
        for k in ("kl", "ce", "hidden_nmse")
    )
    if error > 1e-4:
        raise ValueError("Memory replay failed parity")
    report.update(parity=error, train={"full": cal})
    for kind in KINDS:
        for i in PLAN["directions"]:
            name = kind + ("-low" if i < 0 else "-high")
            current = model(kind, PLAN["logit"] * i)
            train_item = probe.score(teacher, current, train, cfg)
            report["train"][name] = train_item
            evaluate(name, current, train_kl=train_item["scores"]["kl"])
    scores = {k: item["scores"]["kl"] for k, item in report["train"].items()}
    report["picks"] = {}
    for group, names in {"separate": ("erase", "write", "split"), "joint": ("both",)}.items():
        report["picks"][group] = min((k for k in scores if k.startswith(names)), key=scores.get)
    study.finish(report, 11)


if __name__ == "__main__":
    study.main(run, "gate-study")
