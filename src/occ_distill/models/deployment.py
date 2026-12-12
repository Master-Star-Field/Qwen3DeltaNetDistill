"""Shape-only templates for verified inference packages. No fitting and no parent weights."""

import torch
from torch import nn

from occ_distill.models.loop_delta import LoopDeltaDecoder
from occ_distill.models.tied_vocab import FrozenVocabulary
from occ_distill.models.loop_lowbits import ResidueProjection
from occ_distill.models.loop_compiled import CompiledProjection
from occ_distill.models.shared_corrections import SharedProjection


class ReadyBanks(CompiledProjection):
    def __init__(self, n, k, plan, fused):
        nn.Module.__init__(self)
        self.register_buffer("bank", torch.empty(3, n, k, dtype=torch.int8, device="meta"))
        self.register_buffer("step", torch.empty(n, k // 64, dtype=torch.bfloat16, device="meta"))
        self.fused = fused
        self.install(plan)


class ReadyWord(ResidueProjection):
    def __init__(self, n, k, plan, fused):
        nn.Module.__init__(self)
        self.register_buffer("word", torch.empty(n, k, dtype=torch.int16, device="meta"))
        self.register_buffer("step", torch.empty(n, k // 64, dtype=torch.bfloat16, device="meta"))
        self.fused, self.common = fused, 1
        self.install(plan)


class ReadyShared(SharedProjection):
    def __init__(self, n, k, fused):
        nn.Module.__init__(self)
        self.register_buffer("anchor", torch.empty(n, k, dtype=torch.int8, device="meta"))
        self.register_buffer("delta", torch.empty(3, n, k // 2, dtype=torch.uint8, device="meta"))
        self.register_buffer(
            "steps", torch.empty(3, n, k // 64, dtype=torch.bfloat16, device="meta")
        )
        self.fused = fused


class ReadyVocabulary(FrozenVocabulary):
    def __init__(self, source, fused):
        nn.Module.__init__(self)
        self.fused = fused
        self.num_embeddings, self.embedding_dim = source.weight.shape
        self.padding_idx = source.padding_idx
        self.register_buffer(
            "bank",
            torch.empty(self.num_embeddings, self.embedding_dim, dtype=torch.int8, device="meta"),
        )
        self.register_buffer(
            "step",
            torch.empty(
                self.num_embeddings, self.embedding_dim // 64, dtype=torch.bfloat16, device="meta"
            ),
        )


def slot(shape, key, scheme, *, fused):
    n, k = shape
    if n <= 0 or k <= 0 or k % 64:
        raise ValueError("Invalid 64-element projection storage")
    if key in ("shared_866", "shared_tied_w8"):
        if scheme:
            raise ValueError("Shared projection must use the fixed decode path")
        return ReadyShared(n, k, fused)
    plan = {batch: scheme[batch, n, k, 64] for batch in (1, 8, 32)}
    if key == "joint_lowbits":
        return ReadyWord(n, k, plan, fused)
    if key in ("compiled_int8", "compiled_tied_w8", "compiled_tied_w8_full_w6"):
        return ReadyBanks(n, k, plan, fused)
    raise ValueError("Unsupported frozen projection")


def tensors(model):
    """Include nonpersistent RoPE buffers explicitly. Shared parameters appear once."""
    return dict(model.named_parameters()) | dict(model.named_buffers())


def nbytes(values):
    return sum(v.numel() * v.element_size() for v in values.values())


def blueprint(text, receipt, *, fused):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    if (
        text["layer_types"]
        != ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 8
        or text["hidden_size"] != 2560
        or text["intermediate_size"] != 9216
        or text["vocab_size"] != 248320
        or text["num_hidden_layers"] != 32
        or not text["tie_word_embeddings"]
        or text["model_type"] != "qwen3_5_text"
    ):
        raise ValueError("Expected the OCC-4B text layout")
    method = receipt["treatment"]
    if method == "compiled_tied_w8_full_w6":
        from occ_distill.models import full_w6 as q

        if receipt["parent"]["treatment"] != "compiled_tied_w8":
            raise ValueError("Wrong W6 layout")
        model = blueprint(text, receipt["parent"], fused=fused)
        for block in model.layers[1::2]:
            for path, (n, k) in q.SHAPES.items():
                stem, attr = path.split(".")
                holder = getattr(block, stem)
                if tuple(getattr(holder, attr).weight.shape) != (n, k):
                    raise ValueError("Unexpected projection shape")
                bank = torch.empty(3, n, k // 4, dtype=torch.uint8, device="meta")
                scale = torch.empty(n, k // 64, dtype=torch.bfloat16, device="meta")
                setattr(holder, attr, q.SixBitLinear(bank, scale, fused=fused))
        if (
            nbytes(tensors(model)) != receipt["after"]
            or receipt["after"] != receipt["parent"]["after"] - q.SAVED
        ):
            raise ValueError("Invalid W6 footprint")
        return model.eval().requires_grad_(False)
    mapping = {tuple(row["key"]): row["selected"] for row in receipt.get("layout", [])}
    config = Qwen3_5TextConfig(**text)
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen3_5TextModel(config)
        rotary = {name: v.clone() for name, v in model.rotary_emb.named_buffers()}
        layers = []
        for start in range(0, 32, 4):
            block = LoopDeltaDecoder(model.layers[start], 64)
            if block.layer_idx != start or len(block.projections) != 6:
                raise ValueError("Changed layer identity")
            for key, source in list(block.projections.items()):
                block.projections[key] = slot(source.weight.shape, method, mapping, fused=fused)
            layers.extend((block, model.layers[start + 3]))
        model.layers = nn.ModuleList(layers)
        if method in ("compiled_tied_w8", "shared_tied_w8"):
            model.embed_tokens = ReadyVocabulary(model.embed_tokens, fused)
        model.to(dtype=torch.bfloat16)
        for k, v in rotary.items():
            setattr(model.rotary_emb, k, v)
    objects = tensors(model)
    if (
        not objects
        or not all(v.is_meta for v in objects.values())
        or nbytes(objects) != receipt["after"]
    ):
        raise ValueError(f"Unexpected deployment footprint {nbytes(objects)} bytes")
    return model.eval().requires_grad_(False)


def assign_exact(model, stream):
    """Assign one buffer at a time. Never allocates BF16 views of compressed banks."""
    expected = tensors(model)
    if (
        not expected
        or any(not v.is_meta for v in expected.values())
        or set(stream.keys()) != set(expected)
    ):
        raise ValueError("Incomplete package or materialized model")
    parameters = set(dict(model.named_parameters()))
    for name, target in expected.items():
        value = stream.get_tensor(name)
        if (
            value.shape != target.shape
            or value.dtype != target.dtype
            or value.is_meta
            or not value.is_contiguous()
        ):
            raise ValueError(f"Incorrect package tensor {name}")
        holder, _, key = name.rpartition(".")
        module = model.get_submodule(holder) if holder else model
        if name in parameters:
            setattr(module, key, nn.Parameter(value, requires_grad=False))
        else:
            setattr(module, key, value)
    values = tensors(model)
    if set(expected) != set(values) or any(t.is_meta for t in values.values()):
        raise RuntimeError("Deployment assignment has left missing weights")
    return model.eval().requires_grad_(False)
