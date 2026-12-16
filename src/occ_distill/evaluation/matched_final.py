"""Post-selection controls at identical precision, cache, dictionary and decoding.

'Loop' starts from the original teacher, applies #53's initial projection and
uses no trained coefficients. 'Tuned' retains all 24 original GDN blocks at
the matching common-scale precision. 'Packed' is the sealed deployment.
This diagnostic never accesses the external validation questions or results.
"""

import json
import hashlib
from pathlib import Path

import torch

from occ_distill.evaluation import attribution as a
from occ_distill.evaluation import frozen_student as f
from occ_distill.evaluation import full_w6_export as w6
from occ_distill.runtime.paths import ROOT
from occ_distill.models.tied_vocab import SAVING, FrozenVocabulary
from occ_distill.evaluation.loader_probe import memory, tensor_hash
from occ_distill.evaluation.paired_reasoning import read

PROFILE = "1128ec4bc87f5381596bc0d2ec74befff4267536d17762dd85bf5129fe650fbc"
INITIAL = "edbd314f367fe975e8a32f610e8fb9058033078d472f4c16b4bc5605c823369f"
COMMON = "45877d5edf0506024a51a56655b01ffbcb767d999abbfa6a8ae31383d6afdcb5"
WORD = "2c629073bfea342a8d7cad39e4fa9f8aac8d0a2e6547379fcf8f7ae888454ccb"
CONTROL = {"Loop": "Init", "Tuned": "Common"}
COMPRESS = {"Packed": "matched_final"}
ARMS = ["OCC", "Loop", "Tuned", "Packed"]


def design(choice, frozen):
    if (
        set(choice) != {"candidate", "cache", "sha256"}
        or not f.digest(choice["sha256"])
        or frozen["origin"] not in (44, 58)
        or not f.selected_runtime(frozen, choice)
    ):
        raise ValueError("An immutable W8 student is required")
    return dict(
        matched=dict(choice),
        cache=choice["cache"],
        comparison=dict(CONTROL),
        reference=PROFILE,
        dictionary=WORD,
        initial=INITIAL,
        common=COMMON,
        full_layers=6 if frozen["origin"] == 58 else 16,
        frozen_sha256=hashlib.sha256(
            json.dumps(frozen, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    )


def parent_receipt(cfg):
    raw = cfg["frozen"]["receipt"]
    return raw["parent"] if cfg["frozen"]["origin"] == 58 else raw


def validate(cfg):
    f.validate_parent(cfg)
    policy = cfg["runtime"]
    parent = cfg["models"]["Loop"]
    if (
        policy != design(policy["matched"], cfg["frozen"])
        or cfg["compression"] != COMPRESS
        or list(cfg["models"]) != ARMS
        or cfg["models"] != dict(OCC=None, Loop=parent, Tuned=None, Packed=parent)
        or parent["channel-selection.json"] != a.SELECTION
        or parent_receipt(cfg)["table_sha256"] != WORD
        or cfg["controls"] != {}
        or set(cfg)
        != {
            "teacher_revision",
            "teacher_config_sha256",
            "teacher_index_sha256",
            "teacher_shards",
            "active_groups",
            "evaluation_files",
            "manifest_sha256",
            "tokenizer_sha256",
            "seed",
            "inputs",
            "models",
            "controls",
            "compression",
            "frozen",
            "runtime",
        }
    ):
        raise ValueError("Mismatched final comparison")
    return {}


def basis(cfg, series):
    validate(cfg)
    path = Path(series) / "annekov_sid_noise_test_53" / "runs" / "probe-config.json"
    f.verified(path, PROFILE)
    ref = read(path)
    a.validate(ref)
    ctl = ref["frozen"]["receipt"]
    parent = parent_receipt(cfg)
    if (
        ref["models"]["Loop"] != cfg["models"]["Loop"]
        or any(
            cfg[k] != ref[k] for k in cfg.keys() - {"runtime", "models", "compression", "frozen"}
        )
        or parent["baseline"] != ctl["core_sha256"]
        or parent["offsets"] != ctl["offsets_sha256"]
        or parent["layout"] != ctl["layout"]
    ):
        raise ValueError("Prior INT8 comparison cannot be reproduced")
    return ref


def record(cfg, label, core, vocabulary, signature, size):
    """Prove all constants except the per-task floating operator error."""
    if label not in CONTROL or core["treatment"] != "w8_" + CONTROL[label]:
        raise ValueError("Expected one of two matched controls")
    expected = a.SIZES[CONTROL[label]]
    ref = cfg["frozen"]["receipt"].get("full_w6")
    if (
        expected != core["after"]
        or vocabulary != WORD
        or signature != ref
        or size != expected - SAVING - (w6.q.SAVED if ref is not None else 0)
    ):
        raise ValueError("Mismatched precision, table, full layers or storage")
    stamp = core["receipt"].copy()
    if label == "Tuned":
        if not 0 <= stamp.pop("max_error") <= 0.003 or stamp != dict(
            matrices=144, checks=432, sha256=COMMON, common=True
        ):
            raise ValueError("Quantized original changed")
    else:
        parent = parent_receipt(cfg)
        if stamp != dict(
            core_sha256=INITIAL,
            offsets_sha256=parent["offsets"],
            layout=parent["layout"],
            before=f.BEFORE,
            after=expected,
            saved=f.BEFORE - expected,
            treatment="compiled_int8",
        ):
            raise ValueError("Initial projection changed")
    return dict(
        treatment="matched_" + CONTROL[label],
        cache=cfg["runtime"]["cache"],
        after=size,
        core=stamp,
        table_sha256=vocabulary,
        full_w6=signature,
    )


@torch.inference_mode()
def apply(model, cfg, label, previous=None):
    if label not in CONTROL:
        raise ValueError("Only pre-training and non-loop controls are valid here")
    ref = basis(cfg, ROOT.parent)
    initial = a.apply(model, ref, CONTROL[label])
    model.embed_tokens = FrozenVocabulary(model.embed_tokens, fused=True)
    table = tensor_hash(model.embed_tokens.named_buffers())
    sig = None
    if cfg["frozen"]["origin"] == 58:
        sig, _ = w6.install(model, verify=False)
    result = record(cfg, label, initial, table, sig, memory(model))
    if previous is not None and previous != result:
        raise ValueError("Control changed between tasks")
    return result
