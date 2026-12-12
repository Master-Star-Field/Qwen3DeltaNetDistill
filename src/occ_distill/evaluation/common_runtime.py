"""Post-selection replication with physical sharing, no new fitting or score-dependent routing."""

from occ_distill.evaluation import shared_accel, runtime_trial, frozen_student, full_w6_export
from occ_distill.evaluation.loader_probe import memory

SOURCE = 51


def configure(profile, *, seal, plan, six):
    """Reuse the approved tiling and exact 8/6/6 bytes in both student arms."""
    shared_accel.validate(profile)
    if profile["frozen"]["origin"] != SOURCE:
        raise ValueError("Requires the shared anchor and the compressed vocabulary")
    payload = dict(
        profile=profile["acceleration"],
        decode=profile["decode_plan"],
        six=six,
        seal=seal,
        plan=plan,
    )
    out = {k: v for k, v in profile.items() if k not in ("acceleration", "decode_plan")}
    out.update(
        models=dict(
            OCC=None, Loop=profile["models"]["Loop"], Tuned=None, Packed=profile["models"]["Packed"]
        ),
        compression=runtime_trial.COMPRESS.copy(),
        runtime=dict(runtime_trial.design("prefix_arena"), physical=payload),
    )
    validate(out)
    return out


def restore(cfg):
    trial = cfg["runtime"]["physical"]
    source = {k: v for k, v in cfg.items() if k != "runtime"}
    source.update(
        models={k: cfg["models"][k] for k in shared_accel.LABELS},
        acceleration=trial["profile"],
        decode_plan=trial["decode"],
        compression=shared_accel.COMPRESS.copy(),
    )
    return source


def validate(cfg):
    trial = cfg["runtime"]["physical"]
    if (
        set(trial) != {"profile", "decode", "six", "seal", "plan"}
        or cfg["frozen"]["origin"] != SOURCE
        or not frozen_student.digest(trial["seal"])
        or not frozen_student.digest(trial["plan"])
        or any(k in cfg for k in ("decode_plan", "acceleration", "matched", "attribution"))
        or cfg["runtime"] != dict(runtime_trial.design("prefix_arena"), physical=trial)
    ):
        raise ValueError("Unexpected shared runtime study")
    six = trial["six"]
    if six is not None and (
        set(six) != {"raw_sha256", "weights_sha256", "plan_sha256"}
        or not all(frozen_student.digest(t) for t in six.values())
        or six["plan_sha256"] != full_w6_export.PLAN
    ):
        raise ValueError("Invalid pinned W6 receipt")
    runtime_trial.validate(dict(cfg, runtime=runtime_trial.design("prefix_arena")))
    return shared_accel.validate(restore(cfg))


def apply(model, cfg, label, previous):
    if runtime_trial.teacher(label):
        raise ValueError("Only student arms can share physical projection weights")
    trial = cfg["runtime"]["physical"]
    base = shared_accel.apply(
        model,
        restore(cfg),
        "Packed",
        None if previous is None else previous["shared"],
    )
    result = dict(
        treatment="shared_runtime",
        cache=runtime_trial.mode(cfg, label),
        receipt=base["receipt"],
        after=base["after"],
        shared=base,
    )
    if trial["six"] is not None:
        sig, checks = full_w6_export.install(model, verify=previous is None)
        if sig != trial["six"]:
            raise ValueError("Full attention weights differ from pinned W6")
        if previous is not None:
            checks = previous["operators"]
        if len(checks) != 56:
            raise ValueError("Missing full layer checks")
        result.update(
            full_w6=sig,
            operators=checks,
            after=base["after"] - full_w6_export.q.SAVED,
        )
    if memory(model) != result["after"] or (previous is not None and previous != result):
        raise ValueError("Physical deployment changed")
    return result
