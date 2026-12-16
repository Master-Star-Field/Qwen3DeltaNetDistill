"""Independent scalar replay of logged policy terms, without calling training code."""

import re
import math
from statistics import mean, pstdev


def check_trace(event, evidence, numbers, cfg):
    """Check all saved decisions and likelihoods against the sampled completions."""

    def check(value, expected, tolerance=1e-5):
        if not math.isfinite(value) or not math.isclose(
            value, expected, rel_tol=tolerance, abs_tol=tolerance
        ):
            raise ValueError(f"Trace mismatch: {value!r} vs {expected!r}")

    mode = cfg["trace_credit"]
    if (
        mode not in ("uniform", "margin", "contrast")
        or evidence["step"] != event["step"]
        or evidence["mode"] != mode
        or evidence["id"] != numbers["id"]
        or set(numbers["score"]) != {0.0, 1.0}
    ):
        raise ValueError("Unbound trace evidence")
    if mode == "contrast":
        if not re.fullmatch(r"[a-f0-9]{64}", evidence.get("plan_sha256", "")):
            raise ValueError("Missing contrast context digest")
    elif "plan_sha256" in evidence:
        raise ValueError("Unexpected contrast")
    signed_plan = []
    rows = evidence["paths"]
    if [r["index"] for r in rows] != numbers["indices"] or [r["start"] for r in rows] != numbers[
        "credit_start"
    ]:
        raise ValueError("Wrong set of verified trajectories")
    avg = mean(numbers["score"])
    sd = pstdev(numbers["score"])
    k = 0
    close = certain = clipped = digits = 0
    tail = loss = kl = absolute = effective = maximum = total_weight = 0.0
    by_sign = {1: [0.0, 0.0, 0.0, 0.0], -1: [0.0, 0.0, 0.0, 0.0]}
    clip = cfg["clip"]
    for row, score, old in zip(rows, numbers["score"], numbers["rollout_logprobs"], strict=True):
        adv = (score - avg) / sd
        check(row["advantage"], adv)
        sign = 1 if adv > 0 else -1
        raw = []
        if mode == "contrast":
            if len(row.get("contrast", [])) != len(row["pair"]):
                raise ValueError("Missing conditional scores")
        elif "contrast" in row:
            raise ValueError("Unexpected conditional probabilities")
        for j, (a, b) in enumerate(row["pair"]):
            if not (0 <= b <= a <= 1 and a + b <= 1.00001):
                raise ValueError("Invalid pair probabilities")
            diff = a - b
            if mode == "contrast":
                correct, incorrect = row["contrast"][j]
                if not all(math.isfinite(x) and x <= 1.0e-5 for x in (correct, incorrect)):
                    raise ValueError("Invalid plan scores")
                shift = sign * (correct - incorrect)
                signed_plan.append(shift)
                raw.append(1 + 3 * math.tanh(max(0.0, shift)))
            else:
                raw.append(
                    1.0
                    if mode == "uniform"
                    else 4 ** (sign * max(0.0, min(1.0, (0.9 - diff) / 0.6)))
                )
            close += diff <= 0.3
            certain += diff >= 0.9
        if not raw:
            raise ValueError("No trace likelihoods")
        divisor = mean(raw)
        effective += sum(raw) ** 2 / sum(x * x for x in raw)
        for j, (u, w, b, c, ref) in enumerate(
            zip(raw, row["weights"], old, row["current"], row["reference"], strict=True)
        ):
            check(w, u / divisor)
            if (
                not all(math.isfinite(v) and v <= 1e-5 for v in (b, c, ref))
                or math.exp(c) > row["pair"][j][0] + 2e-5
            ):
                raise ValueError("Invalid trace likelihoods")
            k += 1
            r = math.exp(c - b)
            rc = max(1 - clip, min(1 + clip, r))
            absolute += abs(c - b)
            clipped += r != rc
            cost = math.expm1(ref - c) - (ref - c)
            kl += cost
            loss += cfg["kl_weight"] * cost - min(r * adv * w, rc * adv * w)
            total_weight += w
            maximum = max(maximum, w)
            a1, a2 = row["pair"][j]
            s = by_sign[sign]
            s[0] += 1
            s[1] += w
            if a1 - a2 <= 0.3:
                s[2] += 1
                s[3] += w
            if j >= row["start"]:
                digits += 1
                tail += w
    if (
        not k
        or k != event["response_tokens"]
        or digits != event["trace_digit_tokens"]
        or len(rows) != event["trace_samples"]
    ):
        raise ValueError("Wrong number of response tokens")
    check(event["loss"], loss / k, 3e-5)
    check(event["kl"], kl / k)
    check(event["logprob_abs_error"], absolute / k)
    check(event["clip_fraction"], clipped / k)
    check(event["trace_close_fraction"], close / k)
    check(event["trace_certain_fraction"], certain / k)
    check(event["trace_effective_fraction"], effective / k)
    check(event["trace_max_weight"], maximum)
    check(event["trace_digit_share"], tail / total_weight)
    if mode == "contrast":
        if len(signed_plan) != k:
            raise ValueError("Incomplete contrast estimates")
        check(event["plan_concordant"], mean(x > 0 for x in signed_plan))
        check(event["plan_varying"], mean(abs(x) > 0.1 for x in signed_plan))
        check(event["plan_mean_abs"], mean(abs(x) for x in signed_plan))
    return dict(tokens=k, digits=digits, close=close, certain=certain, by_sign=by_sign, tail=tail)
