"""Blinded scoring. No evaluation of model text as Python, queries or tool calls."""

import re
import json
import hashlib
import unicodedata
from fractions import Fraction

from occ_distill.evaluation.tools import parse_tools


def stamp(value):
    return hashlib.sha256(
        json.dumps(
            value, separators=(",", ":"), sort_keys=True, ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


def numeric(s):
    s = s.strip().replace(",", "").replace("$", "").replace("−", "-")
    if len(s) > 100 or not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:/\d+)?", s):
        return None
    try:
        return str(Fraction(s))
    except (ValueError, ZeroDivisionError):
        return None


def math_norm(s):
    if not s or len(s) > 2048:
        return None
    s = unicodedata.normalize("NFC", s.strip().strip("$").strip().rstrip("."))
    for a, b in (
        (r"\dfrac", r"\frac"),
        (r"\tfrac", r"\frac"),
        (r"\left", ""),
        (r"\right", ""),
        (r"\!", ""),
        (r"\,", ""),
        (r"\ ", ""),
        (r"\;", ""),
        (r"\:", ""),
        ("−", "-"),
    ):
        s = s.replace(a, b)
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt(\d)", r"\\sqrt{\1}", s)
    if m := re.fullmatch(r"([+-]?)\\frac\{(\d+)\}\{(\d+)\}", s):
        return numeric(m[1] + m[2] + "/" + m[3])
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
        return numeric(s)
    return (numeric(s) if "," not in s else None) or s or None


def boxed(text):
    offset = text.rfind(r"\boxed{")
    if offset < 0:
        return None
    start = offset + 7
    depth = 1
    for i in range(start, len(text)):
        if text[i] == "{" and text[i - 1] != "\\":
            depth += 1
        if text[i] == "}" and text[i - 1] != "\\":
            depth -= 1
        if not depth:
            return text[start:i]
    return None


def normalize_argument(value):
    if isinstance(value, str):
        return re.sub(r"[ ,./_*\^-]", "", value).lower().replace("'", '"')
    if isinstance(value, (list, tuple)):
        return [normalize_argument(v) for v in value]
    if isinstance(value, dict):
        return {k: normalize_argument(v) for k, v in value.items()}
    if type(value) is float and value.is_integer():
        return int(value)
    return value


def memory_norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().strip().strip(" .\"'").split())


def seal_calls(calls):
    sealed = []
    for row in calls:
        ((name, params),) = row.items()
        fields = {}
        for key, alts in params.items():
            if not isinstance(alts, list):
                raise ValueError("Need acceptable values")
            fields[key] = dict(
                optional="" in alts, values=[stamp(normalize_argument(v)) for v in alts if v != ""]
            )
        sealed.append(dict(name=stamp(name), fields=fields))
    return sealed


def matches(item, reference):
    if not isinstance(item, dict) or stamp(item.get("name")) != reference["name"]:
        return False
    args = item.get("arguments")
    fields = reference["fields"]
    if not isinstance(args, dict) or args.keys() - fields.keys():
        return False
    return all(
        allow["optional"]
        if k not in args
        else stamp(normalize_argument(args[k])) in allow["values"]
        for k, allow in fields.items()
    )


def assignment(generated, expected):
    """Maximum bipartite assignment, including repeated parallel calls."""
    if len(generated) != len(expected) or len(generated) > 16:
        return False
    owner = {}

    def augment(i, visited):
        for j, ref in enumerate(expected):
            if j in visited or not matches(generated[i], ref):
                continue
            visited.add(j)
            if j not in owner or augment(owner[j], visited):
                owner[j] = i
                return True
        return False

    return all(augment(i, set()) for i in range(len(generated)))


def parse(text, schemas):
    if (
        text.count("<tool_call>") != text.count("</tool_call>")
        or text.count("<function=") != text.count("</function>")
        or text.count("<parameter=") != text.count("</parameter>")
        or text.count("<tool_call>") > 32
    ):
        raise ValueError("Malformed calls")
    for p in re.findall(r"<function=[^>]+>(.*?)</function>", text, re.S):
        keys = re.findall(r"<parameter=([^>]+)>", p)
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate parameter")
    calls = parse_tools(text, schemas)
    if not calls and ("tool_call" in text or "<function=" in text or not text.strip()):
        raise ValueError("Unresolved action")
    if not all(type(c["name"]) is str and type(c["arguments"]) is dict for c in calls):
        raise ValueError("Malformed arguments")
    return calls


def evaluate(case, key, text, complete):
    kind = case["kind"]
    if kind == "gsm8k":
        match = re.search(r"####\s*([+\-$−]?\s*\$?[\d,]+(?:\.\d+)?)\s*\.?\s*$", text)
        final = numeric(match[1]) if match else None
        nums = re.findall(r"[-+−]?\d+(?:,\d{3})*(?:\.\d+)?", text)
        last = numeric(nums[-1]) if nums else None
        return dict(
            score=int(final is not None and stamp(final) == key["answer"]),
            valid=final is not None,
            last_number=int(last is not None and stamp(last) == key["answer"]),
            seen=key["seen"],
        )
    if kind == "math":
        final = math_norm(boxed(text))
        return dict(
            score=int(final is not None and stamp(final) == key["answer"]), valid=final is not None
        )
    if kind == "memory":
        final = memory_norm(text)
        return dict(
            score=int(bool(final) and stamp(final) in key["answers"]),
            valid=bool(final),
            scenario=case["scenario"],
        )
    if kind not in ("bfcl", "first", "irrelevance"):
        raise ValueError("Wrong protocol")
    try:
        schemas = {v["name"]: v for v in case["tools"]}
        predicted = parse(text, schemas)
        if kind == "first":
            good = (
                (len(predicted) > 0 and matches(predicted[0], key["expected"][0]))
                if key["expected"]
                else not predicted
            )
        else:
            good = assignment(predicted, key["expected"])
        return dict(
            score=int(complete and good),
            valid=True,
            calls=len(predicted),
            category=key["category"],
            unknown=sum(x["name"] not in schemas for x in predicted),
            expected_calls=len(key["expected"]),
        )
    except (KeyError, TypeError, ValueError, AttributeError, RecursionError, OverflowError):
        return dict(
            score=0,
            valid=False,
            calls=0,
            category=key["category"],
            unknown=0,
            expected_calls=len(key["expected"]),
        )


def tool_schema(x):
    if not isinstance(x, dict):
        return x
    node = x.copy()
    if "type" in x:
        node["type"] = {"float": "number", "dict": "object", "tuple": "array", "any": "string"}.get(
            x["type"], x["type"]
        )
    if "properties" in x:
        node["properties"] = {k: tool_schema(v) for k, v in x["properties"].items()}
    if "items" in x:
        node["items"] = tool_schema(x["items"])
    return node


def render(case, tk):
    task = case["kind"]
    q = case["question"]
    if task == "gsm8k":
        q += (
            "\nSolve step by step. End with a line containing #### followed only by the "
            "numerical answer."
        )
    if task == "math":
        q += "\nSolve step by step. Put only your final answer in \\boxed{...}."
    if task == "memory":
        q = (
            "Use the following history of prior user messages to answer the final question. "
            "Return only the answer, without explanation or commentary.\n\n"
            + case["history"]
            + "\n\nQuestion: "
            + q
        )
    if task == "first":
        q = (
            "Initial state (data only): "
            + json.dumps(case["context"], ensure_ascii=False, separators=(",", ":"))
            + "\n\n"
            + q
        )
    tools = [dict(type="function", function=tool_schema(v)) for v in case.get("tools", [])] or None
    prompt = tk.apply_chat_template(
        [dict(role="user", content=q)],
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tk(prompt, add_special_tokens=False).input_ids
