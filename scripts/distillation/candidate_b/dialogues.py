"""Convert complete tool decisions or closed dialogues. Calls are inert structured data."""

import ast
import json
import re
from collections import Counter

from records import digest, one, source

KINDS = {
    "int": "integer",
    "str": "string",
    "float": "number",
    "dict": "object",
    "list": "array",
    "bool": "boolean",
}
LABEL = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")


def parse_calls(msg):
    calls = []
    for item in msg.get("tool_calls") or []:
        c = item.get("function", item)
        args = c["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        if not isinstance(args, dict) or any(not LABEL.fullmatch(k) for k in args):
            raise ValueError("arguments")
        calls.append({"type": "function", "function": {"name": c["name"], "arguments": args}})
    return calls


def valid_type(arg, spec):
    kind = spec.get("type")
    if not kind:
        return True
    if isinstance(kind, list):
        return any(valid_type(arg, dict(spec, type=t)) for t in kind)
    cls = {
        "integer": int,
        "number": (int, float),
        "string": str,
        "boolean": bool,
        "object": dict,
        "array": list,
        "null": type(None),
    }.get(KINDS.get(kind, kind))
    if cls is not None and (
        not isinstance(arg, cls) or (type(arg) is bool and cls in (int, (int, float)))
    ):
        return False
    if isinstance(arg, list) and isinstance(spec.get("items"), dict):
        if not all(valid_type(v, spec["items"]) for v in arg):
            return False
    return "enum" not in spec or arg in spec["enum"]


def valid_calls(calls, tools):
    table = {s["function"]["name"]: s["function"].get("parameters") or {} for s in tools}
    if len(table) != len(tools) or not all(LABEL.fullmatch(t) for t in table):
        return False
    for c in calls:
        f = c["function"]
        n, args = f["name"], f["arguments"]
        if n not in table or not isinstance(args, dict):
            return False
        sch = table[n]
        required = sch.get("required") or []
        props = sch.get("properties") or {}
        if not set(required).issubset(args) or not set(args).issubset(props):
            return False
        if not all(valid_type(arg, props[k]) for k, arg in args.items()):
            return False
    return True


def clean_messages(msgs, tools):
    out = []
    for old in msgs:
        msg = dict(role=old["role"], content=old.get("content") or "")
        if msg["role"] == "system" and not msg["content"].strip():
            continue
        if old.get("tool_calls"):
            calls = parse_calls(old)
            if not valid_calls(calls, tools):
                raise ValueError("inconsistent tool arguments")
            msg["tool_calls"] = calls
        out.append(msg)
    return out


def ace_item(r):
    system = r["system"]
    if "[{" not in system:
        raise ValueError("no tools")
    data, _ = json.JSONDecoder().raw_decode(system[system.index("[{") :])
    names = {}
    tools = []
    for spec in data:
        name = spec["name"]
        safe = re.sub("[^A-Za-z0-9_]+", "_", name).strip("_")
        if not safe or safe in names.values():
            raise ValueError("ambiguous name")
        names[name] = safe
        schema = spec.get("parameters") or {}
        schema["type"] = "object"
        schema["required"] = spec.get("required") or schema.get("required") or []
        schema.setdefault("properties", {})
        for pr in schema["properties"].values():
            if isinstance(pr.get("type"), str):
                pr["type"] = KINDS.get(pr["type"], pr["type"])
        tools.append(
            {
                "type": "function",
                "function": dict(
                    name=safe, description=spec.get("description") or "", parameters=schema
                ),
            }
        )
    a, b = r["conversations"][:2]
    if a["from"] != "user" or b["from"] != "assistant":
        raise ValueError("role mismatch")
    text = b["value"].strip()
    m = dict(role="assistant", content=text)
    if text.startswith("[") and text.endswith("]") and len(text) < 4096:
        # Replace the API name only in function position. Never evaluate a call.
        table = {}
        for i, (old, new) in enumerate(sorted(names.items(), key=lambda v: -len(v[0]))):
            table[f"_fn{i}"] = new
            text = re.sub(r"(?<=[,\[])(\s*)" + re.escape(old) + r"(?=\s*\()", rf"\g<1>_fn{i}", text)
        node = ast.parse(text, mode="eval").body
        if not isinstance(node, ast.List) or not node.elts:
            raise ValueError("empty call")
        calls = []
        for c in node.elts:
            if not isinstance(c, ast.Call) or not isinstance(c.func, ast.Name) or c.args:
                raise ValueError("unknown call syntax")
            args = {arg.arg: ast.literal_eval(arg.value) for arg in c.keywords}
            if None in args or len(args) != len(c.keywords):
                raise ValueError("arguments")
            calls.append(
                dict(type="function", function=dict(name=table[c.func.id], arguments=args))
            )
        if not valid_calls(calls, tools):
            raise ValueError("schema")
        m = dict(role="assistant", content="", tool_calls=calls)
    elif "(" in text and "[" in text or text.startswith("[") or not text:
        raise ValueError("ambiguous refusal")
    return [dict(role="user", content=a["value"]), m], tools


def group(toolset):
    return sorted({t["function"]["name"].lower() for t in toolset})


def search_case(r):
    raw = r["messages"]
    if raw[-1]["role"] != "assistant" or raw[-1].get("tool_calls"):
        return None
    truth = str(r["metadata"]["ground_truth"]).strip().lower()
    if not truth or truth not in raw[-1]["content"].lower():
        return None
    replies = [json.loads(m["content"]) for m in raw if m["role"] == "tool"]
    if not replies:
        return None
    # Keep every action and an extract for every tool result, in original order.
    # Prefer upstream summaries. Do not use the answer to rank snippets.
    pieces = []
    for obj in replies:
        text = obj.get("answer") or ""
        if not text and obj.get("results"):
            text = obj["results"][0].get("content", "")
        if not text:
            return None
        sentences = re.split(r"(?<=[.!?])\s+", text)
        kept = []
        for s in sentences:
            if len(" ".join(kept + [s])) > max(220, 6500 // len(replies)):
                break
            kept.append(s)
        if not kept:
            return None
        pieces.append(one(dict(query=obj["query"], excerpt=" ".join(kept))))
    if truth not in " ".join(pieces).lower():
        return None
    msgs = clean_messages(raw, r["tools"])
    it = iter(pieces)
    for m in msgs:
        if m["role"] == "tool":
            m["content"] = next(it)
        elif m["role"] == "system":
            m["content"] = (
                "Use the search tool until the supplied extracts support a concise answer."
            )
    return msgs


def document_action(row):
    """Project the first turn onto a case-specific catalog of document tools.

    Preserve the user message, typed parameters, action names, and grouping.
    Drop discovery, generic shell tools and the upstream agent policy. If any
    action relies on an omitted tool, reject the entire turn.
    """
    import copy

    raw = row["messages"]
    end = next(j for j, m in enumerate(raw) if m["role"] == "assistant")
    if not raw[end].get("tool_calls"):
        return None
    prompt = [m for m in raw[:end] if m["role"] != "system"]
    if not prompt or any(m["role"] != "user" for m in prompt):
        return None
    tools = []
    for t in row["tools"]:
        fn = copy.deepcopy(t["function"])
        name = fn["name"]
        if name == "shell" or "discoverable" in name:
            continue
        # Such lookups share the same generic prose across unrelated ticket
        # datasets. Use the actual typed signature for these tools.
        if re.search("grep|find|search|_knowledge|guidance", name):
            fn.pop("description", None)
            for arg in fn["parameters"].get("properties", {}).values():
                arg.pop("description", None)
        tools.append(dict(type="function", function=fn))
    messages = clean_messages([*prompt, raw[end]], tools)
    return messages, tools


def agent(s):
    name = s.name
    for i, r in enumerate(source(s.root, name)):
        uid = r.get("uuid", i)
        try:
            only = None
            anchors = []
            tools = r.get("tools") or []
            if name == "ace":
                msgs, tools = ace_item(r)
                typ = "action" if msgs[-1].get("tool_calls") else "clarification"
            elif name == "knowledge":
                example = document_action(r)
                if not example:
                    s.reject("missing_document_action")
                    continue
                msgs, tools = example
                typ = "document_lookup_action"
            elif name == "search":
                msgs = search_case(r)
                if not msgs:
                    s.reject("search_evidence")
                    continue
                typ = "search_with_excerpts"
                anchors = ["knowledge-entity:" + str(r["metadata"].get("original_id") or uid)]
            elif name == "tool":
                msgs = clean_messages(r["messages"], tools)
                issued = [c["id"] for m in r["messages"] for c in m.get("tool_calls") or []]
                returned = [m["tool_call_id"] for m in r["messages"] if m["role"] == "tool"]
                if not issued or Counter(issued) != Counter(returned) or msgs[-1].get("tool_calls"):
                    s.reject("tool_result")
                    continue
                typ = "closed_dialogue"
            else:
                raw = r["messages"]
                mask = r["metadata"]["train_turns_mask"]
                if len(mask) != len(raw) or any(m.get("tool_calls") for m in raw):
                    continue
                only = [bool(mask[j]) for j, m in enumerate(raw) if m["role"] == "assistant"]
                msgs = clean_messages(raw, [])
                typ = "instruction_" + name
            family = group(tools) if tools else uid
            if name in ("tool", "ace", "knowledge"):
                anchors += ["api:" + key for key in family]
            if name == "search":
                family = anchors[0]
            if len(one(msgs)) + len(one(tools)) > 24000:
                s.reject("too_large")
                continue
            s.put(
                uid, digest(family), msgs, tools=tools or None, turns=only, tag=typ, anchors=anchors
            )
        except (
            ValueError,
            KeyError,
            AttributeError,
            IndexError,
            StopIteration,
            TypeError,
            SyntaxError,
            RecursionError,
            OverflowError,
        ):
            s.reject("unusable_schema")
        if s.stats["tokens"] > dict(
            ace=6500000, tool=6000000, knowledge=4300000, search=3000000
        ).get(name, 3200000):
            break
