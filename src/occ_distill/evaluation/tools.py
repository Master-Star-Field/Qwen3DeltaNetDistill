"""Parse native OCC tool calls using declared parameter types."""

import re
import json


def parse_tools(text, schemas):
    calls = []

    for body in re.findall(r"<tool_call>(.*?)</tool_call>", text, re.S):
        # Native OCC/Qwen3.5 XML. JSON tool calls are also unambiguous when generated.
        if body.strip().startswith("{"):
            call = json.loads(body)
            calls.append({"name": call["name"], "arguments": call["arguments"]})
            continue

        for name, content in re.findall(r"<function=([^>]+)>(.*?)</function>", body, re.S):
            arguments = {}
            fields = schemas.get(name, {}).get("parameters", {}).get("properties", {})

            for key, raw in re.findall(r"<parameter=([^>]+)>(.*?)</parameter>", content, re.S):
                raw = raw.strip()
                kind = fields.get(key, {}).get("type", "string")

                if kind in (
                    "integer",
                    "float",
                    "number",
                    "boolean",
                    "array",
                    "object",
                    "dict",
                    "tuple",
                ):
                    try:
                        value = json.loads(raw)
                    except json.JSONDecodeError:
                        value = raw
                else:
                    value = raw

                arguments[key] = value

            calls.append({"name": name.strip(), "arguments": arguments})

    return calls
