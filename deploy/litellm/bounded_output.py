"""Use explicit bounded XGrammar tags while preserving Qwen's tool wire format."""

import json
import re
from typing import Any, cast


def bounded_output(fields: dict[str, object]) -> tuple[dict[str, object], dict[str, object]]:
    """Return client fields plus the grammar sent in the trusted upstream body."""
    tools = fields.get("tools")

    def schema_format(schema: object, style: str) -> dict[str, object]:
        return {"type": "json_schema", "json_schema": schema, "style": style, "max_whitespace_cnt": 1}

    if not isinstance(tools, list):
        response = cast(dict[str, dict[str, object]], fields["response_format"])
        tag = {"type": "structural_tag", "format": schema_format(response["json_schema"]["schema"], "json")}
        return {**fields, "response_format": tag}, {}

    offered = cast(list[dict[str, dict[str, Any]]], tools)
    choice = fields["tool_choice"]
    forced = None
    if isinstance(choice, dict):
        target = choice.get("function")
        if not isinstance(target, dict) or not isinstance(forced := target.get("name"), str):
            raise ValueError("Invalid bounded Qwen forced tool")
    alternatives: list[dict[str, object]] = []
    upstream: list[dict[str, object]] = []
    for tool in offered:
        function = tool["function"]
        name = function["name"]
        if not isinstance(name, str) or re.fullmatch(r"[a-z][a-z0-9_]{0,47}", name) is None:
            raise ValueError("Invalid bounded Qwen tool name")
        upstream.append({**tool, "function": {**function, "strict": False}})
        if forced is None or name == forced:
            alternatives.append({
                "type": "tag", "begin": f"<tool_call>\n<function={name}>\n",
                "content": schema_format(function["parameters"], "qwen_xml"),
                "end": "\n</function>\n</tool_call>",
            })
    if not alternatives:
        raise ValueError("Unknown bounded Qwen forced tool")
    tag = {
        "type": "structural_tag",
        "format": alternatives[0] if len(alternatives) == 1 else {"type": "or", "elements": alternatives},
    }
    # Auto parsing preserves the native Qwen tool objects. The explicit tag,
    # rather than the auto parser's default grammar, requires one offered call.
    return {**fields, "tools": upstream, "tool_choice": "auto", "parallel_tool_calls": True}, {
        "structured_outputs": {"structural_tag": json.dumps(tag, ensure_ascii=False)},
    }
