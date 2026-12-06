"""Use explicit bounded XGrammar tags while preserving Qwen's tool wire format."""

import json
import re
from typing import Any, cast


def _literal(value: str) -> dict[str, object]:
    return {"type": "const_string", "value": value}


def _schema_format(schema: object) -> dict[str, object]:
    return {"type": "json_schema", "json_schema": schema, "style": "json", "max_whitespace_cnt": 1}


def _parameter_value(schema: dict[str, Any]) -> dict[str, object]:
    if "anyOf" in schema:
        return {"type": "or", "elements": [_parameter_value(branch) for branch in schema["anyOf"]]}
    if "enum" in schema:
        return {"type": "or", "elements": [
            _literal(value if isinstance(value, str) else json.dumps(value, separators=(",", ":")))
            for value in schema["enum"]
        ]}
    if schema.get("type") == "string":
        pattern = schema.get("pattern")
        if not isinstance(pattern, str):
            raise ValueError("Bounded Qwen XML strings require a pattern")
        return {"type": "regex", "pattern": pattern}
    return _schema_format(schema)


def _xml_parameters(schema: dict[str, Any]) -> dict[str, object]:
    if "anyOf" in schema:
        return {"type": "or", "elements": [_xml_parameters(branch) for branch in schema["anyOf"]]}
    # The native XML schema format permits whitespace inside parameter tags.
    # Qwen's parser can keep it as value data, invalidating raw strings.
    # Frame each value exactly; only nested JSON needs separator whitespace.
    properties = schema.get("properties")
    if not isinstance(properties, dict) or set(properties) != set(schema.get("required", [])):
        raise ValueError("Bounded Qwen XML requires a fixed set of parameters")
    elements = [
        {
            "type": "tag", "begin": f"<parameter={name}>",
            "content": _parameter_value(value), "end": "</parameter>\n",
        }
        for name, value in properties.items()
    ]
    return {"type": "sequence", "elements": elements} if elements else _literal("")


def _parser_schema(schema: dict[str, Any]) -> dict[str, Any]:
    if "anyOf" not in schema:
        return schema
    # The native parser reads field types from root properties only. Keep the
    # original branches in the decoding grammar and the caller's validator.
    fields: dict[str, list[dict[str, Any]]] = {}
    for branch in schema["anyOf"]:
        for name, value in _parser_schema(branch)["properties"].items():
            values = fields.setdefault(name, [])
            if value not in values:
                values.append(value)
    return {**schema, "properties": {
        name: values[0] if len(values) == 1 else {"anyOf": values} for name, values in fields.items()
    }}


def bounded_output(fields: dict[str, object]) -> tuple[dict[str, object], dict[str, object]]:
    """Return client fields plus the grammar sent in the trusted upstream body."""
    tools = fields.get("tools")

    if not isinstance(tools, list):
        response = cast(dict[str, dict[str, object]], fields["response_format"])
        tag = {"type": "structural_tag", "format": _schema_format(response["json_schema"]["schema"])}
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
        schema = function["parameters"]
        if forced is None or name == forced:
            alternatives.append({
                "type": "tag", "begin": f"<tool_call>\n<function={name}>\n",
                "content": _xml_parameters(schema),
                "end": "</function>\n</tool_call>",
            })
        upstream.append({**tool, "function": {**function, "strict": False, "parameters": _parser_schema(schema)}})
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
