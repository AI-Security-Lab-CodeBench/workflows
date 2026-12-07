"""Finite wire schemas for Qwen4's bounded JSON and single-call XML grammars."""

import json
import re
from typing import Final

from pydantic import JsonValue

from codebench_pipeline.agent_events import InferenceError
from codebench_pipeline.labeling_strict_schema import OBJECT

# Exclude control characters and JSON/XML string delimiters; printable ASCII
# and Russian text cost at most two UTF-8 bytes per allowed code point.
_ASCII: Final = r"[!#-;=?-\[\]-~]"
_ASCII_PROSE: Final = r"[ !#-;=?-\[\]-~]"
_PROSE: Final = r"[ !#-;=?-\[\]-~А-Яа-яЁё]"
_NONSPACE_PROSE: Final = r"[!#-;=?-\[\]-~А-Яа-яЁё]"
_COMPLETE_SENTENCE: Final = frozenset({
    "justification", "detail", "description", "rationale", "grounding_rationale", "failure_detail",
})
_TEXT_BYTES: Final = {
    "statement": 96, "applies_when": 64, "justification": 128, "detail": 96,
    "description": 256, "rationale": 192, "grounding_rationale": 192, "explanation": 96,
    "question": 192, "working_note": 192, "gap": 192, "incompatible_fact": 96, "same_conditions_because": 96,
    "failure_detail": 192, "reason": 96,
}
_FINAL_PROSE: Final = frozenset({"description", "rationale", "grounding_rationale", "justification", "failure_detail"})
_ASCII_BYTES: Final = {"query": 180, "url": 256, "failure_code": 32, "public_terms": 24}
_COUNTS: Final = {
    "upsert": 2, "withdraw": 4, "passages": 2, "premises": 2, "facts": 2,
    "opposing_passages": 2, "public_terms": 2, "disagreements": 2,
}


def fits_fetch_url(url: str) -> bool:
    return re.fullmatch(rf"{_ASCII}{{1,{_ASCII_BYTES['url']}}}", url) is not None


class OutputBoundExceeded(InferenceError):
    """The offered response cannot fit its visible-output reservation."""


def _literal_size(value: JsonValue) -> int:
    return len(json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode())


def finite_schema(
    schema: dict[str, JsonValue], *, visible: int, tool_name: str | None = None, expand_prose: bool = False,
    prose_limits: dict[str, int] | None = None, facts_per_basis: int = 2,
) -> dict[str, JsonValue]:
    """Prove a conservative visible-token upper bound before inference.

    Qwen's byte-fallback vocabulary uses at least one byte per ordinary
    output token. Explicit grammar permits at most one whitespace byte at
    each separator. Include the XML wrapper, reasoning delimiter and EOS.
    """
    definitions = OBJECT.validate_python(schema.get("$defs", {}))
    prose_percent = 100
    limits: dict[str, int] = {}

    def limit(
        node: dict[str, JsonValue], field: str, *, xml: bool = False,
    ) -> tuple[dict[str, JsonValue], int]:
        if isinstance(reference := node.get("$ref"), str):
            return limit(OBJECT.validate_python(definitions[reference.removeprefix("#/$defs/")]), field, xml=xml)
        if "const" in node:
            return {"enum": [node["const"]]}, _literal_size(node["const"])
        if isinstance(values := node.get("enum"), list) and values:
            return {"enum": values}, max(map(_literal_size, values))
        if isinstance(variants := node.get("anyOf"), list) and variants:
            sizes = [limit(OBJECT.validate_python(item), field, xml=xml) for item in variants]
            return {"anyOf": [item for item, _ in sizes]}, max(size for _, size in sizes)
        match node.get("type"):
            case "object":
                properties = OBJECT.validate_python(node["properties"])
                result: dict[str, JsonValue] = {}
                size = 4
                for name, child in properties.items():
                    result[name], maximum = limit(OBJECT.validate_python(child), name)
                    if xml:
                        tag = f"<parameter={name}></parameter>"
                        size += len(tag.encode()) + 3 + maximum
                    else:
                        size += _literal_size(name) + 6 + maximum
                return {
                    "type": "object", "properties": result,
                    "required": list[JsonValue](result), "additionalProperties": False,
                }, size
            case "array":
                count = node.get("maxItems")
                if field in _COUNTS:
                    ceiling = facts_per_basis if field == "facts" else _COUNTS[field]
                    count = min(count, ceiling) if isinstance(count, int) else ceiling
                if not isinstance(count, int):
                    raise InferenceError(f"No bounded collection limit for {field}")
                if not count:
                    return {"type": "array", "items": {"type": "null"}, "maxItems": 0}, 3
                item, size = limit(OBJECT.validate_python(node["items"]), field)
                return {
                    "type": "array", "items": item, "minItems": node.get("minItems", 0), "maxItems": count,
                }, 4 + count * (3 + size)
            case "string":
                minimum = node.get("minLength", 0)
                minimum = minimum if isinstance(minimum, int) else 0
                if field in _TEXT_BYTES:
                    size = _TEXT_BYTES[field]
                    if field in _FINAL_PROSE and prose_percent > 100:
                        size = size * prose_percent // 100
                        if isinstance(maximum := node.get("maxLength"), int):
                            size = min(size, maximum)
                    if field in _COMPLETE_SENTENCE:
                        pattern = f"^(?:{_ASCII_PROSE}{{1,{size - 1}}}|{_PROSE}{{1,{size // 2 - 1}}})[.!?]$"
                        limits[field] = size // 2
                    elif field == "gap" and minimum:
                        pattern = (
                            f"^(?:{_ASCII}{_ASCII_PROSE}{{{minimum - 1},{size - 1}}}|"
                            f"{_NONSPACE_PROSE}{_PROSE}{{{minimum - 1},{size // 2 - 1}}})$"
                        )
                    else:
                        pattern = f"^(?:{_ASCII_PROSE}{{{minimum},{size}}}|{_PROSE}{{{minimum},{size // 2}}})$"
                    return {"type": "string", "pattern": pattern}, size + 2
                if field in _ASCII_BYTES:
                    size = _ASCII_BYTES[field]
                    alphabet = _PROSE if field == "query" else _ASCII
                    maximum = size // 2 if field == "query" else size
                    return {"type": "string", "pattern": f"^{alphabet}{{{minimum},{maximum}}}$"}, size + 2
                if node.get("pattern") == r"^[a-f0-9]{64}$":
                    return {"type": "string", "pattern": node["pattern"]}, 66
                if node.get("pattern") == r"^[a-z][a-z0-9_]{0,47}$":
                    return {"type": "string", "pattern": node["pattern"]}, 50
                raise InferenceError(f"No bounded string limit for {field}")
            case "boolean":
                return {"type": "boolean"}, 5
            case "null":
                return {"type": "null"}, 4
            case _:
                raise InferenceError(f"No bounded representation for {field}")

    wrapper = 12 if tool_name is None else len(tool_name) + 63
    wire, maximum = limit(schema, "output", xml=tool_name is not None)
    if prose_limits is not None:
        prose_limits.update(limits)
    if maximum + wrapper > visible:
        raise OutputBoundExceeded(
            f"Finite {tool_name or 'JSON'} output requires {maximum + wrapper} tokens; reserved {visible}"
        )
    if expand_prose:
        # Keep the original proportions. Size the worst complete branch, including
        # decision fields, fact keys and wire framing, for each candidate expansion.
        lower, upper = 101, 400
        while lower <= upper:
            prose_percent = (lower + upper) // 2
            expanded, maximum = limit(schema, "output", xml=tool_name is not None)
            if maximum + wrapper <= visible:
                wire = expanded
                if prose_limits is not None:
                    prose_limits.update(limits)
                lower = prose_percent + 1
            else:
                upper = prose_percent - 1
    return wire
