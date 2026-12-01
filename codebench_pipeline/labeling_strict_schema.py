from typing import Final

from pydantic import JsonValue, TypeAdapter

from codebench_pipeline.openai_transport import strict_schema

OBJECT: Final = TypeAdapter(dict[str, JsonValue])


def strict_tool_parameters(name: str, schema: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Encode the host's tool contract in the provider's strict schema subset."""
    if name == "finalize":
        envelope = OBJECT.validate_python(schema["properties"])
        outcome = OBJECT.validate_python(envelope["outcome"])
        fields = OBJECT.validate_python(outcome["properties"])
        quotes = OBJECT.validate_python(fields["grounding_quotes"])
        offered = OBJECT.validate_python(quotes["properties"])
        quote_properties: dict[str, JsonValue] = {
            identity: {"anyOf": [quote, {"type": "null"}]}
            for identity, quote in offered.items()
        }
        fields["grounding_quotes"] = {
            **quotes,
            "description": "Use the exact offered quote for selected evidence IDs and null for all other IDs.",
            "properties": quote_properties,
        }
        schema = {**schema, "properties": {**envelope, "outcome": {**outcome, "properties": fields}}}
    return OBJECT.validate_python(strict_schema(schema))


def provider_schema(schema: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Project to portable strict keywords, retaining every constraint for local validation."""
    result = {key: value for key, value in schema.items() if key not in {"uniqueItems", "minLength", "maxLength"}}
    for key in ("properties", "$defs"):
        if (children := schema.get(key)) is not None:
            result[key] = {
                name: provider_schema(OBJECT.validate_python(child))
                for name, child in OBJECT.validate_python(children).items()
            }
    if isinstance(items := schema.get("items"), dict):
        result["items"] = provider_schema(items)
    if isinstance(alternatives := schema.get("anyOf"), list):
        result["anyOf"] = [provider_schema(OBJECT.validate_python(child)) for child in alternatives]
    return result
