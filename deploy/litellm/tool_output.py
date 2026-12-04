"""Check completed required tool calls against the functions the client offered."""

import json
import re
from typing import NotRequired, TypedDict, cast

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from jsonschema.protocols import Validator
from litellm import ModelResponse
from litellm.types.utils import ChatCompletionMessageToolCall, Message
from litellm.types.utils import Function as CallFunction
from pydantic import JsonValue
from referencing import Registry
from referencing.exceptions import Unresolvable

TOOL_ERROR_HEADER = "x-codebench-tool-error"


class Function(TypedDict):
    name: str
    parameters: NotRequired[dict[str, object]]
    strict: NotRequired[bool]


class Tool(TypedDict):
    function: Function


def required_tool(fields: dict[str, object]) -> bool:
    choice = fields.get("tool_choice")
    return bool(fields.get("tools")) and (
        choice == "required" or isinstance(choice, dict) and cast(dict[str, object], choice).get("type") == "function"
    )


def tool_error(fields: dict[str, object], response: ModelResponse) -> str | None:
    if not required_tool(fields):
        return None
    offers = cast(list[Tool], fields["tools"])
    schemas = {t["function"]["name"]: t["function"].get("parameters", {}) for t in offers if "function" in t}
    choice = fields["tool_choice"]
    forced = cast(Tool, choice)["function"]["name"] if isinstance(choice, dict) else None
    for result in response.choices:
        if result.finish_reason == "length":
            return "length"
        message = getattr(result, "message", None)
        if (
            not isinstance(message, Message) or result.finish_reason not in ("stop", "tool_calls")
            or getattr(message, "refusal", None)
        ):
            continue
        calls = message.tool_calls or []
        if not calls or (fields.get("parallel_tool_calls") is False and len(calls) != 1):
            return "arguments"
        for call in calls:
            if not isinstance(call, ChatCompletionMessageToolCall):
                return "arguments"
            function = getattr(call, "function", None)
            if not isinstance(function, CallFunction) or function.name not in schemas:
                return "arguments"
            name = function.name
            if forced is not None and name != forced:
                return "arguments"
            try:
                args = json.loads(function.arguments)
                if not isinstance(args, dict):
                    return "arguments"
                # Tool schemas are request data. Resolve local definitions only;
                # never retrieve a remote reference while checking a response.
                validator = Draft202012Validator(schemas[name], registry=Registry())
                cast(Validator, validator).validate(cast(dict[str, JsonValue], args))
            except (json.JSONDecodeError, ValidationError):
                return "arguments"
            except (Unresolvable, SchemaError, RecursionError, re.error, TypeError, ValueError):
                # The gateway cannot validate this schema locally. Leave its
                # semantics to the caller rather than looping on a schema error.
                continue
    return None


def strict_retry_body(fields: dict[str, object]) -> bytearray:
    offers = cast(list[Tool], fields["tools"])
    tools = [
        {**t, "function": {**t["function"], "strict": True}} if "function" in t else t
        for t in offers
    ]
    return bytearray(json.dumps({**fields, "tools": tools}, ensure_ascii=False, separators=(",", ":")).encode())
