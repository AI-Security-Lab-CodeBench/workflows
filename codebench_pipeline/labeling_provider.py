from __future__ import annotations

import json
from dataclasses import dataclass, field
from http.client import HTTPException
from typing import Literal
from urllib.error import HTTPError

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as SchemaValidationError
from jsonschema.protocols import Validator
from pydantic import BaseModel, ConfigDict, JsonValue

from codebench_pipeline.agent_events import InferenceError, parse_json
from codebench_pipeline.batch_labeling_protocol import Completion
from codebench_pipeline.labeling_claims import ClaimReview, ReviewAnswers, RowClaims
from codebench_pipeline.labeling_jury_protocol import JuryVerdict
from codebench_pipeline.labeling_strict_schema import OBJECT, provider_schema, strict_tool_parameters
from codebench_pipeline.model_config import ModelConfig
from codebench_pipeline.openai_transport import (
    complete,
    inference_agent,
    inference_gateway,
    parse_completion,
    strict_schema,
)
from codebench_pipeline.storage import fingerprint


class _Wire(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True)


class _Function(_Wire):
    name: Literal["finalize", "query", "page_fetch", "score_tree", "edit_claims", "finish_facts", "request_facts"]
    description: str
    parameters: dict[str, JsonValue]


class _Tool(_Wire):
    type: Literal["function"]
    function: _Function


class _Forced(_Wire):
    type: Literal["function"]
    function: _FunctionName


class _FunctionName(_Wire):
    name: Literal["finalize", "finish_facts"]


class _ActionRequest(_Wire):
    model: str
    tools: tuple[_Tool, ...]
    tool_choice: Literal["required"] | _Forced
    stream: Literal[False]


def _require_strict_http(model: ModelConfig) -> str:
    if model.provider == "native":
        raise InferenceError("Native authentication has no configured strict worker provider")
    if model.base_url is None or model.structured_output != "json_schema":
        raise InferenceError("Labeling roles require an explicit strict JSON Schema endpoint")
    return model.base_url.rstrip("/") + "/chat/completions"


def _validator(schema: dict[str, JsonValue]) -> Validator:
    return Draft202012Validator(schema)


class GatewayToolRejection(InferenceError):
    """Public terminal generation error from the shared gateway."""

    @classmethod
    def from_http(cls, error: HTTPError) -> "GatewayToolRejection | None":
        if error.code != 422 or not inference_gateway():
            return None
        try:
            body: bytes = error.read(513)
            if len(body) > 512:
                return None
            envelope = parse_json(body.decode())
        except (HTTPException, OSError, ValueError, RecursionError, InferenceError):
            return None
        for reason in (
            "Required tool call did not match the offered function schema",
            "Required tool call exceeded its output token budget",
        ):
            if envelope == {"error": {"code": "422", "message": reason}}:
                return cls(f"Model request failed (HTTP 422): {reason}.")
        return None


@dataclass(frozen=True, slots=True)
class StrictHTTP:
    model: ModelConfig
    key: str | None = field(default=None, repr=False)

    def check_credential(self) -> None:
        if self.model.api_key_env is not None and (
            not self.key or not self.key.strip() or "\r" in self.key or "\n" in self.key
        ):
            raise InferenceError("Configured strict provider credential is missing or invalid")

    def send(self, body: bytes) -> bytes:
        url = _require_strict_http(self.model)
        self.check_credential()
        try:
            response = complete(url, body, self.key, self.model.timeout_seconds).body
        except HTTPError as error:
            with error:
                if rejection := GatewayToolRejection.from_http(error):
                    raise rejection from None
                raise InferenceError(f"Strict provider rejected the request (HTTP {error.code})") from None
        except (HTTPException, OSError, ValueError):
            raise InferenceError("Strict provider request failed") from None
        text = response.decode(errors="replace")
        if self.key and (self.key in text or json.dumps(self.key, ensure_ascii=True)[1:-1] in text):
            raise InferenceError("Strict provider response contained sensitive data")
        return response


@dataclass(frozen=True, slots=True)
class TypedJury:
    transport: StrictHTTP

    @property
    def binding(self) -> str:
        return fingerprint(["strict-chat-jury-v2", self.transport.model.model_dump(mode="json")])

    def judge(self, system: str, prompt: str) -> bytes:
        return self._review(system, prompt, "jury_verdict", JuryVerdict).model_dump_json().encode()

    def review_claims(self, system: str, prompt: str, state: RowClaims) -> ClaimReview:
        answers = self._review(system, prompt, "claim_review", ReviewAnswers, state.review_schema())
        try:
            return answers.verdict()
        except ValueError as error:
            raise InferenceError("Strict jury response did not supply a valid claim review") from error

    def _review[T: BaseModel](self, system: str, prompt: str, name: str, contract: type[T],
                              wire_schema: dict[str, JsonValue] | None = None) -> T:
        model = self.transport.model
        schema = OBJECT.validate_python(strict_schema(wire_schema or OBJECT.validate_python(contract.model_json_schema())))
        body: dict[str, JsonValue] = {
            "model": model.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": name, "strict": True, "schema": provider_schema(schema)},
            },
            "max_completion_tokens": model.max_output_tokens,
            "stream": False,
        }
        if model.temperature is not None:
            body["temperature"] = model.temperature
        with inference_agent("labeling"):
            raw = self.transport.send(OBJECT.dump_json(body))
        try:
            completion = parse_completion(raw.decode())
            if completion.model != model.model:
                raise InferenceError("Observed jury model differs from configured model")
            text = completion.text()
            if self.transport.key and self.transport.key in text:
                raise InferenceError("Strict jury response contained sensitive data")
            _validator(schema).validate(parse_json(text))
            verdict = contract.model_validate_json(text)
        except (SchemaValidationError, ValueError, RecursionError):
            raise InferenceError("Strict jury response did not match its schema") from None
        return verdict


@dataclass(frozen=True, slots=True)
class StrictSolo:
    model: ModelConfig

    @property
    def binding(self) -> str:
        return fingerprint(["strict-chat-tools-v2", self.model.model_dump(mode="json")])

    def prepare(self, body: bytes) -> SoloTurn:
        _ = _require_strict_http(self.model)
        try:
            request = _ActionRequest.model_validate_json(body)
            if request.model != self.model.model:
                raise InferenceError("Request model differs from configured alternate labeler")
            tools = {tool.function.name: tool.function for tool in request.tools}
            terminators = set(tools) & {"finalize", "finish_facts"}
            if (len(tools) != len(request.tools) or len(terminators) != 1
                or (isinstance(request.tool_choice, _Forced) and set(tools) != {request.tool_choice.function.name})):
                raise InferenceError("Invalid tool selection for alternate labeler")
            schemas = {name: strict_tool_parameters(name, function.parameters) for name, function in tools.items()}
            outgoing = OBJECT.validate_python(parse_json(body.decode()))
            outgoing.pop("chat_template_kwargs", None)
            outgoing["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": function.description,
                        "strict": True,
                        "parameters": provider_schema(schemas[name]),
                    },
                }
                for name, function in tools.items()
            ]
            outgoing["parallel_tool_calls"] = False
            return SoloTurn(OBJECT.dump_json(outgoing), self.model.model, schemas, isinstance(request.tool_choice, _Forced))
        except (ValueError, KeyError, RecursionError):
            raise InferenceError("Invalid strict alternate-labeler request schema") from None


@dataclass(frozen=True, slots=True)
class SoloTurn:
    body: bytes
    model: str
    schemas: dict[str, dict[str, JsonValue]]
    forced: bool

    def validate(self, raw: bytes) -> None:
        try:
            completion = Completion.model_validate(parse_json(raw.decode()))
            if completion.model != self.model:
                raise InferenceError("Observed alternate labeler model differs from configured model")
            choice = completion.choices[0]
            calls = choice.message.tool_calls
            if (
                not completion.finished_tool_call(forced=self.forced)
                or choice.message.content not in (None, "")
                or len(calls) != 1
                or not calls[0].id.strip()
                or calls[0].function.name not in self.schemas
            ):
                raise InferenceError("Alternate labeler did not return one complete offered tool call")
            call = calls[0]
            arguments = parse_json(call.function.arguments)
            _validator(self.schemas[call.function.name]).validate(arguments)
        except SchemaValidationError:
            raise InferenceError("Alternate labeler arguments did not match the strict tool schema") from None
        except (ValueError, RecursionError):
            raise InferenceError("Invalid alternate-labeler response") from None
