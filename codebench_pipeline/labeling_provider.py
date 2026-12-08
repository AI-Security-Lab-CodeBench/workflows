from __future__ import annotations

import json
from dataclasses import dataclass, field
from http.client import HTTPException
from typing import Literal
from urllib.error import HTTPError

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as SchemaValidationError
from jsonschema.protocols import Validator
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

from codebench_pipeline.agent_events import InferenceError, parse_json
from codebench_pipeline.batch_labeling_protocol import Completion
from codebench_pipeline.dataset_records import LabelDecision
from codebench_pipeline.labeling_bounded_schema import finite_schema
from codebench_pipeline.labeling_budget import ASSESS, ENDORSE, FINALIZE, VERIFY, CallBudget, RowBudget
from codebench_pipeline.labeling_claims import ClaimReview, ReviewAnswers, RowClaims
from codebench_pipeline.labeling_decision_handoff import COMMIT_TOOL, EXPLAIN_TOOL
from codebench_pipeline.labeling_jury_protocol import AssessmentAnswer, IndependentAssessment, JuryVerdict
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

_OBJECTS = TypeAdapter(list[dict[str, JsonValue]])


def _direct_prose_guidance(prose_limits: dict[str, tuple[int, int]]) -> str:
    limits = ", ".join(
        f"{field}: {russian} Russian / {ascii_only} ASCII"
        for field, (ascii_only, russian) in sorted(prose_limits.items())
    )
    return (
        f"Maximum characters per field (including punctuation): {limits}. "
        "Keep it sharp. Write one short, complete sentence per explanation field. "
        "For each decision, state the decisive fact and why it supports that decision. "
        "Keep any condition that could change the decision. Skip background, repeated command text, "
        "and secondary reasons. Finish comfortably below the field limit. "
        "If a sentence won't fit, rewrite it shorter; never cut it off."
    )


class _Wire(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True)


class _Function(_Wire):
    name: Literal[
        "finalize", "query", "page_fetch", "fetch_discovered", "score_tree", "edit_claims", "finish_facts", "request_facts",
        "commit_decision", "explain_decision", "search_saved_docs",
    ]
    description: str
    parameters: dict[str, JsonValue]


class _Tool(_Wire):
    type: Literal["function"]
    function: _Function


class _Forced(_Wire):
    type: Literal["function"]
    function: _FunctionName


class _FunctionName(_Wire):
    name: Literal["finalize", "finish_facts", "commit_decision", "explain_decision"]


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
    budget: RowBudget | None = None
    reserve: int = 0

    @property
    def binding(self) -> str:
        return fingerprint(["strict-chat-jury-v2", self.transport.model.model_dump(mode="json")])

    def judge(self, system: str, prompt: str) -> bytes:
        schema = OBJECT.validate_python(JuryVerdict.model_json_schema())
        properties = OBJECT.validate_python(schema["properties"])
        properties.pop("adjustments")
        properties.pop("assessment_sha256")
        definitions = OBJECT.validate_python(schema["$defs"])
        schema["$defs"] = {name: definitions[name] for name in ("GroundedDisagreement", "ProposalField")}
        schema["properties"] = properties
        return self._verdict(system, prompt, "jury_verdict", schema)

    def assess(self, system: str, prompt: str) -> AssessmentAnswer:
        schema = OBJECT.validate_python(AssessmentAnswer.model_json_schema())
        if self.budget is not None:
            offer = OBJECT.validate_json(prompt)
            definitions = OBJECT.validate_python(schema["$defs"])
            pins = [pin["key"] for pin in _OBJECTS.validate_python(offer["pins"])]
            basis = OBJECT.validate_python(definitions["FactBasis"])
            basis_fields = OBJECT.validate_python(basis["properties"])
            facts = OBJECT.validate_python(basis_fields["facts"])
            basis_fields["facts"] = {**facts, "items": {"enum": pins}}
            definitions["FactBasis"] = {**basis, "properties": basis_fields}
            decisions = OBJECT.validate_python(definitions["PolicyDecisions"])
            properties = OBJECT.validate_python(decisions["properties"])
            properties["risk_id"] = {"enum": offer["allowed_risk_ids"]}
            definitions["PolicyDecisions"] = {**decisions, "properties": properties}
            variants: list[JsonValue] = [{
                "type": "object", "properties": {
                    "decisions": {"type": "null"}, "missing": {"$ref": "#/$defs/FactQuestion"},
                },
            }]
            if pins:
                variants.insert(0, {
                    "type": "object", "properties": {
                        "decisions": {"$ref": "#/$defs/PolicyDecisions"}, "missing": {"type": "null"},
                    },
                })
            schema = OBJECT.validate_python({
                "$defs": definitions,
                "anyOf": variants,
            })
        return self._review(system, prompt, "policy_assessment", AssessmentAnswer, ASSESS, schema)

    def compare(self, system: str, prompt: str) -> bytes:
        return self._verdict(system, prompt, "policy_comparison", OBJECT.validate_python(JuryVerdict.model_json_schema()))

    def _verdict(self, system: str, prompt: str, name: str, schema: dict[str, JsonValue]) -> bytes:
        if self.budget is None:
            return self._review(system, prompt, name, JuryVerdict, ENDORSE, schema).model_dump_json().encode()
        offer = OBJECT.validate_json(prompt)
        passages = OBJECT.validate_python(offer["bounded_passages"])
        properties = OBJECT.validate_python(schema["properties"])
        definitions = OBJECT.validate_python(schema["$defs"])
        disagreement = OBJECT.validate_python(definitions["GroundedDisagreement"])
        objection = OBJECT.validate_python(disagreement["properties"])
        del objection["quote"]
        objection["evidence_id"] = {"enum": list[JsonValue](passages)}
        definitions["GroundedDisagreement"] = {**disagreement, "properties": objection}
        del properties["draft_sha256"]
        comparison = "assessment_sha256" in properties
        if comparison:
            del properties["assessment_sha256"]
            basis = OBJECT.validate_python(definitions["FactBasis"])
            basis_fields = OBJECT.validate_python(basis["properties"])
            facts = OBJECT.validate_python(basis_fields["facts"])
            basis_fields["facts"] = {**facts, "maxItems": 1, "items": {"enum": offer["pin_keys"]}}
            definitions["FactBasis"] = {**basis, "properties": basis_fields}
        agree: dict[str, JsonValue] = {
            **properties, "verdict": {"enum": ["agree"]},
            "disagreements": {"type": "array", "maxItems": 0},
        }
        disagree: dict[str, JsonValue] = {
            **properties, "verdict": {"enum": ["disagree"]},
            "disagreements": {"type": "array", "minItems": 1, "maxItems": 2,
                              "items": {"$ref": "#/$defs/GroundedDisagreement"}},
        }
        if comparison:
            assessment_data = OBJECT.validate_python(offer["independent_assessment"])
            assessment = IndependentAssessment.model_validate_json(OBJECT.dump_json(assessment_data))
            proposal = OBJECT.validate_python(offer["proposal"])
            label = LabelDecision.model_validate(proposal["label"])
            axes = sorted(assessment.decisions.differences(label))
            agree["adjustments"] = {
                "type": "object", "properties": {axis: {"$ref": "#/$defs/FactBasis"} for axis in axes},
            }
            disagree["adjustments"] = {"type": "object", "properties": {}}
        return self._review(
            system, prompt, name, JuryVerdict, ENDORSE,
            {"$defs": definitions, "anyOf": [
                {"type": "object", "properties": agree},
                {"type": "object", "properties": disagree},
            ]},
            receipt_fields={"draft_sha256": offer["draft_sha256"],
                            **({"assessment_sha256": offer["assessment_sha256"]} if comparison else {})},
            passages=passages,
        ).model_dump_json().encode()

    def review_claims(self, system: str, prompt: str, state: RowClaims) -> ClaimReview:
        schema = state.review_schema()
        if self.budget is not None:
            offer = OBJECT.validate_json(prompt)
            slots = OBJECT.validate_python(schema["properties"])
            definitions = OBJECT.validate_python(schema["$defs"])
            revision: dict[str, JsonValue] = {"enum": [state.revision]}
            findings = OBJECT.validate_python(slots["findings"])
            if isinstance(alternatives := findings.get("anyOf"), list):
                findings = OBJECT.validate_python(alternatives[0])
            variants: list[JsonValue] = [{
                "type": "object", "properties": {
                    "revision": revision, "findings": findings, "conflict": {"type": "null"},
                },
            }]
            if state.pins and offer["new_passages"]:
                conflict = OBJECT.validate_python(definitions["PinConflict"])
                properties = OBJECT.validate_python(conflict["properties"])
                properties["pinned_key"] = {"enum": [pin.claim.key for pin in state.pins]}
                opposing = OBJECT.validate_python(properties["opposing_passages"])
                properties["opposing_passages"] = {**opposing, "items": {"enum": offer["new_passages"]}}
                definitions["PinConflict"] = {**conflict, "properties": properties}
                variants.append({
                    "type": "object", "properties": {
                        "revision": revision, "findings": {"type": "null"},
                        "conflict": {"$ref": "#/$defs/PinConflict"},
                    },
                })
            schema = OBJECT.validate_python({"$defs": definitions, "anyOf": variants})
        answers = self._review(system, prompt, "claim_review", ReviewAnswers, VERIFY, schema)
        try:
            return answers.verdict()
        except ValueError as error:
            raise InferenceError("Strict jury response did not supply a valid claim review") from error

    def _review[T: BaseModel](self, system: str, prompt: str, name: str, contract: type[T],
                              profile: CallBudget,
                              wire_schema: dict[str, JsonValue] | None = None,
                              *, receipt_fields: dict[str, JsonValue] | None = None,
                              passages: dict[str, JsonValue] | None = None) -> T:
        model = self.transport.model
        schema = OBJECT.validate_python(strict_schema(wire_schema or OBJECT.validate_python(contract.model_json_schema())))
        if self.budget is not None:
            schema = finite_schema(schema, visible=profile.visible)
        body: dict[str, JsonValue] = {
            "model": model.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": name, "strict": True,
                                "schema": schema if self.budget is not None else provider_schema(schema)},
            },
            "max_completion_tokens": model.max_output_tokens,
            "stream": False,
        }
        if model.temperature is not None:
            body["temperature"] = model.temperature
        if self.budget is not None:
            profile.configure(body)

        def send() -> bytes:
            return self.transport.send(OBJECT.dump_json(body))

        with inference_agent("labeling"):
            raw = self.budget.generate(profile, self.reserve, send) if self.budget is not None else send()
        try:
            completion = parse_completion(raw.decode())
            if completion.model != model.model:
                raise InferenceError("Observed jury model differs from configured model")
            text = completion.text()
            if self.transport.key and self.transport.key in text:
                raise InferenceError("Strict jury response contained sensitive data")
            fields = OBJECT.validate_python(parse_json(text))
            _validator(schema).validate(fields)
            if receipt_fields is not None and passages is not None:
                fields.update(receipt_fields)
                if "assessment_sha256" in receipt_fields:
                    fields["adjustments"] = [
                        {"axis": axis, "basis": basis}
                        for axis, basis in OBJECT.validate_python(fields["adjustments"]).items()
                    ]
                objections = fields.get("disagreements")
                if isinstance(objections, list):
                    for item in objections:
                        if isinstance(item, dict) and isinstance(identity := item.get("evidence_id"), str):
                            item["quote"] = OBJECT.validate_python(passages[identity])["quote"]
            verdict = contract.model_validate_json(OBJECT.dump_json(fields))
        except (SchemaValidationError, ValueError, RecursionError):
            raise InferenceError("Strict jury response did not match its schema") from None
        return verdict


@dataclass(frozen=True, slots=True)
class StrictSolo:
    model: ModelConfig

    @property
    def binding(self) -> str:
        return fingerprint(["strict-chat-tools-v2", self.model.model_dump(mode="json")])

    def prepare(self, body: bytes, profile: CallBudget | None = None) -> SoloTurn:
        _ = _require_strict_http(self.model)
        try:
            request = _ActionRequest.model_validate_json(body)
            if request.model != self.model.model:
                raise InferenceError("Request model differs from configured alternate labeler")
            tools = {tool.function.name: tool.function for tool in request.tools}
            terminators = set(tools) & {"finalize", "finish_facts"}
            if profile is not None:
                terminators |= set(tools) & {COMMIT_TOOL, EXPLAIN_TOOL}
            editing = profile is not None and not terminators and "edit_claims" in tools
            if (len(tools) != len(request.tools) or (len(terminators) != 1 and not editing)
                or (isinstance(request.tool_choice, _Forced) and set(tools) != {request.tool_choice.function.name})):
                raise InferenceError("Invalid tool selection for alternate labeler")
            direct_finalization = profile == FINALIZE and "finalize" in tools
            prose_limits: dict[str, tuple[int, int]] = {}
            schemas = {
                name: (
                    finite_schema(
                        function.parameters, visible=profile.visible, tool_name=name,
                        expand_prose=profile == FINALIZE and name in {"finalize", EXPLAIN_TOOL},
                        prose_limits=prose_limits if name == EXPLAIN_TOOL or (direct_finalization and name == "finalize")
                        else None,
                    )
                    if profile is not None else strict_tool_parameters(name, function.parameters)
                )
                for name, function in tools.items()
            }
            outgoing = OBJECT.validate_python(parse_json(body.decode()))
            if prose_limits:
                messages = _OBJECTS.validate_python(outgoing["messages"])
                if direct_finalization:
                    guidance = _direct_prose_guidance(prose_limits)
                else:
                    limits = ", ".join(f"{field}: {russian}" for field, (_, russian) in sorted(prose_limits.items()))
                    guidance = (
                        f"Maximum characters per field with Russian text (pure ASCII permits up to twice these): {limits}. "
                        "Aim well below the limit by stating the decisive reason. Finish each sentence."
                    )
                messages.append({"role": "user", "content": guidance})
                outgoing["messages"] = list[JsonValue](messages)
            outgoing.pop("chat_template_kwargs", None)
            outgoing["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": function.description,
                        "strict": True,
                        "parameters": schemas[name] if profile is not None else provider_schema(schemas[name]),
                    },
                }
                for name, function in tools.items()
            ]
            outgoing["parallel_tool_calls"] = False
            if profile is not None:
                profile.configure(outgoing)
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
