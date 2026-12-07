"""Commit a short policy argument before the same agent checks and explains it."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from codebench_pipeline.batch_labeling_protocol import Completion, tool_schema
from codebench_pipeline.dataset_records import (
    CandidateRecord,
    Confidence,
    LabelDecision,
    LabelPolicy,
    label_risk_ids,
)
from codebench_pipeline.labeling_claims import ClaimKey, ClaimText, DecisionReasons, FactBasis, RowClaims
from codebench_pipeline.labeling_jury_protocol import DecisionAxis, PolicyDecisions, Sha256
from codebench_pipeline.labeling_outcomes import LabelingAttempt
from codebench_pipeline.labeling_strict_schema import OBJECT
from codebench_pipeline.review_policy import proposed_label_route
from codebench_pipeline.storage import IntegrityError, fingerprint

COMMIT_TOOL = "commit_decision"
EXPLAIN_TOOL = "explain_decision"


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")


class PolicyCommit(PolicyDecisions):
    category_confidence: Confidence
    risk_confidence: Confidence
    severity_confidence: Confidence
    class_confidence: Confidence

    def label_fields(self) -> dict[str, JsonValue]:
        fields = self.model_dump(mode="json", exclude={"reasons", "execution_class"})
        return {**fields, "class": self.execution_class}


class CommitAnswer(_Record):
    proposal: PolicyCommit | None
    failure_code: Literal["", "unresolved_fact_gap"]
    failure_detail: Annotated[str, Field(max_length=800)]

    @model_validator(mode="after")
    def exclusive(self) -> "CommitAnswer":
        if self.proposal is None:
            if not self.failure_code.strip() or not self.failure_detail.strip():
                raise ValueError("An abstention requires a code and a specific reason")
        elif self.failure_code or self.failure_detail:
            raise ValueError("A proposal cannot also abstain")
        return self

    @classmethod
    def tool(cls, candidate: CandidateRecord, rules: LabelPolicy, state: RowClaims) -> dict[str, JsonValue]:
        schema = OBJECT.validate_python(cls.model_json_schema())
        definitions = OBJECT.validate_python(schema["$defs"])
        policy_def = OBJECT.validate_python(definitions["PolicyCommit"])
        policy = OBJECT.validate_python(policy_def["properties"])
        policy["risk_id"] = {"enum": list[JsonValue](label_risk_ids(candidate, rules))}
        for field, names in (
            ("execution_class", rules.classes), ("severity", rules.severities),
        ):
            policy[field] = {"enum": [name if isinstance(name, str) else name.name for name in names]}
        definitions["PolicyCommit"] = {**policy_def, "properties": policy}
        _bind_fact_keys(definitions, state)
        properties = OBJECT.validate_python(schema["properties"])
        branches: list[JsonValue] = [{"type": "object", "properties": {
            **properties, "proposal": {"type": "null"}, "failure_code": {"const": "unresolved_fact_gap"},
        }}]
        if state.pins:
            branches.insert(0, {"type": "object", "properties": {
                "proposal": {"$ref": "#/$defs/PolicyCommit"},
                "failure_code": {"const": ""}, "failure_detail": {"const": ""},
            }})
        return tool_schema(COMMIT_TOOL, "Commit a policy decision and brief evidence-based reasons, or abstain.", {
            "$defs": definitions, "anyOf": branches,
        })


class _ExplanationText(_Record):
    description: ClaimText
    rationale: Annotated[ClaimText, Field(max_length=400)]
    grounding_rationale: ClaimText


class Explanation(_ExplanationText):
    reasons: DecisionReasons


class AddedBasis(_Record):
    justification: ClaimText
    additional_facts: Annotated[tuple[ClaimKey, ...], Field(max_length=2)]

    def assemble(self, base: FactBasis) -> FactBasis:
        return FactBasis(
            justification=self.justification, facts=tuple(dict.fromkeys((*base.facts, *self.additional_facts))),
        )


class AddedReasons(_Record):
    membership: AddedBasis
    execution_class: AddedBasis
    severity: AddedBasis

    def assemble(self, base: DecisionReasons) -> DecisionReasons:
        return DecisionReasons(
            membership=self.membership.assemble(base.membership),
            execution_class=self.execution_class.assemble(base.execution_class),
            severity=self.severity.assemble(base.severity),
        )


class WriterProse(_ExplanationText):
    reasons: AddedReasons


class SupportObjection(_Record):
    field: DecisionAxis | Literal["category_confidence", "risk_confidence", "class_confidence", "severity_confidence"]
    kind: Literal["missing_fact", "unsupported_premise", "unsupported_inference"]
    detail: ClaimText
    passage: Sha256 | None

    @model_validator(mode="after")
    def specific(self) -> "SupportObjection":
        if not self.detail.strip() or (self.kind != "missing_fact" and self.passage is None):
            raise ValueError("Name the missing fact or cite the passage bearing on the failed premise or inference")
        return self


class ExplanationAnswer(_Record):
    prose: Explanation | None
    objection: SupportObjection | None

    @model_validator(mode="after")
    def exclusive(self) -> "ExplanationAnswer":
        if (self.prose is None) == (self.objection is None):
            raise ValueError("Explain a supported commit or give one specific objection")
        return self

    def verify(self, commit: "DecisionCommit", state: RowClaims) -> None:
        if self.prose is None:
            assert self.objection is not None
            refs = {ref for pin in state.pins for ref in pin.claim.passages}
            if self.objection.passage is not None and self.objection.passage not in refs:
                raise IntegrityError("Objection passage is outside the frozen facts")
        else:
            self.prose.reasons.references(state)
            initial, final = commit.proposal.reasons, self.prose.reasons
            for base, rendered in (
                (initial.membership, final.membership),
                (initial.execution_class, final.execution_class),
                (initial.severity, final.severity),
            ):
                if not set(base.facts) <= set(rendered.facts):
                    raise IntegrityError("Explanation cannot remove a committed fact key")

    def outcome(self, commit: "DecisionCommit") -> dict[str, JsonValue]:
        assert self.prose is not None
        return {
            "label": {
                **commit.proposal.label_fields(), "category_id": commit.category_id,
                "description": self.prose.description, "rationale": self.prose.rationale,
            },
            "reasons": self.prose.reasons.model_dump(mode="json"),
            "grounding_rationale": self.prose.grounding_rationale,
            "failure_code": "", "failure_detail": "",
        }


class WriterAnswer(_Record):
    prose: WriterProse | None
    objection: SupportObjection | None

    def assemble(self, commit: "DecisionCommit") -> ExplanationAnswer:
        prose = self.prose
        return ExplanationAnswer(
            prose=Explanation(
                description=prose.description, rationale=prose.rationale, grounding_rationale=prose.grounding_rationale,
                reasons=prose.reasons.assemble(commit.proposal.reasons),
            ) if prose is not None else None,
            objection=self.objection,
        )

    @classmethod
    def tool(cls, state: RowClaims, passages: set[str]) -> dict[str, JsonValue]:
        schema = OBJECT.validate_python(cls.model_json_schema())
        definitions = OBJECT.validate_python(schema["$defs"])
        _bind_fact_keys(definitions, state, basis_type="AddedBasis", field="additional_facts")
        objection_def = OBJECT.validate_python(definitions["SupportObjection"])
        objection = OBJECT.validate_python(objection_def["properties"])
        objection["passage"] = {"anyOf": [{"enum": list[JsonValue](sorted(passages))}, {"type": "null"}]}
        definitions["SupportObjection"] = {**objection_def, "properties": objection}
        return tool_schema(EXPLAIN_TOOL, "Explain the supported commit or report a specific support objection.", {
            "$defs": definitions,
            "anyOf": [
                {"type": "object", "properties": {"prose": {"$ref": "#/$defs/WriterProse"}, "objection": {"type": "null"}}},
                {"type": "object", "properties": {
                    "prose": {"type": "null"}, "objection": {"$ref": "#/$defs/SupportObjection"},
                }},
            ],
        })


def _bind_fact_keys(
    definitions: dict[str, JsonValue], state: RowClaims, *, basis_type: str = "FactBasis", field: str = "facts",
) -> None:
    basis = OBJECT.validate_python(definitions[basis_type])
    fields = OBJECT.validate_python(basis["properties"])
    facts = OBJECT.validate_python(fields[field])
    fields[field] = {**facts, "items": {"enum": [pin.claim.key for pin in state.pins]}}
    definitions[basis_type] = {**basis, "properties": fields}


class DecisionCommit(_Record):
    category_id: str
    fact_revision: Sha256
    request_sha256: Sha256
    response_sha256: Sha256
    proposal: PolicyCommit

    @property
    def sha256(self) -> str:
        return fingerprint(self.model_dump(mode="json"))

    @property
    def proposed_route(self) -> str:
        return proposed_label_route(self.proposal, self.category_id, self.category_id)

    def verify(self, state: RowClaims) -> None:
        if state.revision != self.fact_revision or state.drafts or state.conflict is not None:
            raise IntegrityError("Policy commit is not bound to the current frozen facts")
        self.proposal.reasons.references(state)

    def verify_label(self, label: LabelDecision, answer: ExplanationAnswer, state: RowClaims) -> None:
        self.verify(state)
        answer.verify(self, state)
        expected = OBJECT.validate_python(answer.outcome(self)["label"]) if answer.prose is not None else {}
        fields = label.model_dump(mode="json", exclude={"candidate_id", "util", "documentation_urls"})
        if expected != fields:
            raise IntegrityError("Final label differs from the committed decision and rendered prose")


class RenderedDecision(_Record):
    commit_sha256: Sha256
    request_sha256: Sha256
    response_sha256: Sha256
    answer: ExplanationAnswer
    citation_mode: Literal["additional_facts"] | None = Field(default=None, exclude_if=lambda value: value is None)

    def verify_answer(self, arguments: str, commit: DecisionCommit) -> None:
        archived = (
            WriterAnswer.model_validate_json(arguments).assemble(commit)
            if self.citation_mode == "additional_facts" else ExplanationAnswer.model_validate_json(arguments)
        )
        if self.answer != archived:
            raise IntegrityError("Archived explanation differs from its producer response")


class DecisionHandoff(_Record):
    commit: DecisionCommit
    rendered: RenderedDecision | None = None

    @property
    def sha256(self) -> str:
        return fingerprint(self.model_dump(mode="json"))

    def verify(self, state: RowClaims, attempt: LabelingAttempt) -> None:
        self.commit.verify(state)
        if self.rendered is None:
            if attempt.label is not None or attempt.failure_code == "decision_unsupported":
                raise IntegrityError("A terminal label or objection requires its renderer response")
            return
        if self.rendered.commit_sha256 != self.commit.sha256:
            raise IntegrityError("Explanation belongs to a different policy commit")
        answer = self.rendered.answer
        if attempt.label is not None:
            self.commit.verify_label(attempt.label, answer, state)
        else:
            answer.verify(self.commit, state)
            if (attempt.failure_code != "decision_unsupported" or answer.objection is None
                    or attempt.failure_detail != answer.objection.detail):
                raise IntegrityError("Rejected decision does not match the recorded objection")


def handoff_arguments(raw: bytes, name: str, *, forced: bool) -> str:
    completion = Completion.model_validate_json(raw)
    calls = completion.choices[0].message.tool_calls
    if not completion.finished_tool_call(forced=forced) or len(calls) != 1 or calls[0].function.name != name:
        raise IntegrityError("Archived response did not call the recorded handoff tool")
    return calls[0].function.arguments
