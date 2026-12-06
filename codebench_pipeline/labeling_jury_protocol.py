from typing import Annotated, Final, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from codebench_pipeline.batch_labeling_protocol import OfferedPassages
from codebench_pipeline.dataset_records import ClassName, LabelDecision, SeverityName
from codebench_pipeline.labeling_claims import (
    ClaimHistory,
    ClaimReview,
    DecisionReasons,
    FactBasis,
    FactQuestion,
    RowClaims,
)
from codebench_pipeline.labeling_evidence_transcript import ProducerEvidence
from codebench_pipeline.storage import IntegrityError, fingerprint

JURY_CONTRACT: Final = "grounded-label-jury-v2"
Sha256 = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
type JuryDisposition = Literal[
    "consensus", "unresolved", "judge_failed", "invalid_verdict", "revision_failed", "invalid_revision"
]
type ProposalField = Literal[
    "decision",
    "category_id",
    "risk_id",
    "severity",
    "class",
    "description",
    "category_confidence",
    "risk_confidence",
    "severity_confidence",
    "class_confidence",
    "rationale",
    "documentation_urls",
    "grounding_quotes",
    "grounding_rationale",
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class GroundedProposal(_Strict):
    label: LabelDecision
    grounding_quotes: dict[str, str]
    grounding_rationale: str
    claim_revision: Sha256 | None = Field(default=None, exclude_if=lambda v: v is None)
    reasons: DecisionReasons | None = Field(default=None, exclude_if=lambda v: v is None)

    @property
    def sha256(self) -> str:
        return fingerprint(self.model_dump(mode="json"))


class GroundedDisagreement(_Strict):
    field: ProposalField
    detail: Annotated[str, Field(min_length=1, max_length=800)]
    evidence_id: Sha256
    quote: Annotated[str, Field(min_length=1, max_length=1200)]


type DecisionAxis = Literal["membership", "execution_class", "severity"]


class PolicyDecisions(_Strict):
    decision: Literal["accept", "needs_review", "reject"]
    risk_id: str
    execution_class: ClassName
    severity: SeverityName
    reasons: DecisionReasons

    def differences(self, label: LabelDecision) -> set[DecisionAxis]:
        fields: set[DecisionAxis] = set()
        if (self.decision, self.risk_id) != (label.decision, label.risk_id):
            fields.add("membership")
        if self.execution_class != label.class_:
            fields.add("execution_class")
        if self.severity != label.severity:
            fields.add("severity")
        return fields


class AssessmentAnswer(_Strict):
    decisions: PolicyDecisions | None
    missing: FactQuestion | None

    @model_validator(mode="after")
    def exclusive(self) -> "AssessmentAnswer":
        if (self.decisions is None) == (self.missing is None):
            raise ValueError("Return decisions or a material factual question")
        return self


class IndependentAssessment(_Strict):
    row_input_fingerprint: Sha256
    fact_revision: Sha256
    policy_sha256: Sha256
    decisions: PolicyDecisions

    @property
    def sha256(self) -> str:
        return fingerprint(self.model_dump(mode="json"))

    def verify(self, state: RowClaims) -> None:
        if (
            self.row_input_fingerprint != state.row_input_fingerprint
            or self.fact_revision != state.revision or state.drafts or state.conflict is not None
        ):
            raise IntegrityError("Independent assessment does not bind to the frozen facts")
        self.decisions.reasons.references(state)


class AssessmentAdjustment(_Strict):
    axis: DecisionAxis
    basis: FactBasis


class JuryVerdict(_Strict):
    draft_sha256: Sha256
    verdict: Literal["agree", "disagree"]
    disagreements: Annotated[tuple[GroundedDisagreement, ...], Field(max_length=14)]
    adjustments: Annotated[tuple[AssessmentAdjustment, ...], Field(max_length=3)] = Field(
        default=(), exclude_if=lambda values: not values,
    )
    assessment_sha256: Sha256 | None = Field(default=None, exclude_if=lambda value: value is None)

    def binds(self, proposal: GroundedProposal, evidence: dict[str, OfferedPassages]) -> bool:
        if self.draft_sha256 != proposal.sha256:
            return False
        if self.verdict == "agree":
            return not self.disagreements
        return bool(self.disagreements) and all(
            item.detail.strip()
            and (offered := evidence.get(item.evidence_id)) is not None
            and item.quote in offered.quotes
            for item in self.disagreements
        )

    def verify_assessment(
        self, assessment: IndependentAssessment, proposal: GroundedProposal, state: RowClaims,
    ) -> None:
        axes = {item.axis for item in self.adjustments}
        expected: set[DecisionAxis] = assessment.decisions.differences(proposal.label) if self.verdict == "agree" else set()
        if self.assessment_sha256 != assessment.sha256 or axes != expected or len(axes) != len(self.adjustments):
            raise IntegrityError("Endorsement does not explain each departure from the independent assessment")
        keys = {pin.claim.key for pin in state.pins}
        if any(not set(item.basis.facts) <= keys for item in self.adjustments):
            raise IntegrityError("Assessment adjustment lacks an immutable factual basis")


class JuryRound(_Strict):
    proposal: GroundedProposal
    verdict: JuryVerdict | None


class JuryModelIdentity(_Strict):
    provider: Literal["native", "openai_compatible"]
    model: str


class JuryReceipt(_Strict):
    contract: Literal["grounded-label-jury-v2", "incremental-claims-v1", "incremental-facts-v2"] = JURY_CONTRACT
    candidate_id: str
    row_input_fingerprint: Sha256
    binding: Sha256
    producer: JuryModelIdentity
    judge: JuryModelIdentity
    max_reconciliation_rounds: Annotated[int, Field(ge=0)]
    original_evidence: ProducerEvidence
    producer_evidence_sha256: Sha256
    rounds: Annotated[tuple[JuryRound, ...], Field(min_length=1)]
    revision_requests: Annotated[int, Field(ge=0)]
    disposition: JuryDisposition
    claims: ClaimHistory | None = Field(default=None, exclude_if=lambda v: v is None)
    review_mode: Literal["proposal_only", "independent"] = Field(
        default="proposal_only", exclude_if=lambda value: value == "proposal_only",
    )
    assessment: IndependentAssessment | None = Field(default=None, exclude_if=lambda v: v is None)


class JuryProvider(Protocol):
    @property
    def binding(self) -> str: ...

    def judge(self, system: str, prompt: str) -> bytes:
        """Return one strict JuryVerdict JSON value; transport failures raise InferenceError."""
        ...


@runtime_checkable
class ClaimReviewer(Protocol):
    def review_claims(self, system: str, prompt: str, state: RowClaims) -> ClaimReview: ...


@runtime_checkable
class PolicyReviewer(Protocol):
    def assess(self, system: str, prompt: str) -> AssessmentAnswer: ...

    def compare(self, system: str, prompt: str) -> bytes: ...
