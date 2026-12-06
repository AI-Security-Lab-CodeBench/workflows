from typing import Annotated, Final, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from codebench_pipeline.batch_labeling_protocol import OfferedPassages
from codebench_pipeline.dataset_records import LabelDecision
from codebench_pipeline.labeling_claims import ClaimHistory, ClaimReview, DecisionReasons, RowClaims
from codebench_pipeline.labeling_evidence_transcript import ProducerEvidence
from codebench_pipeline.storage import fingerprint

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


class JuryVerdict(_Strict):
    draft_sha256: Sha256
    verdict: Literal["agree", "disagree"]
    disagreements: Annotated[tuple[GroundedDisagreement, ...], Field(max_length=14)]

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


class JuryProvider(Protocol):
    @property
    def binding(self) -> str: ...

    def judge(self, system: str, prompt: str) -> bytes:
        """Return one strict JuryVerdict JSON value; transport failures raise InferenceError."""
        ...


@runtime_checkable
class ClaimReviewer(Protocol):
    def review_claims(self, system: str, prompt: str, state: RowClaims) -> ClaimReview: ...
