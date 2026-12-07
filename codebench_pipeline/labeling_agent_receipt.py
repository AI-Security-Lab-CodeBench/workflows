"""Receipt for a grounded producer decision without policy review."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from codebench_pipeline.batch_labeling_protocol import LiveSupport
from codebench_pipeline.labeling_claims import FACT_CONTRACT, ClaimHistory
from codebench_pipeline.labeling_decision_handoff import DecisionHandoff
from codebench_pipeline.labeling_evidence_transcript import EvidenceDigest, ProducerEvidence
from codebench_pipeline.labeling_jury_protocol import GroundedProposal
from codebench_pipeline.labeling_outcomes import LabelingAttempt
from codebench_pipeline.storage import IntegrityError


class AgentDecisionReceipt(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    contract: Literal["grounded-label-agent-v1"] = "grounded-label-agent-v1"
    binding: EvidenceDigest
    proposal: GroundedProposal
    evidence: ProducerEvidence
    handoff_sha256: EvidenceDigest | None = Field(default=None, exclude_if=lambda value: value is None)

    def verify(
        self, attempt: LabelingAttempt, support: LiveSupport, history: ClaimHistory, *, maximum_waves: int,
        handoff: DecisionHandoff | None = None,
    ) -> None:
        self.evidence.verify(attempt.candidate_id, attempt.row_input_fingerprint, support.producer_evidence_sha256)
        state = history.replay()
        passages = self.evidence.citable_passages()
        proposal = self.proposal
        if (
            history.contract != FACT_CONTRACT or len(history.waves) > maximum_waves
            or state.candidate_id != attempt.candidate_id or state.row_input_fingerprint != attempt.row_input_fingerprint
            or set(state.offered) != passages.keys() or state.conflict is not None or state.drafts
            or attempt.status != "success" or proposal.label != attempt.label
            or proposal.claim_revision != state.revision or proposal.reasons is None
            or proposal.grounding_quotes != support.quotes or proposal.grounding_rationale != support.rationale
            or support.row_input_fingerprint != attempt.row_input_fingerprint
            or any(
                (passage := passages.get(ref)) is None or passage.url != page.url or support.quotes.get(ref) not in passage.quotes
                for ref, page in support.pages.items()
            )
        ):
            raise IntegrityError("Final labeling-agent decision differs from its verified row evidence")
        state.require_fact_basis(proposal.reasons, set(proposal.grounding_quotes))
        if self.handoff_sha256 != (handoff.sha256 if handoff is not None else None):
            raise IntegrityError("Final labeling-agent decision lacks its bound handoff receipt")
        if handoff is not None:
            handoff.verify(state, attempt)
            prose = handoff.rendered.answer.prose if handoff.rendered is not None else None
            if prose is None or prose.reasons != proposal.reasons or prose.grounding_rationale != proposal.grounding_rationale:
                raise IntegrityError("Published support differs from the verified handoff")
