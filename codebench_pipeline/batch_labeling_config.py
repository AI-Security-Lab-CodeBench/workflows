from typing import Annotated, Literal

from pydantic import Field, model_validator
from pydantic_core import PydanticCustomError

from codebench_pipeline.command_shortlist import OperationRanking
from codebench_pipeline.grounding_tools import LiveGroundingConfig
from codebench_pipeline.inference_capacity import CapacityConfig
from codebench_pipeline.model_config import ModelConfig
from codebench_pipeline.storage import IntegrityError
from codebench_pipeline.typed_config import ConfigArtifact, TypedConfig

BackendRevision = Annotated[str, Field(min_length=1)]
InferenceMode = Literal["guarded", "plain"]
RowConcurrency = Annotated[int, Field(ge=1, le=64)]
MaximumGroundingTurns = Annotated[int, Field(ge=0)]
ReasoningEffort = Annotated[str, Field(pattern=r"^(none|low|high|max)$")]
ReconciliationRounds = Annotated[int, Field(ge=0)]
SingleAgentFinalization = Literal["direct", "staged", "committed"]  # staged remains readable in archived settings


class JuryConfig(TypedConfig):
    model: ModelConfig
    max_reconciliation_rounds: ReconciliationRounds = 2
    evidence_mode: Literal["fixed", "incremental"] = Field(
        default="fixed", exclude_if=lambda value: value == "fixed"
    )
    decision_review: Literal["proposal_only", "independent"] = Field(
        default="proposal_only", exclude_if=lambda value: value == "proposal_only"
    )
    bounded_inference: bool = Field(default=False, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def incremental_options(self) -> "JuryConfig":
        if self.evidence_mode != "incremental" and (self.bounded_inference or self.decision_review == "independent"):
            raise ValueError("Bounded inference and independent policy review require incremental facts")
        if self.decision_review == "independent" and not self.bounded_inference:
            raise ValueError("Independent policy review requires bounded inference")
        return self


class ClusterSample(ConfigArtifact):
    limit: int = Field(ge=1)
    per_cluster: int | None = Field(default=None, ge=1)
    seed: int = 0


class SubcommandShortlist(ConfigArtifact):
    limit: int = Field(default=4000, ge=1, le=5000)
    per_subcommand: int = Field(default=20, ge=1)
    unresolved_limit: int = Field(default=20, ge=0)


class PriorityScreen(OperationRanking):
    cluster_sample: ClusterSample | None = Field(default=None, exclude_if=lambda value: value is None)
    subcommand_shortlist: SubcommandShortlist | None = Field(default=None, exclude_if=lambda value: value is None)
    screening_enabled: bool = Field(default=True, exclude_if=lambda enabled: enabled)
    target_per_subrisk: int = Field(default=250, ge=1)
    maximum_rows: int = Field(default=128, ge=1)
    # Accept legacy gate registrations; the labeling runner always revisits low-priority rows.
    mode: Literal["prioritize", "gate"] = "prioritize"

    @model_validator(mode="after")
    def one_cohort(self) -> "PriorityScreen":
        if self.cluster_sample is not None and self.subcommand_shortlist is not None:
            raise ValueError("Choose either a cluster sample or a subcommand shortlist")
        return self


class BatchPromptConfig(TypedConfig):
    priority_screen: PriorityScreen | None = Field(default=None, exclude_if=lambda value: value is None)
    instructions: str = Field(default="", max_length=16000)
    reasoning_effort: ReasoningEffort | None = None
    row_concurrency: RowConcurrency = 8
    maximum_grounding_turns: MaximumGroundingTurns = 5
    labeler_model: ModelConfig | None = Field(default=None, exclude_if=lambda model: model is None)
    jury: JuryConfig | None = Field(default=None, exclude_if=lambda jury: jury is None)

    def producer(self, registered_model: ModelConfig) -> ModelConfig:
        return self.labeler_model or registered_model


class BatchLabelingConfig(BatchPromptConfig):
    retry_revision: str = Field(default="1", min_length=1)
    backend_revision: BackendRevision
    inference_mode: InferenceMode = Field(default="guarded", exclude_if=lambda mode: mode == "guarded")
    grounding: LiveGroundingConfig
    capacity: CapacityConfig | None = Field(default=None, exclude_if=lambda capacity: capacity is None)
    single_agent: bool = Field(default=False, exclude_if=lambda enabled: not enabled)
    single_agent_finalization: SingleAgentFinalization | None = Field(
        default=None, exclude_if=lambda mode: mode is None,
    )
    saved_doc_recovery: bool = Field(default=False, exclude_if=lambda enabled: not enabled)

    @model_validator(mode="after")
    def guarded_requires_capacity(self) -> "BatchLabelingConfig":
        if self.single_agent and (self.jury is None or not self.jury.bounded_inference):
            raise ValueError("The single labeling agent requires bounded incremental fact verification")
        if self.single_agent_finalization is not None and not self.single_agent:
            raise ValueError("The finalization experiment requires the single labeling agent")
        if self.saved_doc_recovery and self.single_agent_finalization != "direct":
            raise ValueError("Saved-document recovery requires direct single-agent finalization")
        if self.jury is not None and self.jury.bounded_inference and self.labeler_model is None:
            raise ValueError("Bounded inference requires a strict alternate labeler")
        if self.labeler_model is not None and self.inference_mode != "plain":
            raise PydanticCustomError("strict_producer_transport", "An alternate labeler requires plain inference")
        if self.uses_guarded_transport and self.capacity is None:
            raise PydanticCustomError("guarded_capacity", "Guarded labeling requires capacity settings")
        return self

    @property
    def uses_guarded_transport(self) -> bool:
        return self.inference_mode == "guarded"

    def require_capacity(self) -> CapacityConfig:
        if self.capacity is None:
            raise IntegrityError("Guarded labeling requires capacity settings")
        return self.capacity


class DeclaredBatchLabelingConfig(BatchPromptConfig):
    backend_revision: BackendRevision
    inference_mode: InferenceMode = "guarded"
    grounding: LiveGroundingConfig
    capacity: CapacityConfig | None = None

    def registered(self) -> BatchLabelingConfig:
        return BatchLabelingConfig(
            priority_screen=self.priority_screen,
            instructions=self.instructions,
            reasoning_effort=self.reasoning_effort,
            row_concurrency=self.row_concurrency,
            maximum_grounding_turns=self.maximum_grounding_turns,
            labeler_model=self.labeler_model,
            jury=self.jury,
            backend_revision=self.backend_revision,
            inference_mode=self.inference_mode,
            grounding=self.grounding,
            capacity=self.capacity,
        )
