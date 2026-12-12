from pydantic import BaseModel, Field

from codebench_pipeline.batch_labeling_config import (
    BackendRevision,
    BatchLabelingConfig,
    BatchPromptConfig,
    InferenceMode,
)
from codebench_pipeline.category_rules import CategoryRules
from codebench_pipeline.collection_config import (
    CollectionMergeConfig,
    DeclaredCollection,
    DeclaredSourceStageConfig,
)
from codebench_pipeline.collection_stage_settings import (
    COLLECTION_OPERATIONS,
    CollectionOperation,
    CollectionOperationSettings,
    KeenableCandidateSettings,
)
from codebench_pipeline.command_shortlist import DEFAULT_COMMAND_SELECTION, CommandSelectionSettings
from codebench_pipeline.config_directory import ConfigDirectorySnapshot
from codebench_pipeline.dataset_branches import COLLECTION_BRANCHES, Branch
from codebench_pipeline.dataset_config import (
    AnnotationConfig,
    AnnotationWorkers,
    DatasetBuildSpec,
    DeduplicationPolicy,
    FilteringConfig,
    PublicationConfig,
    RequestBytes,
    require_declared_annotation,
)
from codebench_pipeline.discovery_config import DiscoveryInference
from codebench_pipeline.grounding_tools import LiveGroundingConfig
from codebench_pipeline.inference_capacity import ScopedCapacityConfig
from codebench_pipeline.labeling_completion import labeling_role_binding
from codebench_pipeline.labeling_stage_settings import (
    LabelingRules,
    LabelingSources,
    ProposalRules,
    RiskRoute,
)
from codebench_pipeline.model_config import ModelConfig
from codebench_pipeline.models import Digest, Identifier
from codebench_pipeline.release_stage_settings import (
    CategoryEligibilityConfig,
    DatasetReleaseConfig,
    PublicationTaxonomy,
    ReleaseGroundingConfig,
    ReviewQueueConfig,
)
from codebench_pipeline.rules_registration_config import RegisteredRules
from codebench_pipeline.storage import IntegrityError, fingerprint
from codebench_pipeline.train_config import TrainConfig
from codebench_pipeline.typed_config import ConfigArtifact, TypedConfig


class CollectionSettings(ConfigArtifact):
    collection: DeclaredSourceStageConfig


class DeclaredMergeConfig(ConfigArtifact):
    merged_command_candidates: CollectionMergeConfig


class FilterSettings(ConfigArtifact):
    filtered_commands: FilteringConfig


class FilterConfig(FilterSettings):
    routes: tuple[RiskRoute, ...]

    @classmethod
    def project(cls, registered: "DeclaredGlobalConfig", rules: CategoryRules) -> "FilterConfig":
        return cls(
            filtered_commands=registered.scopes.filtered_commands.filtered_commands,
            routes=(
                tuple(RiskRoute.from_rule(risk) for risk in rules.risks)
                if registered.scopes.deduplicated_commands.labeling_prefilter is None else ()
            ),
        )


class DeduplicationConfig(ConfigArtifact):
    deduplication: DeduplicationPolicy


class ScopedBatchConfig(BatchPromptConfig, ConfigArtifact):
    backend_revision: BackendRevision
    inference_mode: InferenceMode = Field(default="guarded", exclude_if=lambda mode: mode == "guarded")
    grounding: LiveGroundingConfig
    capacity: ScopedCapacityConfig | None = Field(default=None, exclude_if=lambda capacity: capacity is None)

    @property
    def uses_guarded_transport(self) -> bool:
        return self.inference_mode == "guarded" and (
            self.labeler_model is None or self.labeler_model.provider != "native"
        )

    def bind_capacity(
        self, state_directory: str | None = None, expected_model_path: str | None = None
    ) -> BatchLabelingConfig:
        capacity = None
        if self.uses_guarded_transport:
            if self.capacity is None or state_directory is None or expected_model_path is None:
                raise IntegrityError("Guarded labeling requires scoped capacity settings and runtime paths")
            capacity = self.capacity.bind(state_directory, expected_model_path)
        return BatchLabelingConfig.model_validate(
            {**self.model_dump(exclude={"capacity"}), "capacity": capacity}
        )


class ScopedAnnotationConfig(ConfigArtifact):
    model: ModelConfig
    max_request_bytes: RequestBytes = 131072
    workers: AnnotationWorkers = 1
    batch: ScopedBatchConfig

    @property
    def expected_jury_binding(self) -> str | None:
        return labeling_role_binding(self.batch, self.model) if self.batch.jury is not None else None

    @property
    def require_independent_assessment(self) -> bool:
        return self.batch.jury is not None and self.batch.jury.decision_review == "independent"


def labeling_settings(config: AnnotationConfig) -> ScopedAnnotationConfig:
    batch = require_declared_annotation(config)
    if batch.single_agent:
        raise ValueError("The single labeling-agent workflow is only available in development evaluation")
    return ScopedAnnotationConfig(
        model=config.model,
        max_request_bytes=config.max_request_bytes,
        workers=config.workers,
        batch=ScopedBatchConfig(
            priority_screen=batch.priority_screen,
            instructions=batch.instructions,
            reasoning_effort=batch.reasoning_effort,
            row_concurrency=batch.row_concurrency,
            maximum_grounding_turns=batch.maximum_grounding_turns,
            labeler_model=batch.labeler_model,
            jury=batch.jury,
            backend_revision=batch.backend_revision,
            inference_mode=batch.inference_mode,
            grounding=batch.grounding,
            capacity=ScopedCapacityConfig.from_capacity(batch.require_capacity())
            if batch.uses_guarded_transport
            else None,
        ),
    )


class GuardedLabelingSettings(ConfigArtifact):
    labeling_attempts: ScopedAnnotationConfig
    collection: DeclaredCollection

    @classmethod
    def from_spec(cls, spec: DatasetBuildSpec) -> "GuardedLabelingSettings":
        collection = spec.declared_collection
        if collection is None:
            raise IntegrityError("Guarded labeling requires a declared collection")
        collection.require_current_declarations()
        return cls(labeling_attempts=labeling_settings(spec.annotation), collection=collection)


class GuardedLabelingConfig(ConfigArtifact):
    labeling_attempts: ScopedAnnotationConfig
    rules: LabelingRules

    @classmethod
    def project(cls, settings: ScopedAnnotationConfig, rules: CategoryRules) -> "GuardedLabelingConfig":
        return cls(
            rules=LabelingRules.from_rules(rules),
            labeling_attempts=settings,
        )

    @classmethod
    def from_spec(cls, spec: DatasetBuildSpec) -> "GuardedLabelingConfig":
        return cls.project(labeling_settings(spec.annotation), spec.rules)


class ReviewQueueSettings(ConfigArtifact):
    human_review_queue: PublicationConfig


class DeclaredScopes(ConfigArtifact):
    existing_datasets: CollectionSettings
    documentation_crawl: CollectionSettings
    keenable_use_cases: CollectionSettings
    discovery: DiscoveryInference | None = Field(default=None, exclude_if=lambda value: value is None)
    merged_command_candidates: DeclaredMergeConfig
    filtered_commands: FilterSettings
    deduplicated_commands: CommandSelectionSettings = Field(
        default=DEFAULT_COMMAND_SELECTION, exclude_if=lambda value: value == DEFAULT_COMMAND_SELECTION
    )
    labeling_attempts: GuardedLabelingSettings
    deduplicated_annotations: DeduplicationConfig = Field(
        default=DeduplicationConfig(deduplication=DeduplicationPolicy()),
        exclude_if=lambda value: value.deduplication == DeduplicationPolicy(),
    )
    human_review_queue: ReviewQueueSettings


class DeclaredGlobalConfig(ConfigArtifact):
    dataset_id: Identifier
    revision: str
    registration_digest: Digest
    config_directory: ConfigDirectorySnapshot | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    rules: CategoryRules
    scopes: DeclaredScopes
    rules_learning: RegisteredRules | None = Field(default=None, exclude_if=lambda value: value is None)
    train: TrainConfig | None = Field(default=None, exclude_if=lambda value: value is None)
    test: TrainConfig | None = Field(default=None, exclude_if=lambda value: value is None)

    def source_config(self, branch: Branch) -> DeclaredSourceStageConfig:
        return {
            "dataset": self.scopes.existing_datasets,
            "documentation": self.scopes.documentation_crawl,
            "keenable": self.scopes.keenable_use_cases,
        }[branch].collection

    def collection_operation_settings(self, operation: CollectionOperation) -> CollectionOperationSettings:
        if operation.branch != "keenable":
            return operation.project(self.source_config(operation.branch))
        return self.project_keenable_candidates(self.rules)

    def project_keenable_candidates(self, rules: CategoryRules) -> KeenableCandidateSettings:
        return KeenableCandidateSettings.project(self.source_config("keenable"), rules, self.scopes.discovery)

    def filter_config(self) -> FilterConfig:
        return FilterConfig.project(self, self.rules)

    def labeling_config(self) -> GuardedLabelingConfig:
        return GuardedLabelingConfig.project(self.scopes.labeling_attempts.labeling_attempts, self.rules)

    def proposal_config(self) -> ProposalRules:
        return self.project_proposal(self.rules)

    def project_proposal(self, rules: CategoryRules) -> ProposalRules:
        scoped = self.scopes.labeling_attempts.labeling_attempts
        return ProposalRules.from_rules(
            rules,
            expected_jury_binding=scoped.expected_jury_binding,
            require_independent_assessment=scoped.require_independent_assessment,
        )

    def eligibility_config(self) -> CategoryEligibilityConfig:
        return category_eligibility_settings(self.rules)

    def review_queue_config(self) -> ReviewQueueConfig:
        return self.project_review_queue(self.rules)

    def project_review_queue(self, rules: CategoryRules) -> ReviewQueueConfig:
        publication = self.scopes.human_review_queue.human_review_queue
        return ReviewQueueConfig.from_rules(
            rules, tuple(publication.review_columns), publication.limit_per_risk
        )

    def release_config(self) -> DatasetReleaseConfig:
        return dataset_release_settings(self, self.rules)

    @classmethod
    def from_spec(
        cls, spec: DatasetBuildSpec, *, directory: ConfigDirectorySnapshot | None = None,
        rules_learning: RegisteredRules | None = None,
    ) -> "DeclaredGlobalConfig":
        if spec.declared_collection is None:
            raise IntegrityError("Registered dataset has no collection declarations")
        labeling = GuardedLabelingSettings.from_spec(spec)
        return cls(
            dataset_id=spec.dataset_id,
            revision=spec.revision,
            registration_digest=fingerprint(spec.model_dump_json()),
            config_directory=spec.config_directory if directory is None else directory,
            rules=spec.rules,
            rules_learning=rules_learning,
            train=spec.train,
            test=spec.test,
            scopes=DeclaredScopes(
                existing_datasets=collection_asset_settings(spec, "dataset"),
                documentation_crawl=collection_asset_settings(spec, "documentation"),
                keenable_use_cases=collection_asset_settings(spec, "keenable"),
                discovery=spec.discovery.resolve_inference(labeling.labeling_attempts),
                merged_command_candidates=DeclaredMergeConfig(
                    merged_command_candidates=spec.declared_collection.merge_config
                ),
                filtered_commands=FilterSettings(filtered_commands=spec.filtering),
                deduplicated_commands=spec.command_similarity,
                labeling_attempts=labeling,
                deduplicated_annotations=DeduplicationConfig(deduplication=spec.deduplication),
                human_review_queue=ReviewQueueSettings(human_review_queue=spec.publication),
            ),
        )


def category_eligibility_settings(rules: CategoryRules) -> CategoryEligibilityConfig:
    return CategoryEligibilityConfig(category_id=rules.category_id)


def dataset_release_settings(registered: DeclaredGlobalConfig, rules: CategoryRules) -> DatasetReleaseConfig:
    labeling = registered.scopes.labeling_attempts
    return DatasetReleaseConfig(
        taxonomy=PublicationTaxonomy.from_rules(rules),
        limit_per_risk=registered.scopes.human_review_queue.human_review_queue.limit_per_risk,
        class_reservations=registered.scopes.human_review_queue.human_review_queue.class_reservations,
        collection=LabelingSources.from_collection(labeling.collection),
        grounding=ReleaseGroundingConfig.from_grounding(labeling.labeling_attempts.batch.grounding),
        expected_jury_binding=labeling.labeling_attempts.expected_jury_binding,
        require_independent_assessment=labeling.labeling_attempts.require_independent_assessment,
    )


def collection_stage_configs(
    registered: DeclaredGlobalConfig, branch: Branch
) -> dict[str, CollectionOperationSettings]:
    return {
        operation.name: registered.collection_operation_settings(operation)
        for operation in COLLECTION_OPERATIONS
        if operation.branch == branch
    }


def collection_asset_settings(spec: DatasetBuildSpec, branch: Branch) -> CollectionSettings:
    return CollectionSettings(collection=declared_source_config(spec, branch))


def stage_configs(settings: DatasetBuildSpec | DeclaredGlobalConfig) -> dict[str, BaseModel]:
    registered = (
        DeclaredGlobalConfig.from_spec(settings) if isinstance(settings, DatasetBuildSpec) else settings
    )
    scopes = registered.scopes
    return {
        **{
            stage: config
            for branch in COLLECTION_BRANCHES
            for stage, config in collection_stage_configs(registered, branch.namespace).items()
        },
        "merged_command_candidates": scopes.merged_command_candidates.merged_command_candidates,
        "filtered_commands": registered.filter_config(),
        "deduplicated_commands": scopes.deduplicated_commands,
        "reranked_commands": registered.labeling_config(),
        "labeling_attempts": registered.labeling_config(),
        "proposed_annotations": registered.proposal_config(),
        "labeling_failures": TypedConfig(),
        "uncertain_candidates": TypedConfig(),
        "deduplicated_annotations": scopes.deduplicated_annotations.deduplication,
        "category_eligible_annotations": registered.eligibility_config(),
        "human_review_queue": registered.review_queue_config(),
        "human_review_decisions": TypedConfig(),
        "dataset_release": registered.release_config(),
    }


def declared_source_config(spec: DatasetBuildSpec, branch: Branch) -> DeclaredSourceStageConfig:
    if spec.declared_collection is None:
        raise IntegrityError("Registered dataset has no collection declarations")
    return DeclaredSourceStageConfig(branch=branch, source=spec.declared_collection.for_branch(branch))
