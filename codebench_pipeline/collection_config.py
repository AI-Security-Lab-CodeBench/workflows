from typing import Final, Literal, Self, assert_never

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ModelWrapValidatorHandler,
    PrivateAttr,
    TypeAdapter,
    field_serializer,
    model_validator,
)
from pydantic_core import PydanticCustomError

from codebench_pipeline.dataset_branches import Branch
from codebench_pipeline.dataset_identity import CODEBENCH_DATASET_ID
from codebench_pipeline.inference_capacity import ScopedCapacityConfig
from codebench_pipeline.keenable_policy import (
    CurrentKeenableDeclaration,
    Declaration,
    KeenableDeclaration,
    KeenableSnippetSettings,
    parse_declaration,
)
from codebench_pipeline.merge_config import CollectionMergeConfig as CollectionMergeConfig
from codebench_pipeline.merge_config import SourceWeight
from codebench_pipeline.models import Digest, Identifier
from codebench_pipeline.repository_branch_config import (
    HistoricalWeightedRepositoryBranch,
    RepositoryAcquisitionConfig,
    RepositoryBranchConfig,
    RepositoryBranchDeclaration,
    answer_dump,
)
from codebench_pipeline.repository_config import RepositoryBranch, RepositoryConfig
from codebench_pipeline.storage import IntegrityError, fingerprint
from codebench_pipeline.typed_config import ConfigArtifact, TypedConfig


class KeenableSnippetDeclaration(ConfigArtifact):
    schema_version: Literal["4"]
    dataset_id: Identifier
    search: KeenableSnippetSettings

    @property
    def dataset(self) -> str:
        return self.dataset_id


type KeenableCollectionDeclaration = Declaration | KeenableSnippetDeclaration


def parse_collection_keenable(raw: str | bytes) -> KeenableCollectionDeclaration:
    value = _JSON_OBJECT.validate_json(raw)
    if value.get("schema_version") == "4":
        return KeenableSnippetDeclaration.model_validate_json(raw)
    return parse_declaration(raw)


type DeclaredSource = (
    RepositoryBranchDeclaration
    | HistoricalWeightedRepositoryBranch
    | RepositoryBranchConfig
    | RepositoryConfig
    | KeenableCollectionDeclaration
)
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])


class SourceDeclaration(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    source_list: str | None = Field(default=None, exclude_if=lambda path: path is None)
    declaration: DeclaredSource
    digest: Digest
    _original_wire: bytes | None = PrivateAttr(default=None)

    @classmethod
    def from_declaration(cls, declaration: DeclaredSource) -> Self:
        return cls.model_construct(
            declaration=declaration,
            digest=fingerprint(declaration.model_dump(mode="json")),
        )

    @model_validator(mode="wrap")
    @classmethod
    def read_wire(
        cls, data: dict[str, JsonValue | DeclaredSource] | Self, handler: ModelWrapValidatorHandler[Self]
    ) -> Self:
        if not isinstance(data, dict):
            return handler(data)
        payload = data.get("declaration")
        if not isinstance(payload, dict):
            source = handler(data)
            if source.digest != fingerprint(source.declaration.model_dump(mode="json")):
                raise PydanticCustomError(
                    "source_digest", "Source declaration digest does not match its contents"
                )
            return source
        raw = _JSON_OBJECT.validate_python(payload, strict=True)
        if data.get("digest") != fingerprint(raw):
            raise PydanticCustomError(
                "source_digest", "Source declaration digest does not match its contents"
            )
        wire = _JSON_OBJECT.dump_json(raw)
        declaration: DeclaredSource
        if "origins" in raw:
            if "refresh_revision" in raw:
                origins = raw["origins"]
                if isinstance(origins, list) and any(
                    isinstance(origin, dict) and "trust_weight" in origin for origin in origins
                ):
                    declaration = HistoricalWeightedRepositoryBranch.model_validate_json(wire)
                else:
                    declaration = RepositoryBranchDeclaration.model_validate_json(wire)
            else:
                declaration = RepositoryBranchConfig.model_validate_json(wire)
        elif "dataset" in raw and "documentation" in raw:
            declaration = RepositoryConfig.model_validate_json(wire)
        else:
            declaration = parse_collection_keenable(wire)
        source = handler({**data, "declaration": declaration})
        if wire != declaration.model_dump_json().encode():
            source._original_wire = wire
        return source

    @field_serializer("declaration")
    def declaration_wire(self, declaration: DeclaredSource) -> dict[str, JsonValue]:
        if self._original_wire is not None:
            return _JSON_OBJECT.validate_json(self._original_wire)
        return declaration.model_dump(mode="json")

    def repository_config(self, branch: RepositoryBranch) -> RepositoryAcquisitionConfig:
        declaration = self.declaration
        match declaration:
            case (
                RepositoryBranchDeclaration()
                | HistoricalWeightedRepositoryBranch()
                | RepositoryBranchConfig()
            ):
                return declaration.runtime(branch)
            case RepositoryConfig():
                return declaration
            case CurrentKeenableDeclaration() | KeenableDeclaration() | KeenableSnippetDeclaration():
                raise IntegrityError("Keenable does not have repository acquisition configuration")
        assert_never(declaration)

    def keenable_config(self) -> KeenableCollectionDeclaration:
        declaration = self.declaration
        match declaration:
            case CurrentKeenableDeclaration() | KeenableDeclaration() | KeenableSnippetDeclaration():
                return declaration
            case (
                RepositoryBranchDeclaration()
                | HistoricalWeightedRepositoryBranch()
                | RepositoryBranchConfig()
                | RepositoryConfig()
            ):
                raise IntegrityError("Repository sources do not have Keenable acquisition configuration")
        assert_never(declaration)

    def keenable_search(self) -> KeenableSnippetSettings:
        declaration = self.keenable_config()
        if isinstance(declaration, KeenableSnippetDeclaration):
            return declaration.search
        raise IntegrityError("Keenable snippet acquisition requires an explicit snippet search declaration")

    def require_current(self, branch: Branch) -> None:
        if isinstance(self.declaration, HistoricalWeightedRepositoryBranch):
            raise IntegrityError(
                "Historical repository declaration contains source weights; re-register with merge ranking settings"
            )
        if self.source_list is not None or isinstance(self.declaration, RepositoryConfig):
            raise IntegrityError(
                "Historical declared collection contains source-list paths; re-register the path-free dataset configuration"
            )
        if branch == "keenable":
            self.keenable_config()
        else:
            self.repository_config(branch)


class DeclaredCollection(TypedConfig):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    existing_datasets: SourceDeclaration
    documentation_crawl: SourceDeclaration
    keenable_use_cases: SourceDeclaration
    merge_keenable_weight: SourceWeight | None = Field(default=None, exclude_if=lambda weight: weight is None)
    merge: CollectionMergeConfig | None = Field(default=None, exclude_if=lambda merge: merge is None)

    @property
    def merge_config(self) -> CollectionMergeConfig:
        if self.merge is not None:
            return self.merge
        overrides = {
            origin.origin_id: origin.trust_weight
            for source in (self.existing_datasets, self.documentation_crawl)
            if isinstance(source.declaration, HistoricalWeightedRepositoryBranch)
            for origin in source.declaration.origins
            if origin.trust_weight is not None
        }
        if self.merge_keenable_weight is None:
            return CollectionMergeConfig(repository_origin_weights=overrides)
        return CollectionMergeConfig(
            keenable_source_weight=self.merge_keenable_weight, repository_origin_weights=overrides
        )

    @model_validator(mode="after")
    def verify_collection(self) -> Self:
        self.keenable_use_cases.keenable_config()
        dataset = self.repository_config("dataset")
        docs = self.repository_config("documentation")
        dataset_origins = dataset.origins("dataset")
        docs_origins = docs.origins("documentation")
        origins = (*dataset_origins, *docs_origins)
        if len({origin.origin_id for origin in origins}) != len(origins):
            raise IntegrityError("Repository origin IDs must be unique across branches")
        if len({origin.repository.casefold() for origin in origins}) != len(origins):
            raise IntegrityError("Repository origins must be independent across branches")
        if self.merge is not None and self.merge_keenable_weight is not None:
            raise PydanticCustomError(
                "source_weights", "Collection declares both current and historical merge weights"
            )
        dataset_ids = {origin.origin_id for origin in dataset_origins}
        if dump := answer_dump(dataset):
            if any(origin.origin_id == dump.origin_id for origin in origins):
                raise IntegrityError("Stack Overflow origin conflicts with a declared repository")
            dataset_ids.add(dump.origin_id)
        self.merge_config.check_origins(
            dataset_ids,
            {origin.origin_id for origin in docs_origins},
        )
        return self

    def for_branch(self, branch: Branch) -> SourceDeclaration:
        source = {
            "dataset": self.existing_datasets,
            "documentation": self.documentation_crawl,
            "keenable": self.keenable_use_cases,
        }[branch]
        if source.source_list is None and isinstance(source.declaration, HistoricalWeightedRepositoryBranch):
            unweighted = source.declaration.model_dump_json(
                exclude={"origins": {"__all__": {"trust_weight"}}}
            )
            return SourceDeclaration.from_declaration(
                RepositoryBranchDeclaration.model_validate_json(unweighted)
            )
        return source

    def require_current_declarations(self) -> None:
        self.for_branch("dataset").require_current("dataset")
        self.for_branch("documentation").require_current("documentation")
        self.keenable_use_cases.require_current("keenable")

    def repository_config(self, branch: RepositoryBranch) -> RepositoryAcquisitionConfig:
        return self.for_branch(branch).repository_config(branch)

    @property
    def keenable_declaration(self) -> KeenableCollectionDeclaration:
        return self.keenable_use_cases.keenable_config()


class AdaptivePlannerConfig(TypedConfig):
    base_url: str
    model: str
    api_key_env: str | None
    capacity: ScopedCapacityConfig | None
    backend_revision: str
    max_output_tokens: int = Field(default=1024, gt=0)
    timeout_seconds: float = Field(default=30, gt=0, allow_inf_nan=False)


class DeclaredSourceStageConfig(TypedConfig, ConfigArtifact):
    branch: Branch
    source: SourceDeclaration
    planner: AdaptivePlannerConfig | None = None

    @model_validator(mode="after")
    def require_current_source(self) -> Self:
        self.source.require_current(self.branch)
        if self.branch == "keenable":
            declaration = self.source.keenable_config()
            adaptive = (
                not isinstance(declaration, KeenableSnippetDeclaration)
                and declaration.search_plan is not None
                and declaration.search_plan.mode == "adaptive"
            )
        else:
            adaptive = False
        if self.planner is not None and not adaptive:
            raise IntegrityError("Historical planner settings require an adaptive Keenable declaration")
        return self

    @property
    def repository_branch(self) -> RepositoryBranch:
        if self.branch == "keenable":
            raise IntegrityError("Keenable does not have repository acquisition configuration")
        return self.branch

    @property
    def repository_config(self) -> RepositoryAcquisitionConfig:
        return self.source.repository_config(self.repository_branch)

    @property
    def declaration_digest(self) -> str:
        if self.branch == "keenable":
            if self.planner is not None:
                return fingerprint([self.source.digest, self.planner.model_dump(mode="json")])
            return self.source.digest
        return self.repository_config.branch_digest(self.branch)


CAT3_DATASET_ID: Final = CODEBENCH_DATASET_ID
