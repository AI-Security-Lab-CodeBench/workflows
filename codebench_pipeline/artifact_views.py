from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Protocol, assert_never

import pandera.pandas as pa
from dagster import Definitions
from pydantic import BaseModel, Field, JsonValue, TypeAdapter

from codebench_pipeline.artifact_schemas import (
    ArtifactSchema,
    artifact_outputs,
    declared_artifact_schema,
    json_artifact_schema,
    table_artifact_schema,
)
from codebench_pipeline.config_artifact_preview import read_config_preview
from codebench_pipeline.data_view_models import DatasetViewError
from codebench_pipeline.dataframe_io import AssetReference, read_frame
from codebench_pipeline.human_review import HumanReviewError
from codebench_pipeline.models import Digest
from codebench_pipeline.object_store import ObjectStore, StorageConfig, sha256
from codebench_pipeline.storage import IntegrityError
from codebench_pipeline.table_query import QueryModel, TablePage, TableQuery, TableQueryError, query_table

AssetComponent = Annotated[str, Field(min_length=1, max_length=512)]
PublicationState = Literal["published", "legacy_unreviewed", "stale"]


class ArtifactKey(QueryModel):
    asset_key: tuple[AssetComponent, ...] = Field(min_length=1, max_length=32)


class ArtifactTarget(ArtifactKey):
    partition_key: str | None = Field(default=None, max_length=1024)


class ArtifactQuery(ArtifactTarget):
    snapshot_id: Digest | None = None
    query: TableQuery = Field(default_factory=TableQuery)


class ArtifactPartitions(ArtifactKey):
    partitions: tuple[str | None, ...]


class ArtifactTable(ArtifactTarget):
    kind: Literal["table"] = "table"
    snapshot_id: Digest
    page: TablePage
    data_schema: ArtifactSchema
    publication_state: PublicationState | None = None


class ArtifactJSON(ArtifactTarget):
    kind: Literal["json"] = "json"
    snapshot_id: Digest
    value: JsonValue
    data_schema: ArtifactSchema
    publication_state: PublicationState | None = None


@dataclass(frozen=True, slots=True)
class ArtifactBinding:
    storage: StorageConfig
    reference: AssetReference
    publication_state: PublicationState | None = None
    model: type[BaseModel] | type[pa.DataFrameModel] | None = None


@dataclass(frozen=True, slots=True)
class RunConfigBinding:
    path: Path
    publication_state: PublicationState | None = None
    use_declared_schema: bool = False
    digest: Digest | None = None
    private: bool = False
    contracts: tuple[type[BaseModel], ...] = ()


class ArtifactCatalog(Protocol):
    def partitions(self, key: ArtifactKey) -> ArtifactPartitions: ...

    def resolve(self, target: ArtifactTarget) -> ArtifactBinding | RunConfigBinding: ...


def _validate_json_query(query: TableQuery) -> None:
    if query.search or query.filters or query.sort or query.offset:
        raise TableQueryError("query", "JSON artifacts are not queryable tables")


class ArtifactDataService:
    """Browse persisted artifact bindings without evaluating pipeline business rules."""

    def __init__(self, catalog: ArtifactCatalog, definitions: Definitions | None = None) -> None:
        self.catalog = catalog
        self.outputs = artifact_outputs(definitions) if definitions is not None else {}

    def partitions(self, key: ArtifactKey) -> ArtifactPartitions:
        return self.catalog.partitions(key)

    def query(self, request: ArtifactQuery) -> ArtifactTable | ArtifactJSON:
        binding = self.catalog.resolve(request)
        output = self.outputs.get(request.asset_key)
        model = output.model if output is not None else None
        if isinstance(binding, RunConfigBinding):
            _validate_json_query(request.query)
            contracts = binding.contracts
            if binding.use_declared_schema and not binding.private and model is not None and issubclass(model, BaseModel):
                contracts = (model,)
            preview = read_config_preview(
                binding.path,
                request.snapshot_id,
                contracts=contracts,
                digest=binding.digest,
                private=binding.private,
            )
            return ArtifactJSON(
                asset_key=request.asset_key,
                partition_key=request.partition_key,
                snapshot_id=preview.digest,
                value=preview.value,
                data_schema=preview.schema,
                publication_state=binding.publication_state,
            )
        if request.snapshot_id is not None and request.snapshot_id != binding.reference.digest:
            raise HumanReviewError("stale", "The artifact changed; refresh before continuing")
        suffix = "parquet" if binding.reference.format == "parquet" else "json"
        try:
            payload = ObjectStore.from_environment(binding.storage).read(
                f"objects/{binding.reference.digest}.{suffix}"
            )
        except FileNotFoundError as error:
            raise DatasetViewError("not_materialized", "The bound artifact bytes are missing") from error
        if sha256(payload) != binding.reference.digest:
            raise IntegrityError("Artifact reference content mismatch")
        model = model or binding.model
        schema = declared_artifact_schema(model) if model is not None else None
        match binding.reference.format:
            case "parquet":
                value = read_frame(payload)
                return ArtifactTable(
                    asset_key=request.asset_key,
                    partition_key=request.partition_key,
                    snapshot_id=binding.reference.digest,
                    page=query_table(value, request.query),
                    data_schema=table_artifact_schema(payload, tuple(value.columns), schema),
                    publication_state=binding.publication_state,
                )
            case "rules":
                _validate_json_query(request.query)
                value = TypeAdapter(JsonValue).validate_json(payload)
                return ArtifactJSON(
                    asset_key=request.asset_key,
                    partition_key=request.partition_key,
                    snapshot_id=binding.reference.digest,
                    value=value,
                    data_schema=json_artifact_schema(value, schema),
                    publication_state=binding.publication_state,
                )
            case _:
                assert_never(binding.reference.format)
