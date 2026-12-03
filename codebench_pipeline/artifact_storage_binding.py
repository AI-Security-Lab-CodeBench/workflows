from pathlib import Path

from dagster import DagsterInstance, EventLogRecord, TextMetadataValue
from pydantic import ValidationError

from codebench_pipeline.artifact_currentness import (
    ArtifactCurrentness,
    MaterializationStorageEvidence,
    materialization_registration,
)
from codebench_pipeline.data_view_models import DatasetViewError
from codebench_pipeline.dataframe_io import AssetReference
from codebench_pipeline.dataset_identity import CODEBENCH_DATASET_ID
from codebench_pipeline.dataset_registry import DatasetRegistry
from codebench_pipeline.object_store import StorageConfig
from codebench_pipeline.storage import IntegrityError
from codebench_pipeline.train_assets import TRAIN_TABLE_IO


def text_metadata(record: EventLogRecord, key: str) -> str | None:
    materialization = record.asset_materialization
    value = materialization.metadata.get(key) if materialization is not None else None
    return value.text if isinstance(value, TextMetadataValue) else None


def record_binding(
    home: Path, instance: DagsterInstance, record: EventLogRecord, *, manager_key: str | None
) -> tuple[StorageConfig, AssetReference]:
    """Resolve immutable bytes using the registration or run that produced them."""
    try:
        reference = AssetReference.model_validate(
            {
                "format": text_metadata(record, "codebench/storage_format"),
                "digest": text_metadata(record, "codebench/content_digest"),
            }
        )
    except ValidationError as error:
        raise DatasetViewError(
            "not_materialized", "The materialization does not identify immutable bytes"
        ) from error
    try:
        materialization = record.asset_materialization
        if materialization is None:
            raise IntegrityError("Artifact output has no materialization")
        registry = DatasetRegistry(home)
        if manager_key == TRAIN_TABLE_IO:
            revision = materialization_registration(record)
            if revision is None:
                raise IntegrityError("Split output has no producing registration")
            storage = registry.storage(CODEBENCH_DATASET_ID, revision=revision)
        else:
            if materialization.partition is None:
                raise IntegrityError("Artifact output has no producing partition")
            run = instance.get_run_by_id(record.run_id)
            if run is None:
                raise IntegrityError("No persisted run identifies this artifact's storage")
            evidence = MaterializationStorageEvidence.model_validate(run.run_config)
            revision, inline = evidence.revision, evidence.storage
            if inline is None:
                revision = revision or ArtifactCurrentness(home, instance).revision(record)
                if revision is None:
                    raise IntegrityError("Missing storage binding")
                storage = registry.storage(registry.producing_dataset(materialization.partition), revision=revision)
            elif revision is None and {"backend", "prefix"} <= inline.model_fields_set:
                storage = inline
                if storage.backend == "local" and "local_root" not in inline.model_fields_set:
                    raise IntegrityError("Missing local root")
            else:
                raise IntegrityError("Missing or conflicting storage binding")
        if storage.backend == "local" and not Path(storage.local_root).is_absolute():
            raise IntegrityError("Relative local root has no recorded base")
    except (FileNotFoundError, IntegrityError, ValueError) as error:
        raise DatasetViewError(
            "not_materialized", "The materializing run has no usable storage binding"
        ) from error
    return storage, reference
