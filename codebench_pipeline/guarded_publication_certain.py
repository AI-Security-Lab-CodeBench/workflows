"""Publish the certain machine labels without creating a human review batch."""

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from dagster import (
    AssetIn,
    AssetKey,
    DataVersion,
    EventLogRecord,
    InitResourceContext,
    InputContext,
    IOManager,
    Output,
    OutputContext,
    PythonObjectDagsterType,
    asset,
    io_manager,
)
from pandera.typing import DataFrame

from codebench_pipeline.config_assets import mapped_input
from codebench_pipeline.dagster_table_metadata import MetadataSink
from codebench_pipeline.data_views import DatasetDataService
from codebench_pipeline.dataframe_io import AssetReference, AssetSnapshot, DataFrameIOManager
from codebench_pipeline.dataframe_schemas import CommandsTable
from codebench_pipeline.dataset_asset_types import DATASET_PARTITIONS, TABLE_TYPES
from codebench_pipeline.dataset_dependencies import review_evidence_stages
from codebench_pipeline.finalization_publication import TABLE_REGISTRATION_METADATA
from codebench_pipeline.guarded_publication import ReleaseProposal, prepare_guarded_release
from codebench_pipeline.guarded_publication_evidence import ReleaseInputs
from codebench_pipeline.human_review import HumanReviewError
from codebench_pipeline.human_review_store import HumanReviewStore
from codebench_pipeline.human_review_transactions import HumanReviewTransaction
from codebench_pipeline.input_provenance import input_materialization
from codebench_pipeline.object_store import sha256
from codebench_pipeline.release_stage_settings import DatasetReleaseConfig
from codebench_pipeline.review_snapshots import (
    ResolvedReview,
    ReviewManifest,
    ReviewSnapshots,
    release_configuration_digest,
)
from codebench_pipeline.storage import IntegrityError

CERTAIN_RELEASE_IO = "certain_release_io"
RECEIPT = "codebench/certain_release_receipt"
_PROPOSAL = PythonObjectDagsterType(ReleaseProposal, name="CertainReleaseProposal")


def record_receipt(context: MetadataSink, proposal_digest: str, revision: str, run_id: str) -> None:
    context.add_output_metadata(
        {
            RECEIPT: proposal_digest,
            TABLE_REGISTRATION_METADATA: revision,
            "publication_id": f"certain-{run_id}",
        }
    )


def inspect_certain_release(
    manager: DataFrameIOManager,
    registered_revision: str,
    review_store: HumanReviewStore,
    dataset_id: str,
    event: EventLogRecord,
    reference: AssetReference,
    digest: str,
) -> AssetSnapshot:
    from pydantic import JsonValue, TypeAdapter

    from codebench_pipeline.artifact_storage_binding import text_metadata

    partition = event.partition_key
    if partition is None:
        raise IntegrityError("Release requires a category partition")
    store = manager.object_store()
    prefix = f"releases/{dataset_id}/dataset/{event.run_id}"
    body = store.read(f"{prefix}/proposal-manifest.json")
    evidence = store.read(f"{prefix}/evidence-manifest.json")
    receipt = TypeAdapter(dict[str, JsonValue]).validate_json(body)
    if (
        sha256(body) != digest
        or sha256(evidence) != receipt["review_snapshot"]
        or receipt["parquet_sha256"] != reference.digest
        or receipt["csv_sha256"] != sha256(store.read(f"{prefix}/commands.csv"))
        or receipt["review_completion"] is not None
    ):
        raise IntegrityError("Release receipt does not match the stored bundle")
    manifest = ReviewManifest.model_validate_json(evidence)
    implementation = review_store.bound_implementation()
    current = (
        manifest.dataset_id == dataset_id
        and manifest.storage == manager.storage
        and registered_revision == text_metadata(event, TABLE_REGISTRATION_METADATA)
        and receipt["implementation"] == {**implementation.review_policy, **implementation.publication}
        and manager.reference_at(["datasets", "dataset_release"], partition) == reference
        and all(
            manager.reference_at(["datasets", *name.split("/")], partition) == ref
            for name, ref in manifest.references.items()
        )
    )
    with review_store.reader() as tx:
        try:
            require_controls(tx, dataset_id, digest)
        except HumanReviewError:
            current = False
    return AssetSnapshot(reference, manager.read_version(reference), "published" if current else "stale")


def require_controls(tx: HumanReviewTransaction, dataset_id: str, digest: str) -> None:
    controls = tx.connection.execute(
        """SELECT
        (SELECT action FROM v2_publication_controls WHERE dataset_id=%s AND action IN ('hold','clear')
            ORDER BY sequence DESC LIMIT 1) AS dataset_action,
        (SELECT action FROM v2_publication_controls WHERE dataset_id=%s AND proposal=%s
            AND action IN ('revoke','attest') ORDER BY sequence DESC LIMIT 1) AS proposal_action""",
        (dataset_id, dataset_id, digest),
    ).fetchone()
    if controls is None or controls["dataset_action"] == "hold" or controls["proposal_action"] == "revoke":
        raise HumanReviewError("pending", "Publication is held or revoked")


@dataclass
class CertainReleaseIO(IOManager):
    manager: DataFrameIOManager
    prepared: tuple[ResolvedReview, ReleaseProposal] | None = None

    def load_input(self, context: InputContext) -> ReleaseProposal | pd.DataFrame:
        manager = self.manager
        if manager.review_home is None:
            raise IntegrityError("Release requires registered storage")
        home = Path(manager.review_home)
        manager.bind_configuration_producer(context)
        run_id = context.step_context.run_id
        registered = manager.run_configuration(run_id, context.asset_partition_key)
        if context.asset_key.path == ["datasets", "dataset_release"]:
            from codebench_pipeline.artifact_storage_binding import text_metadata

            event = input_materialization(context)
            if event is None or (receipt := text_metadata(event, RECEIPT)) is None:
                raise IntegrityError("Missing certain-label release receipt")
            value = inspect_certain_release(
                manager,
                registered.registration_digest,
                manager.review_store,
                registered.dataset_id,
                event,
                manager.input_reference(context),
                receipt,
            )
            if value.publication_state != "published":
                raise IntegrityError("The selected release is no longer current")
            if not isinstance(value.value, pd.DataFrame):
                raise IntegrityError("Expected a release table")
            return value.value
        snapshots = ReviewSnapshots.for_manager(home, DatasetDataService(home, context.instance), manager)
        resolved = snapshots.capture_registered(
            registered, manager, registered.review_queue_config().review_columns
        )
        if manager.input_reference(context) != resolved.manifest.references["category_eligible_annotations"]:
            raise IntegrityError("Release input differs from its verified labeling evidence")
        event = input_materialization(context)
        if event is None:
            raise IntegrityError("No materialization supplies the eligible labels")
        generated_at = datetime.fromtimestamp(event.timestamp, UTC).isoformat()
        proposal = prepare_guarded_release(
            ReleaseInputs(snapshots, resolved, None, (), generated_at),
            manager.repository_run(registered.dataset_id, run_id),
            registered,
            publication_versions=manager.review_store.publication_versions(),
        )
        self.prepared = resolved, proposal
        return proposal

    def handle_output(self, context: OutputContext, obj: pd.DataFrame) -> None:
        if self.prepared is None:
            raise IntegrityError("No verified labeling evidence for release")
        resolved, proposal = self.prepared
        manager = self.manager
        category = context.asset_partition_key
        dataset_id = resolved.snapshot.dataset_id
        ref = manager.persist_value(obj)
        if ref.digest != proposal.manifest["parquet_sha256"]:
            raise IntegrityError("Release rows differ from verified machine selection")
        with manager.review_store.transaction(timeout=10, dataset_id=dataset_id) as tx:
            registered = manager.run_configuration(context.run_id, category)
            if release_configuration_digest(registered) != proposal.manifest["release_configuration"]:
                raise IntegrityError("Release configuration changed")
            for stage, expected in resolved.manifest.references.items():
                if manager.reference_at(["datasets", *stage.split("/")], category) != expected:
                    raise IntegrityError(f"Release evidence changed: {stage}")
            require_controls(tx, dataset_id, proposal.digest)
            prefix = f"releases/{dataset_id}/dataset/{context.run_id}"
            store = manager.object_store()
            for name, text in proposal.publication.files.items():
                store.write(f"{prefix}/{name}", text.encode())
            store.write(f"{prefix}/proposal-manifest.json", proposal.body)
            store.write(f"{prefix}/evidence-manifest.json", resolved.manifest.payload())
            manager.publish_reference(context, ref)
        record_receipt(context, proposal.digest, registered.registration_digest, context.run_id)
        manager.record_output(context, obj, ref)


@io_manager(required_resource_keys={"dataset_io_manager"})
def certain_release_io(context: InitResourceContext) -> CertainReleaseIO:
    return CertainReleaseIO(context.resources.dataset_io_manager)


@asset(
    key=["datasets", "dataset_release"],
    partitions_def=DATASET_PARTITIONS,
    io_manager_key=CERTAIN_RELEASE_IO,
    dagster_type=TABLE_TYPES[CommandsTable],
    deps=[
        AssetKey(["datasets", *stage.split("/")])
        for stage in sorted(review_evidence_stages() - {"category_eligible_annotations", "category_rules"})
    ],
    ins={
        "proposal": AssetIn(
            key=AssetKey(["datasets", "category_eligible_annotations"]),
            input_manager_key=CERTAIN_RELEASE_IO,
            dagster_type=_PROPOSAL,
        ),
        "mapped_config": mapped_input("dataset_release", DatasetReleaseConfig),
    },
)
def dataset_release(
    proposal: ReleaseProposal, mapped_config: DatasetReleaseConfig
) -> Output[DataFrame[CommandsTable]]:
    if proposal.manifest["mapping_digest"] != mapped_config.digest:
        raise IntegrityError("Mapped release policy differs from verified policy")
    return Output(proposal.output, data_version=DataVersion(proposal.digest), metadata={"cache_hit": False})
