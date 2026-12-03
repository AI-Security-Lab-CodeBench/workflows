from collections.abc import Callable
from pathlib import Path

import pandas as pd
from pydantic import JsonValue, TypeAdapter

from codebench_pipeline.category_rules import CategoryRules
from codebench_pipeline.data_views import DatasetDataService
from codebench_pipeline.dataset_branches import Branch, annotation_stage_id, automatic_stage_id
from codebench_pipeline.human_review import (
    CompletionEffect,
    CompletionToken,
    HumanReviewError,
    PublicationReference,
    ReviewSnapshot,
)
from codebench_pipeline.human_review_store import HumanReviewStore
from codebench_pipeline.label_corrections import annotation_review_validation, validate_review_edits
from codebench_pipeline.labeling_stage_settings import ProposalRules
from codebench_pipeline.object_store import ObjectStore
from codebench_pipeline.review_api_models import EvidenceResponse, EvidenceTarget, PublicationTarget
from codebench_pipeline.review_evidence import review_evidence
from codebench_pipeline.review_snapshots import ResolvedReview, ReviewSnapshots
from codebench_pipeline.review_stages import ReviewInput, annotation_stage
from codebench_pipeline.review_workflow import ReviewWorkflow


class AnnotationReviewSource:
    def __init__(self, snapshots: ReviewSnapshots, capture: Callable[[str], ResolvedReview]) -> None:
        self.snapshots = snapshots
        self.capture = capture

    def current(self, dataset_id: str) -> ReviewInput:
        resolved = self.capture(dataset_id)
        reviewed = pd.DataFrame(resolved.reviewed, copy=False)
        uncertain = reviewed.loc[reviewed["candidate_id"].isin(resolved.snapshot.candidate_ids)].copy()
        return ReviewInput(
            resolved.snapshot,
            uncertain,
            "candidate_id",
            validation=annotation_review_validation(ProposalRules.from_rules(resolved.rules)),
            evidence={"manifest": resolved.manifest.model_dump(mode="json")},
            column_schema={
                column: {"editable": False}
                for column in uncertain.columns
                if column in {"command", "risk_candidates"}
            },
        )

    def evidence(self, snapshot: ReviewSnapshot, candidate_id: str) -> EvidenceResponse:
        return review_evidence(self.snapshots, snapshot, candidate_id)


class ReviewService(ReviewWorkflow):
    """Dataset-inclusion adapter; lifecycle and decisions live in ReviewWorkflow."""

    def __init__(
        self,
        home: Path,
        data: DatasetDataService,
        publish: Callable[[CompletionToken], PublicationReference | CompletionEffect] | None = None,
        branch: Branch = "dataset",
    ) -> None:
        self.branch: Branch = branch
        self.snapshots = ReviewSnapshots.from_environment(home, data, branch)

        super().__init__(
            HumanReviewStore(home),
            annotation_stage(),
            AnnotationReviewSource(self.snapshots, lambda dataset_id: self.snapshots.capture(dataset_id)),
        )

    def validate_edits(
        self,
        rows: tuple[dict[str, JsonValue], ...],
        edits: dict[str, JsonValue],
        validation: dict[str, JsonValue],
    ) -> None:
        rules = (
            ProposalRules.model_validate_json(TypeAdapter(JsonValue).dump_json(validation["taxonomy"]))
            if "taxonomy" in validation
            else ProposalRules.from_rules(CategoryRules.model_validate(validation["rules"]))
        )
        for row in rows:
            validate_review_edits(row, edits, rules)

    def evidence(self, target: EvidenceTarget) -> EvidenceResponse:
        stored = super().evidence(target)
        with self.store.reader() as tx:
            snapshot = tx.get_batch(target.batch_id).snapshot
        original = self.source.evidence(snapshot, target.candidate_id)
        return EvidenceResponse(fields={**original.fields, **stored.fields})

    def download(self, target: PublicationTarget) -> bytes:
        if target.publication_id.startswith("certain-"):
            from dagster import AssetKey, DagsterEventType

            from codebench_pipeline.artifact_storage_binding import record_binding, text_metadata
            from codebench_pipeline.guarded_publication_certain import (
                CERTAIN_RELEASE_IO,
                RECEIPT,
                require_controls,
            )
            from codebench_pipeline.object_store import sha256

            run_id = target.publication_id.removeprefix("certain-")
            data = self.snapshots.data
            records = data.instance.get_records_for_run(run_id, of_type=DagsterEventType.ASSET_MATERIALIZATION)
            for record in records.records:
                if record.asset_key != AssetKey(["datasets", "dataset_release"]) or record.partition_key is None:
                    continue
                digest = text_metadata(record, RECEIPT)
                if digest is None or data.registry.producing_dataset(record.partition_key) != target.dataset_id:
                    continue
                storage, ref = record_binding(self.snapshots.home, data.instance, record, manager_key=CERTAIN_RELEASE_IO)
                store = ObjectStore.from_environment(storage)
                prefix = f"releases/{target.dataset_id}/dataset/{record.run_id}"
                with self.store.reader() as tx:
                    require_controls(tx, target.dataset_id, digest)
                    manifest = store.read(f"{prefix}/proposal-manifest.json")
                    payload = store.read(f"{prefix}/commands.csv")
                    receipt = TypeAdapter(dict[str, JsonValue]).validate_json(manifest)
                    if sha256(manifest) != digest or receipt["csv_sha256"] != sha256(payload) or receipt["parquet_sha256"] != ref.digest:
                        raise HumanReviewError("conflict", "Automatic publication differs from its receipt")
                    return payload
            raise HumanReviewError("not_found", "No certain-label publication belongs to this dataset and run")
        with self.store.reader() as tx:
            reference = tx.get_publication(target.publication_id)
            if (
                reference.authorization.dataset_id != target.dataset_id
                or reference.authorization.review_stage
                not in {"annotations", "automatic", "documentation_annotations", "documentation_automatic"}
            ):
                raise HumanReviewError("not_found", "Publication does not belong to this dataset and stage")
            snapshot = tx.get_batch(reference.authorization.batch_id).snapshot
        if snapshot.snapshot_id != reference.authorization.snapshot_id:
            raise HumanReviewError("conflict", "Publication review snapshot binding mismatch")
        manifest = self.snapshots.manifest(snapshot)
        if manifest.dataset_id != target.dataset_id:
            raise HumanReviewError("conflict", "Publication manifest has a different dataset binding")
        if reference.authorization.review_stage not in {
            annotation_stage_id(manifest.branch),
            automatic_stage_id(manifest.branch),
        }:
            raise HumanReviewError("conflict", "Publication manifest has a different branch binding")
        return ObjectStore.from_environment(manifest.storage).read(reference.csv_reference)
