from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from dagster import AssetKey
from test_dataset_rules import make_candidate, make_label, make_rules
from test_declared_dataset_graph import fixture_spec

from codebench_pipeline.batch_labeling_config import JuryConfig
from codebench_pipeline.dataframe_schemas import (
    LabelingAttemptsTable,
    ProposedAnnotationsTable,
    validated_frame,
)
from codebench_pipeline.dataset_assets_annotations import annotation_assets
from codebench_pipeline.dataset_config import StorageConfig
from codebench_pipeline.finalization_table_asset import ProjectionInput
from codebench_pipeline.guarded_publication_evidence import (
    ReleaseAuthorization,
    ReleaseExecution,
    ReleaseInputs,
)
from codebench_pipeline.human_review import CompletionToken, HumanReviewError, ReviewSnapshot
from codebench_pipeline.labeling_outcomes import label_attempt
from codebench_pipeline.labeling_stage_settings import ProposalRules
from codebench_pipeline.labeling_tables import proposed_from_attempts
from codebench_pipeline.repository_receipts import RepositoryRun
from codebench_pipeline.review_snapshots import ResolvedReview, ReviewManifest, ReviewSnapshots
from codebench_pipeline.stage_configuration import DeclaredGlobalConfig
from codebench_pipeline.storage import IntegrityError

PROPOSED = AssetKey(["datasets", "proposed_annotations"])
BINDING = "a" * 64


def test_proposal_rejects_an_embedded_jury_receipt_without_its_binding() -> None:
    attempts = validated_frame([], LabelingAttemptsTable)
    attempts.attrs["labeling_jury"] = {}

    with pytest.raises(IntegrityError, match="jury role binding"):
        proposed_from_attempts(attempts, ProposalRules.from_rules(make_rules()))


@pytest.mark.parametrize("binding", [None, "f" * 64, BINDING])
def test_protected_proposal_cache_rechecks_receipt_coverage_and_registered_binding(binding: str | None) -> None:
    rules = ProposalRules.from_rules(make_rules(), expected_jury_binding=BINDING)
    attempts = validated_frame([], LabelingAttemptsTable)
    if binding is not None:
        attempts.attrs.update(
            labeling_jury_binding=binding, labeling_jury={"added-candidate": "{}"}, labeling_support={}
        )
    projection = ProjectionInput(attempts, signature=BINDING)
    projection.cached = validated_frame([], ProposedAnnotationsTable)
    proposal = next(asset for asset in annotation_assets() if asset.key == PROPOSED)

    with pytest.raises(IntegrityError, match="jury"):
        proposal(projection, rules)


def test_historical_proposal_can_replay_without_jury_attributes() -> None:
    rules = ProposalRules.from_rules(make_rules())
    attempts = validated_frame([], LabelingAttemptsTable)
    projection = ProjectionInput(attempts, signature=BINDING)
    projection.cached = proposed_from_attempts(attempts, rules)
    proposal = next(asset for asset in annotation_assets() if asset.key == PROPOSED)

    assert proposal(projection, rules).value.empty


def test_config_mapping_binds_jury_to_inherited_producer_without_exporting_models(tmp_path: Path) -> None:
    spec = fixture_spec(tmp_path)
    historical = DeclaredGlobalConfig.from_spec(spec)
    assert "expected_jury_binding" not in historical.proposal_config().model_dump()
    assert "expected_jury_binding" not in historical.release_config().model_dump()
    assert historical.proposal_config().model_dump_json() == ProposalRules.from_rules(historical.rules).model_dump_json()
    batch = spec.annotation.batch
    assert batch is not None
    jury = JuryConfig(model=spec.annotation.model.model_copy(update={"model": "different-judge"}))
    annotation = spec.annotation.model_copy(update={"batch": batch.model_copy(update={"jury": jury})})
    registered = DeclaredGlobalConfig.from_spec(spec.model_copy(update={"annotation": annotation}))
    producer = spec.annotation.model.model_copy(update={"model": "different-producer"})
    reconfigured = DeclaredGlobalConfig.from_spec(
        spec.model_copy(update={"annotation": annotation.model_copy(update={"model": producer})})
    )

    binding = registered.proposal_config().expected_jury_binding
    assert binding is not None
    assert registered.release_config().expected_jury_binding == binding
    assert reconfigured.proposal_config().expected_jury_binding != binding
    assert reconfigured.release_config().expected_jury_binding != binding
    for mapping in (registered.proposal_config(), registered.release_config()):
        assert "different-judge" not in mapping.model_dump_json()


@pytest.mark.parametrize("jury_required", [True, False], ids=["stripped-jury", "changed-effective-label"])
def test_release_rejects_unverified_snapshot_machine_evidence(tmp_path: Path, jury_required: bool) -> None:
    registered = DeclaredGlobalConfig.from_spec(fixture_spec(tmp_path))
    settings = registered.release_config().model_copy(
        update={"expected_jury_binding": BINDING if jury_required else None}
    )
    candidate = make_candidate()
    label = make_label(candidate, make_rules()).model_copy(update={"documentation_urls": []})
    attempt = label_attempt(candidate, label, [], BINDING, "label/result.json")
    attempts = validated_frame([attempt.model_dump(mode="json")], LabelingAttemptsTable)
    proposal = validated_frame(
        [{**candidate.model_dump(mode="json"), **label.model_dump(mode="json", by_alias=True)}],
        ProposedAnnotationsTable,
    )
    reviewed = proposal.copy()
    reviewed.loc[:, "description"] = "Description changed after machine labeling."
    frames = {
        "labeling_attempts": attempts,
        "proposed_annotations": proposal,
        "deduplicated_annotations": proposal,
        "filtered_commands": pd.DataFrame({"candidate_id": [candidate.candidate_id], "filter_decision": ["eligible"]}),
        "merged_command_candidates": proposal,
    }
    snapshot = ReviewSnapshot(
        dataset_id="synthetic", snapshot_id=BINDING, candidate_ids=(), eligible_candidate_ids=()
    )
    manifest = ReviewManifest(
        dataset_id=snapshot.dataset_id,
        storage=StorageConfig(local_root=str(tmp_path)),
        publication=registered.scopes.human_review_queue.human_review_queue,
        references={},
        evidence={},
        implementation={},
    )
    token = CompletionToken(
        dataset_id=snapshot.dataset_id,
        batch_id="review",
        generation=1,
        batch_revision=0,
        snapshot_id=BINDING,
        decision_digest=BINDING,
        token="synthetic-review-token",
    )
    snapshots = Mock(spec=ReviewSnapshots)
    snapshots.frame.side_effect = lambda _manifest, stage: frames[stage]
    inputs = ReleaseInputs(snapshots, ResolvedReview(manifest, snapshot, reviewed, registered.rules), token, ())
    authorization = ReleaseAuthorization(settings.digest, BINDING, {})
    run = RepositoryRun(tmp_path, snapshot.dataset_id, "run")

    if jury_required:
        with pytest.raises(IntegrityError, match="jury role binding"):
            ReleaseExecution.bind(run, inputs, settings, authorization)
    else:
        with pytest.raises(HumanReviewError, match="Snapshot machine labels"):
            ReleaseExecution.bind(run, inputs, settings, authorization)
