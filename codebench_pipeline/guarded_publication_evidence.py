from dataclasses import dataclass
from typing import Literal

import pandas as pd
from pandera.typing import DataFrame
from pydantic import JsonValue, TypeAdapter

from codebench_pipeline.batch_labeling_ranked import (
    QUALITY_DEFERRED,
    QUOTA_DEFERRED,
    QUOTA_RECEIPT,
    SCREEN_PENDING,
)
from codebench_pipeline.dataframe_schemas import (
    FilteredCommandsTable,
    LabelingAttemptsTable,
    RerankedCommandsTable,
    model_records,
)
from codebench_pipeline.dataset_command_selection import COMMAND_SELECTION_EVIDENCE, selection_reconciles
from codebench_pipeline.dataset_finalization import normalized_command
from codebench_pipeline.dataset_records import CandidateRecord, LabelDecision
from codebench_pipeline.grounding_sources import CandidateEvidence
from codebench_pipeline.grounding_tables import verify_jury_support, verify_live_support
from codebench_pipeline.guarded_publication_selection import REQUIRED_CONTRIBUTIONS
from codebench_pipeline.human_review import CompletionToken, HumanReviewError, ReviewDecision
from codebench_pipeline.labeling_tables import attempted_machine_labels, failures_from_attempts
from codebench_pipeline.models import Digest
from codebench_pipeline.release_stage_settings import DatasetReleaseConfig
from codebench_pipeline.repository_receipts import RepositoryRun, sha256
from codebench_pipeline.review_snapshots import ResolvedReview, ReviewSnapshots


@dataclass(frozen=True, slots=True)
class ReleaseInputs:
    """Read only the evidence named by the completed review's immutable manifest."""

    snapshots: ReviewSnapshots
    resolved: ResolvedReview
    token: CompletionToken | None
    decisions: tuple[ReviewDecision, ...]
    generated_at: str | None = None

    def frame(
        self,
        stage: Literal[
            "merged_command_candidates",
            "filtered_commands",
            "deduplicated_commands",
            "reranked_commands",
            "labeling_attempts",
            "proposed_annotations",
            "deduplicated_annotations",
        ],
    ) -> pd.DataFrame:
        return self.snapshots.frame(self.resolved.manifest, stage)

    def attempts(self) -> DataFrame[LabelingAttemptsTable]:
        return LabelingAttemptsTable.validate(self.frame("labeling_attempts"))


@dataclass(frozen=True, slots=True)
class ReleaseAuthorization:
    mapping_digest: Digest
    configuration_digest: Digest
    publication_versions: dict[str, str]


@dataclass(frozen=True, slots=True)
class ReleaseSource:
    origin_id: str
    capture_sha256: str
    source_binding: str


@dataclass(frozen=True, slots=True)
class ReleaseExecution:
    dataset_id: str
    mapping_digest: Digest
    attempts: DataFrame[LabelingAttemptsTable]
    counts: dict[str, JsonValue]
    sources: dict[str, ReleaseSource]
    baseline: frozenset[str]
    capture_locks: dict[str, str]
    configuration_digest: Digest
    publication_versions: dict[str, str]

    @classmethod
    def bind(
        cls,
        run: RepositoryRun,
        inputs: ReleaseInputs,
        settings: DatasetReleaseConfig,
        authorization: ReleaseAuthorization,
    ) -> "ReleaseExecution":
        if run.dataset_id != inputs.resolved.snapshot.dataset_id or (
            inputs.token is not None and run.dataset_id != inputs.token.dataset_id
        ):
            raise HumanReviewError("stale", "Release evidence belongs to another dataset")
        if settings.digest != authorization.mapping_digest:
            raise HumanReviewError("stale", "Release mapping differs from the authorized configuration")
        attempts = inputs.attempts()
        verify_jury_support(
            attempts, expected_binding=settings.expected_jury_binding,
            require_independent_assessment=settings.require_independent_assessment,
        )
        merged = inputs.frame("merged_command_candidates")
        counts = reconciled_counts(inputs, attempts, merged)
        candidates = model_records(inputs.resolved.reviewed, CandidateRecord)
        verify_live_support(
            attempts,
            settings.grounding.verifier_config(),
            selected=frozenset(candidate.candidate_id for candidate in candidates),
        )
        sources = CandidateEvidence.from_frame(attempts, run, settings.collection)
        captures: dict[str, ReleaseSource] = {}
        for candidate in candidates:
            source = sources.resolve(candidate)
            captures[candidate.candidate_id] = ReleaseSource(
                source.origin_id, source.capture_sha256, source.source_binding
            )
        baseline: set[str] = set()
        if "source_weight" not in inputs.resolved.reviewed:
            for candidate in model_records(merged, CandidateRecord):
                branch, _, raw_id = candidate.candidate_id.partition(":")
                if (
                    branch != "keenable"
                    and sources.repositories[branch].rows[raw_id].origin_id not in REQUIRED_CONTRIBUTIONS
                ):
                    baseline.add(normalized_command(candidate.command))
        return cls(
            run.dataset_id,
            authorization.mapping_digest,
            attempts,
            counts,
            captures,
            frozenset(baseline),
            {
                **{branch: binding.receipt.upstream[0] for branch, binding in sources.repositories.items()},
                "keenable": sha256(sources.lock.model_dump_json().encode()),
            },
            authorization.configuration_digest,
            authorization.publication_versions,
        )


def _identity_set(frame: pd.DataFrame) -> set[str]:
    identities = set(frame["candidate_id"])
    if len(identities) != len(frame):
        raise HumanReviewError("stale", "Release reconciliation found duplicate candidate identities")
    return identities


def reconciled_counts(
    inputs: ReleaseInputs, attempts: DataFrame[LabelingAttemptsTable], merged: pd.DataFrame
) -> dict[str, JsonValue]:
    filtered = inputs.frame("filtered_commands")
    proposed = inputs.frame("proposed_annotations")
    failures = failures_from_attempts(attempts)
    dedup = inputs.frame("deduplicated_annotations")
    eligible = inputs.resolved.reviewed
    label_by_id = attempted_machine_labels(attempts)
    if any(
        label_by_id.get(label.candidate_id) != label
        for frame in (proposed, dedup, eligible)
        for label in model_records(frame, LabelDecision)
    ):
        raise HumanReviewError("stale", "Snapshot machine labels differ from the verified labeling attempts")
    duplicates = TypeAdapter(list[dict[str, JsonValue]]).validate_python(dedup.attrs.get("duplicates"))
    category_exclusions = TypeAdapter(list[dict[str, JsonValue]]).validate_python(
        eligible.attrs.get("category_exclusions")
    )
    success_ids, failure_ids = _identity_set(proposed), _identity_set(failures)
    duplicate_ids = {str(row["duplicate_id"]) for row in duplicates}
    excluded_ids = {str(row["candidate_id"]) for row in category_exclusions}
    attempts_ids = _identity_set(attempts)
    dedup_ids, eligible_ids = _identity_set(dedup), _identity_set(eligible)
    eligible_commands = filtered.loc[filtered["filter_decision"] == "eligible"]
    filter_ids = _identity_set(eligible_commands)
    selected_ids = filter_ids
    bashguard_prefilter = False
    if "deduplicated_commands" in inputs.resolved.manifest.references:
        selected = FilteredCommandsTable.validate(inputs.frame("deduplicated_commands"))
        selected_ids = _identity_set(selected)
        bashguard_prefilter = "labeling_prefilter" in selected.attrs.get(COMMAND_SELECTION_EVIDENCE, {})
        originals = dict(zip(eligible_commands["candidate_id"], eligible_commands["command"], strict=True))
        if not selection_reconciles(filter_ids, selected, original_commands=originals):
            raise HumanReviewError("stale", "Command selection evidence does not reconcile with the filter")
    not_sampled = 0
    shortlist = False
    if "reranked_commands" in inputs.resolved.manifest.references:
        ranked = RerankedCommandsTable.validate(inputs.frame("reranked_commands"))
        if _identity_set(ranked) != selected_ids:
            raise HumanReviewError("stale", "Ranked candidates differ from the selected originals")
        if "sample_position" in ranked:
            sampled = ranked.loc[ranked["sample_position"] > 0]
            selected_ids = _identity_set(sampled)
            not_sampled = len(ranked) - len(sampled)
            shortlist = "subcommand_shortlist" in ranked.attrs.get("ranking", {})
    if (
        _identity_set(merged) != _identity_set(filtered)
        or selected_ids != attempts_ids
        or attempts_ids != success_ids | failure_ids
        or success_ids & failure_ids
        or _identity_set(attempts.loc[attempts["status"] == "success"]) != success_ids
        or _identity_set(attempts.loc[attempts["status"] == "failure"]) != failure_ids
        or len(duplicate_ids) != len(duplicates)
        or not {str(row["survivor_id"]) for row in duplicates} <= dedup_ids
        or dedup_ids & duplicate_ids
        or success_ids != dedup_ids | duplicate_ids
        or len(excluded_ids) != len(category_exclusions)
        or eligible_ids & excluded_ids
        or dedup_ids != eligible_ids | excluded_ids
        or (
            inputs.token is not None
            and {row.candidate_id for row in inputs.decisions} != set(inputs.resolved.snapshot.candidate_ids)
        )
    ):
        raise HumanReviewError(
            "stale", "Collection source, filter, labeling, deduplication or review counts do not reconcile"
        )
    deferred = int(
        (
            (failures["failure_code"] == QUOTA_DEFERRED)
            & (failures["attempt_evidence_reference"] == QUOTA_RECEIPT)
        ).sum()
    )
    screened_out = int((
        (failures["failure_code"] == QUALITY_DEFERRED)
        & (failures["attempt_evidence_reference"] == QUOTA_RECEIPT)
    ).sum())
    pending = int(((failures["failure_code"] == SCREEN_PENDING)
                   & (failures["attempt_evidence_reference"] == QUOTA_RECEIPT)).sum())
    if bashguard_prefilter and (
        not_sampled or deferred or screened_out or pending
        or attempts.attrs.get("labeling_quota", {}).get("bashguard_admitted") != len(selected_ids)
    ):
        raise HumanReviewError("stale", "BashGuard matches did not all enter labeling")
    return {
        "candidates": len(merged),
        "eligible_to_label": len(attempts),
        "removed_before_labeling": len(filter_ids) - len(selected_ids),
        **({"outside_subcommand_shortlist" if shortlist else "outside_cluster_sample": not_sampled} if not_sampled else {}),
        "filter_decisions": {str(k): int(v) for k, v in filtered["filter_decision"].value_counts().items()},
        "supported": len(proposed),
        "unsupported": len(failures) - deferred - screened_out - pending,
        "quota_deferred": deferred,
        **({"quality_deferred": screened_out} if screened_out else {}),
        **({"screen_pending": pending} if pending else {}),
        "exact_duplicates": len(duplicates),
        "category_excluded": len(category_exclusions),
        "category_eligible": len(eligible),
        **({"uncertain_eligible": len(inputs.resolved.snapshot.candidate_ids)} if inputs.token is None else {}),
        "reviewed": len(inputs.decisions),
    }
