from collections import Counter
from collections.abc import Callable

from pandera.typing import DataFrame
from pydantic import JsonValue

from codebench_pipeline.batch_labeling_ranked import priority_packets
from codebench_pipeline.command_shortlist import score_operations
from codebench_pipeline.dataframe_schemas import (
    FilteredCommandsTable,
    RerankedCommandsTable,
    frame_records,
    model_records,
    validated_frame,
)
from codebench_pipeline.dataset_records import CandidateRecord, index_records
from codebench_pipeline.labeling_quality import SCREEN_BATCH_SIZE, SCREEN_CONTRACT, QualityRating
from codebench_pipeline.stage_configuration import GuardedLabelingConfig
from codebench_pipeline.storage import IntegrityError


def rerank_commands(
    commands: DataFrame[FilteredCommandsTable], mapped: GuardedLabelingConfig,
    screen: Callable[[list[CandidateRecord]], list[QualityRating]] | None,
) -> DataFrame[RerankedCommandsTable]:
    records = frame_records(commands)
    batch = mapped.labeling_attempts.batch
    policy = batch.priority_screen
    enabled = policy is not None and policy.screening_enabled
    if enabled != (screen is not None):
        raise IntegrityError("Screen transport must match the configured screening policy")
    by_id = {str(row["candidate_id"]): row for row in records}
    for pos, row in enumerate(records, 1):
        row.update(priority_position=pos, priority_family="", risk_rank=0, priority_score=0.0, operation_prefix="",
                   screen_quality="pending" if enabled else "disabled", screen_position=0,
                   screen_family="", screen_operation="", screen_reason="")
    counts = Counter[str]()
    risk_sizes = Counter[str]()
    clusters: set[tuple[str, str]] = set()
    if policy is not None:
        families: dict[str, dict[str, str]] = {risk.id: {} for risk in mapped.rules.risks}
        if families.keys() != policy.queries.keys():
            raise IntegrityError("Priority ranking queries must cover the configured subrisks exactly")
        candidates = index_records(model_records(commands, CandidateRecord))
        ranks = score_operations(records, policy).ranked
        weights = dict(zip(commands["candidate_id"], commands["source_weight"], strict=True))
        for rank in ranks:
            by_id[rank.identity].update(priority_family=rank.family, priority_score=rank.score, operation_prefix=rank.shape)
        # Freeze the cheap family-balanced order independently of optional model assessments.
        ordered = priority_packets(ranks, candidates, weights, families, batch.row_concurrency, policy.target_per_subrisk)
        records = [by_id[candidate.candidate_id] for packet in ordered for candidate in packet]
        for pos, row in enumerate(records, 1):
            family = str(row["priority_family"])
            risk_sizes[family] += 1
            clusters.add((family, str(row["operation_prefix"])))
            row.update(priority_position=pos, risk_rank=risk_sizes[family])
        if screen is not None:
            packets = priority_packets(ranks, candidates, weights, families, batch.row_concurrency * SCREEN_BATCH_SIZE,
                                       policy.target_per_subrisk)
            position = 0
            for packet in packets:
                if position >= policy.maximum_rows or all(len(ids) >= policy.target_per_subrisk for ids in families.values()):
                    break
                packet = packet[:policy.maximum_rows - position]
                ratings = screen(packet)
                for candidate, rating in zip(packet, ratings, strict=True):
                    position += 1
                    counts[rating.quality] += 1
                    by_id[candidate.candidate_id].update(
                        screen_position=position, screen_quality=rating.quality, screen_family=rating.family,
                        screen_operation=rating.operation, screen_reason=rating.reason,
                    )
                    if rating.worth_grounding:
                        families[rating.family][candidate.candidate_id] = candidate.candidate_id
    table = validated_frame(records, RerankedCommandsTable)
    summary: dict[str, JsonValue] = {
        "contract": SCREEN_CONTRACT, "enabled": enabled, "ranked": len(records) if policy is not None else 0,
        "risk_queues": dict(risk_sizes), "operation_clusters": len(clusters),
        "model": batch.producer(mapped.labeling_attempts.model).model if enabled else None,
        "screened": counts.total(), "quality_counts": dict(counts),
        "pending": len(records) - counts.total() if enabled else 0,
    }
    table.attrs = {**commands.attrs, "quality_screen": summary}
    return table
