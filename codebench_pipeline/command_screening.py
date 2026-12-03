from collections import Counter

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
from codebench_pipeline.stage_configuration import GuardedLabelingConfig
from codebench_pipeline.storage import IntegrityError


def rerank_commands(
    commands: DataFrame[FilteredCommandsTable], mapped: GuardedLabelingConfig,
) -> DataFrame[RerankedCommandsTable]:
    records = frame_records(commands)
    batch = mapped.labeling_attempts.batch
    policy = batch.priority_screen
    by_id = {str(row["candidate_id"]): row for row in records}
    for pos, row in enumerate(records, 1):
        row.update(priority_position=pos, priority_family="", risk_rank=0, priority_score=0.0, operation_prefix="")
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
    table = validated_frame(records, RerankedCommandsTable)
    summary: dict[str, JsonValue] = {
        "ranked": len(records) if policy is not None else 0,
        "risk_queues": dict(risk_sizes), "operation_clusters": len(clusters),
    }
    table.attrs = {**commands.attrs, "ranking": summary}
    return table
