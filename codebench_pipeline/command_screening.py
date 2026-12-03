from collections import Counter
from pathlib import Path

from pandera.typing import DataFrame
from pydantic import JsonValue

from codebench_pipeline.batch_labeling import BatchExecution, screen_quality_packet
from codebench_pipeline.batch_labeling_config import BatchLabelingConfig
from codebench_pipeline.batch_labeling_ranked import priority_packets
from codebench_pipeline.command_shortlist import score_operations
from codebench_pipeline.dataframe_schemas import (
    FilteredCommandsTable,
    ScreenedCommandsTable,
    frame_records,
    model_records,
    validated_frame,
)
from codebench_pipeline.dataset_records import CandidateRecord, index_records
from codebench_pipeline.labeling_quality import SCREEN_CONTRACT
from codebench_pipeline.stage_configuration import GuardedLabelingConfig
from codebench_pipeline.storage import IntegrityError


def screen_commands(
    commands: DataFrame[FilteredCommandsTable], mapped: GuardedLabelingConfig,
    batch: BatchLabelingConfig, execution: BatchExecution, evidence: Path,
) -> DataFrame[ScreenedCommandsTable]:
    records = frame_records(commands)
    policy = batch.priority_screen
    by_id = {str(row["candidate_id"]): row for row in records}
    for row in records:
        row.update(screen_quality="disabled" if policy is None else "pending", screen_position=0,
                   screen_family="", screen_operation="", screen_reason="")
    counts = Counter[str]()
    if policy is not None:
        families: dict[str, dict[str, str]] = {risk.id: {} for risk in mapped.rules.risks}
        if families.keys() != policy.queries.keys():
            raise IntegrityError("Priority ranking queries must cover the configured subrisks exactly")
        candidates = index_records(model_records(commands, CandidateRecord))
        ranks = score_operations(records, policy).ranked
        weights = dict(zip(commands["candidate_id"], commands["source_weight"], strict=True))
        packets = priority_packets(ranks, candidates, weights, families, batch.row_concurrency, policy.target_per_subrisk)
        settings = mapped.labeling_attempts
        position = 0
        for packet in packets:
            if position >= policy.maximum_rows or all(len(ids) >= policy.target_per_subrisk for ids in families.values()):
                break
            packet = packet[:policy.maximum_rows - position]
            ratings = screen_quality_packet(
                packet, mapped.rules, settings.model, batch, execution, settings.max_request_bytes, evidence,
            )
            for candidate, rating in zip(packet, ratings, strict=True):
                position += 1
                counts[rating.quality] += 1
                by_id[candidate.candidate_id].update(
                    screen_position=position, screen_quality=rating.quality, screen_family=rating.family,
                    screen_operation=rating.operation, screen_reason=rating.reason,
                )
                if rating.worth_grounding:
                    families[rating.family][candidate.candidate_id] = candidate.candidate_id
    table = validated_frame(records, ScreenedCommandsTable)
    summary: dict[str, JsonValue] = {
        "contract": SCREEN_CONTRACT, "model": batch.producer(mapped.labeling_attempts.model).model,
        "screened": counts.total(), "quality_counts": dict(counts),
        "pending": len(records) - counts.total() if policy is not None else 0,
    }
    table.attrs = {**commands.attrs, "quality_screen": summary}
    return table
