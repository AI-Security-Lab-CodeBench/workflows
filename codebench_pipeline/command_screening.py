from collections import Counter, defaultdict, deque

from pandera.typing import DataFrame
from pydantic import JsonValue

from codebench_pipeline.batch_labeling_config import ClusterSample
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
from codebench_pipeline.storage import IntegrityError, fingerprint


def cluster_sample_positions(
    records: list[dict[str, JsonValue]], settings: ClusterSample,
) -> dict[str, int]:
    clusters = defaultdict[tuple[str, str], list[str]](list)
    for row in records:
        if row["filter_decision"] == "eligible":
            clusters[str(row["priority_family"]), str(row["operation_prefix"])].append(str(row["candidate_id"]))
    queues = deque[deque[str]]()
    for cluster in sorted(clusters, key=lambda key: fingerprint([settings.seed, *key])):
        members = sorted(clusters[cluster], key=lambda identity: fingerprint([settings.seed, identity]))
        queues.append(deque(members[:settings.per_cluster]))
    positions: dict[str, int] = {}
    while queues and len(positions) < settings.limit:
        queue = queues.popleft()
        positions[queue.popleft()] = len(positions) + 1
        if queue:
            queues.append(queue)
    return positions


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
    if policy is not None and policy.cluster_sample is not None:
        settings = policy.cluster_sample
        positions = cluster_sample_positions(records, settings)
        table["sample_position"] = [positions.get(identity, 0) for identity in table["candidate_id"]]
        table = RerankedCommandsTable.validate(table)
        summary["cluster_sample"] = {**settings.model_dump(mode="json"), "selected": len(positions)}
    table.attrs = {**commands.attrs, "ranking": summary}
    return table
