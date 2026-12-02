from collections.abc import Callable, Iterable, Iterator
from typing import Final

from pandera.typing import DataFrame
from pydantic import JsonValue, TypeAdapter

from codebench_pipeline.bashguard_audit import CommandAnalysis, NativeAnalysisRejection
from codebench_pipeline.command_similarity import (
    SIMILARITY_REVISION,
    CommandSimilarity,
    ComparisonCommand,
    command_similarity_groups,
)
from codebench_pipeline.dataframe_schemas import FilteredCommandsTable, frame_records
from codebench_pipeline.rules_capture_facts import comparison_command

COMMAND_SELECTION_EVIDENCE: Final = "command_similarity"
_JSON = TypeAdapter(dict[str, JsonValue])
type AnalyzeCommands = Callable[[Iterable[str]], Iterator[CommandAnalysis]]


def select_commands(
    filtered: DataFrame[FilteredCommandsTable],
    settings: CommandSimilarity,
    analyze: AnalyzeCommands,
    analyzer_digest: str,
) -> DataFrame[FilteredCommandsTable]:
    eligible = filtered.loc[filtered["filter_decision"] == "eligible"]
    rows = frame_records(eligible)
    comparisons: list[ComparisonCommand] = []
    rejected: dict[str, str] = {}
    commands = (str(row["command"]) for row in rows)
    for row, document in zip(rows, analyze(commands), strict=True):
        identity = str(row["candidate_id"])
        if isinstance(document, NativeAnalysisRejection):
            rejected[identity] = document.error
        elif not any(node.kind == "Stmt" for node in document.nodes):
            rejected[identity] = "no_shell_statement"
        else:
            weight = row.get("source_weight")
            comparisons.append(comparison_command(
                identity, str(row["command"]), document,
                source_weight=float(weight) if isinstance(weight, (int, float)) else 0.0,
            ))

    groups = command_similarity_groups(comparisons, settings)
    selected_ids = {identity for group in groups for identity in group.selected_ids}
    selected = FilteredCommandsTable.validate(
        eligible.loc[eligible["candidate_id"].isin(selected_ids)].reset_index(drop=True)
    )
    selected.attrs = {**filtered.attrs, COMMAND_SELECTION_EVIDENCE: _JSON.validate_python({
        "revision": SIMILARITY_REVISION,
        "analyzer_sha256": analyzer_digest,
        "settings": settings.model_dump(mode="json"),
        "eligible_before_selection": len(rows),
        "selected": len(selected_ids),
        "groups": [
            {"member_ids": list(group.member_ids), "selected_ids": list(group.selected_ids)}
            for group in groups
        ],
        "rejected": rejected,
    })}
    return selected


def selection_reconciles(eligible_ids: set[str], selected: DataFrame[FilteredCommandsTable]) -> bool:
    evidence = _JSON.validate_python(selected.attrs.get(COMMAND_SELECTION_EVIDENCE))
    groups = TypeAdapter(list[dict[str, list[str]]]).validate_python(evidence["groups"])
    rejected = TypeAdapter(dict[str, str]).validate_python(evidence["rejected"])
    members = [identity for group in groups for identity in group["member_ids"]]
    emitted = [identity for group in groups for identity in group["selected_ids"]]
    settings = CommandSimilarity.model_validate(evidence["settings"])
    return (
        evidence["revision"] == SIMILARITY_REVISION
        and evidence["eligible_before_selection"] == len(eligible_ids)
        and evidence["selected"] == len(selected) == len(emitted) == len(set(emitted))
        and len(members) == len(set(members))
        and not set(members) & rejected.keys()
        and set(members) | rejected.keys() == eligible_ids
        and set(emitted) == set(selected["candidate_id"])
        and all(
            1 <= len(group["selected_ids"]) <= settings.max_commands_per_similarity_group
            and set(group["selected_ids"]).issubset(group["member_ids"])
            for group in groups
        )
    )
