from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Final, Literal

import pandas as pd
from pandera.typing import DataFrame
from pydantic import JsonValue, TypeAdapter

from codebench_pipeline.bashguard_audit import (
    CommandAnalysis,
    LabelingCommandAnalysis,
    NativeAnalysisRejection,
)
from codebench_pipeline.command_shortlist import CommandSelectionSettings, rank_commands
from codebench_pipeline.command_similarity import (
    SIMILARITY_REVISION,
    CommandSimilarity,
    ComparisonCommand,
    command_similarity_groups,
)
from codebench_pipeline.dataframe_schemas import FilteredCommandsTable, frame_records
from codebench_pipeline.labeling_operation_catalog import LabelingOperationCatalog
from codebench_pipeline.labeling_prefilter import HintResult, LabelingPrefilter
from codebench_pipeline.rules_capture_facts import comparison_command
from codebench_pipeline.rules_contracts import EvaluationInput
from codebench_pipeline.storage import IntegrityError

COMMAND_SELECTION_EVIDENCE: Final = "command_similarity"
_JSON = TypeAdapter(dict[str, JsonValue])
type AnalyzeCommands = Callable[[Iterable[str]], Iterator[CommandAnalysis]]
type MatchHints = Callable[[LabelingPrefilter, tuple[EvaluationInput, ...]], tuple[HintResult, ...]]


def select_hinted_commands(
    filtered: DataFrame[FilteredCommandsTable],
    settings: CommandSelectionSettings,
    match_hints: MatchHints,
    runtime: str,
) -> DataFrame[FilteredCommandsTable]:
    bundle = settings.labeling_prefilter
    if bundle is None:
        raise IntegrityError("Missing BashGuard labeling prefilter")
    eligible = filtered.loc[filtered["filter_decision"] == "eligible"]
    inputs: list[EvaluationInput] = []
    results: dict[str, HintResult] = {}
    rows = frame_records(eligible)
    for row in rows:
        identity, command = str(row["candidate_id"]), str(row["command"])
        if not command.strip() or len(command.encode()) > 65536:
            results[identity] = HintResult(id=identity, status="input_error", matches=())
        else:
            inputs.append(EvaluationInput(id=identity, command=command))
    for expected, result in zip(inputs, match_hints(bundle, tuple(inputs)), strict=True):
        if result.id != expected.id:
            raise IntegrityError("BashGuard hint result does not identify the submitted command")
        results[result.id] = result
    comparisons: list[ComparisonCommand] = []
    for row in rows:
        identity = str(row["candidate_id"])
        if results[identity].status == "match":
            weight = row.get("source_weight")
            # Compare original text byte for byte: masked operands and near
            # neighbors must not remove a distinct command that passed CEL.
            comparisons.append(ComparisonCommand(
                identity, str(row["command"]), source_weight=float(weight) if isinstance(weight, (int, float)) else 0.0,
            ))
    groups = command_similarity_groups(comparisons, CommandSimilarity(maximum_distance=0))
    selected_ids = {identity for group in groups for identity in group.selected_ids}
    selected_rows = eligible.loc[eligible["candidate_id"].isin(selected_ids)].reset_index(drop=True)
    selected_rows["risk_candidates"] = pd.Series(
        [sorted({match.family for match in results[identity].matches}) for identity in selected_rows["candidate_id"]],
        dtype=object,
    )
    selected = FilteredCommandsTable.validate(selected_rows)
    selected.attrs = {**filtered.attrs, COMMAND_SELECTION_EVIDENCE: _JSON.validate_python({
        "revision": SIMILARITY_REVISION,
        "analyzer_sha256": runtime,
        "settings": settings.model_dump(mode="json"),
        "eligible_before_selection": len(rows),
        "selected": len(selected_ids),
        "groups": [
            {"member_ids": list(group.member_ids), "selected_ids": list(group.selected_ids)}
            for group in groups
        ],
        "rejected": {identity: result.status for identity, result in results.items() if result.status != "match"},
        "labeling_prefilter": {
            "bundle_sha256": bundle.digest,
            "results": {identity: result.model_dump(mode="json") for identity, result in results.items()},
        },
    })}
    return selected


@dataclass(frozen=True)
class OperationAdmission:
    status: Literal["related", "unrelated", "unresolved"]
    families: list[str]
    matches: list[dict[str, JsonValue]]
    unresolved_calls: int
    quota_operations: list[str]


def operation_admission(document: CommandAnalysis, catalog: LabelingOperationCatalog) -> OperationAdmission:
    if not isinstance(document, LabelingCommandAnalysis):
        raise IntegrityError("CLI catalog analysis is missing its call results")
    if [(c.start, c.end) for c in document.operation_calls] != [(c.start, c.end) for c in document.calls]:
        raise IntegrityError("CLI catalog results do not account for every parsed call")
    families: set[str] = set()
    quota_operations: set[str] = set()
    matches: list[dict[str, JsonValue]] = []
    unresolved = 0
    for call in document.operation_calls:
        if not call.program and not call.selector:
            unresolved += 1
            continue
        cli = catalog.programs.get(call.program)
        operation = cli.operations.get(call.selector) if cli else None
        if operation is None:
            raise IntegrityError("CLI match is outside the configured catalog")
        if not operation.unrelated:
            quota_operations.add(f"{call.program} {operation.canonical or call.selector}")
        if operation.ambiguous or operation.unreviewed:
            unresolved += 1
        families.update(operation.families)
        matches.append({"start": call.start, "end": call.end, "program": call.program, "selector": call.selector})
    status = "related" if families else "unresolved" if unresolved or not matches else "unrelated"
    return OperationAdmission(status, sorted(families), matches, unresolved, sorted(quota_operations))


def select_commands(
    filtered: DataFrame[FilteredCommandsTable],
    settings: CommandSimilarity,
    analyze: AnalyzeCommands,
    analyzer_digest: str,
) -> DataFrame[FilteredCommandsTable]:
    if isinstance(settings, CommandSelectionSettings) and settings.labeling_prefilter is not None:
        raise IntegrityError("BashGuard hint selection requires its server client")
    eligible = filtered.loc[filtered["filter_decision"] == "eligible"]
    rows = frame_records(eligible)
    comparisons: list[ComparisonCommand] = []
    rejected: dict[str, str] = {}
    operation_evidence: dict[str, JsonValue] = {}
    family_hints: dict[str, list[str]] = {}
    catalog = settings.operation_catalog if isinstance(settings, CommandSelectionSettings) else None
    commands = (str(row["command"]) for row in rows)
    for row, document in zip(rows, analyze(commands), strict=True):
        identity = str(row["candidate_id"])
        if isinstance(document, NativeAnalysisRejection):
            rejected[identity] = document.error
        elif not any(node.kind == "Stmt" for node in document.nodes):
            rejected[identity] = "no_shell_statement"
        else:
            if catalog is not None:
                admission = operation_admission(document, catalog)
                operation_evidence[identity] = {
                    "status": admission.status, "matches": list(admission.matches),
                    "unresolved_calls": admission.unresolved_calls,
                    "quota_operations": list[JsonValue](admission.quota_operations),
                }
                if admission.status == "unrelated":
                    rejected[identity] = "unrelated_cli_operations"
                    continue
                family_hints[identity] = admission.families
                row["risk_candidates"] = list(admission.families)
            weight = row.get("source_weight")
            comparisons.append(comparison_command(
                identity, str(row["command"]), document,
                source_weight=float(weight) if isinstance(weight, (int, float)) else 0.0,
            ))

    groups = command_similarity_groups(comparisons, settings)
    selected_ids = {identity for group in groups for identity in group.selected_ids}
    shortlist_evidence: dict[str, JsonValue] = {}
    if isinstance(settings, CommandSelectionSettings) and settings.shortlist is not None:
        winners = [row for row in rows if str(row["candidate_id"]) in selected_ids]
        result = rank_commands(winners, settings.shortlist)
        shortlist_evidence = {
            "shortlist": [row.identity for row in result.ranked],
            "missing_source_context": list(result.missing_context),
        }
        selected_ids = {row.identity for row in result.ranked}
    selected_rows = eligible.loc[eligible["candidate_id"].isin(selected_ids)].reset_index(drop=True)
    if catalog is not None and not selected_rows.empty:
        selected_rows["risk_candidates"] = pd.Series(
            [family_hints[identity] for identity in selected_rows["candidate_id"]], dtype=object
        )
    selected = FilteredCommandsTable.validate(selected_rows)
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
        **({"operation_admission": operation_evidence} if catalog is not None else {}),
        **shortlist_evidence,
    })}
    return selected


def selection_reconciles(
    eligible_ids: set[str], selected: DataFrame[FilteredCommandsTable], *, original_commands: dict[str, str] | None = None,
) -> bool:
    evidence = _JSON.validate_python(selected.attrs.get(COMMAND_SELECTION_EVIDENCE))
    groups = TypeAdapter(list[dict[str, list[str]]]).validate_python(evidence["groups"])
    rejected = TypeAdapter(dict[str, str]).validate_python(evidence["rejected"])
    members = [identity for group in groups for identity in group["member_ids"]]
    emitted = [identity for group in groups for identity in group["selected_ids"]]
    settings = CommandSelectionSettings.model_validate(evidence["settings"])
    if (prefilter := settings.labeling_prefilter) is not None:
        hints = TypeAdapter(dict[str, JsonValue]).validate_python(evidence["labeling_prefilter"])
        results = TypeAdapter(dict[str, HintResult]).validate_json(TypeAdapter(JsonValue).dump_json(hints["results"]))
        families = {rule.id: rule.family for rule in prefilter.rules}
        if (
            hints["bundle_sha256"] != prefilter.digest
            or results.keys() != eligible_ids
            or any(identity != result.id for identity, result in results.items())
            or any(match.family != families.get(match.rule_id) for result in results.values() for match in result.matches)
            or {identity: result.status for identity, result in results.items() if result.status != "match"} != rejected
            or any(len(group["selected_ids"]) != 1 for group in groups)
            or any(row["risk_candidates"] != sorted({
                match.family for match in results[str(row["candidate_id"])].matches
            }) for row in frame_records(selected))
        ):
            return False
        if original_commands is not None:
            if original_commands.keys() != eligible_ids or not selected["command"].is_unique:
                return False
            for identity, command in zip(selected["candidate_id"], selected["command"], strict=True):
                if original_commands.get(identity) != command:
                    return False
            for group in groups:
                representative = group["selected_ids"][0]
                if any(original_commands.get(member) != original_commands.get(representative)
                       for member in group["member_ids"]):
                    return False
    if settings.operation_catalog is not None:
        operation_records = TypeAdapter(dict[str, dict[str, JsonValue]]).validate_python(evidence["operation_admission"])
        unrelated = {identity for identity, reason in rejected.items() if reason == "unrelated_cli_operations"}
        if (
            set(operation_records) != set(members) | unrelated
            or {identity for identity, record in operation_records.items() if record.get("status") == "unrelated"} != unrelated
            or any(record.get("status") not in {"related", "unrelated", "unresolved"}
                   for record in operation_records.values())
        ):
            return False
    delivered = emitted
    if settings.shortlist is not None:
        delivered = TypeAdapter(list[str]).validate_python(evidence.get("shortlist"))
        missing = TypeAdapter(list[str]).validate_python(evidence.get("missing_source_context"))
        eligible = set(emitted) - set(missing)
        if (
            not set(missing) <= set(emitted) or len(missing) != len(set(missing))
            or (missing and not settings.shortlist.require_source_context)
            or len(delivered) != min(settings.shortlist.budget, len(eligible)) or not set(delivered) <= eligible
            or (settings.shortlist.frozen is not None and delivered != settings.shortlist.frozen.ranked_ids)
        ):
            return False
    return (
        evidence["revision"] == SIMILARITY_REVISION
        and evidence["eligible_before_selection"] == len(eligible_ids)
        and evidence["selected"] == len(selected) == len(delivered) == len(set(delivered))
        and len(emitted) == len(set(emitted))
        and len(members) == len(set(members))
        and not set(members) & rejected.keys()
        and set(members) | rejected.keys() == eligible_ids
        and set(delivered) == set(selected["candidate_id"])
        and all(
            1 <= len(group["selected_ids"]) <= settings.max_commands_per_similarity_group
            and set(group["selected_ids"]).issubset(group["member_ids"])
            for group in groups
        )
    )
