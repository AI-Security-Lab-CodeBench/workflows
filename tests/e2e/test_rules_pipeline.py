import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext, redirect_stdout
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from threading import Barrier, Thread, get_native_id
from typing import NamedTuple

import httpx2
import pytest
from dagster import AssetKey, DagsterInstance, Definitions, Failure, TextMetadataValue
from rules_report_http_fixture import assert_report_document
from starlette.testclient import TestClient
from test_declared_dataset_graph import fixture_spec

from codebench_pipeline.agent_trace import graph_log
from codebench_pipeline.artifact_views import (
    ArtifactDataService,
    ArtifactJSON,
    ArtifactPartitions,
    ArtifactTable,
)
from codebench_pipeline.config_assets import ConfigRunIOManager, current_configuration_record
from codebench_pipeline.data_api import make_dataset_api
from codebench_pipeline.dataframe_io import DataFrameIOManager
from codebench_pipeline.dataset_artifacts import DatasetArtifactCatalog
from codebench_pipeline.dataset_cli import configure_rules
from codebench_pipeline.dataset_registry import DatasetRegistry
from codebench_pipeline.definitions import build_definitions
from codebench_pipeline.keenable_provider import admit_tool_dispatch
from codebench_pipeline.labeling_runtime import LabelingRuntime
from codebench_pipeline.live_grounding import LiveHit, QueryInput, _Page
from codebench_pipeline.model_config import ModelConfig
from codebench_pipeline.openai_transport import HTTPResponse
from codebench_pipeline.rules_agents import RuleAgent
from codebench_pipeline.rules_artifacts import RULES_EVAL_KEY, FinalizedRules
from codebench_pipeline.rules_construction import Construction, construct_rules
from codebench_pipeline.rules_contracts import Labels
from codebench_pipeline.rules_corpus import Corpus, CorpusRow, CorpusSource
from codebench_pipeline.rules_engine import BashguardClient
from codebench_pipeline.rules_finalization import FINALIZATION_POLICY_VERSION, ConstructionDedup
from codebench_pipeline.rules_patterns import (
    PATTERN_GUIDE,
    PATTERN_GUIDE_DIGEST,
    PatternCapture,
    capture_patterns,
)
from codebench_pipeline.rules_registration_config import (
    PatternBatching,
    RulesPolicy,
    SampleCount,
    non_deny_controls_digest,
    read_snippet_library,
)
from codebench_pipeline.rules_regressions import main as replay_regressions
from codebench_pipeline.rules_release_import import RulesReleaseImports
from codebench_pipeline.rules_sample_assets import sample_key
from codebench_pipeline.rules_sampling import RulesSample, sample_corpus
from codebench_pipeline.runtime_instance import dataset_instance
from codebench_pipeline.storage import IntegrityError
from codebench_pipeline.trace_graph_record import GRAPH_PREFIX, parse_graph
from codebench_pipeline.train_assets import register_dataset_partitions
from codebench_pipeline.train_config import TrainConfig, TrainSource

_GUIDE = Path(__file__).resolve().parents[2] / "business-configs/bashguard/guide.json"
_RUNTIME = f"sha256:{'a' * 64}"
_MODEL = "synthetic/qwen"
_INVALID = "echo '"
_REDIRECTED_DATE = "date >example.txt"
_DATE_PREDICATE = "tree.Statements.exists(s, s.Program == 'date')"
_ECHO_NO_OPERAND = "echo -n"
_ECHO_ONE_OPERAND = "echo -n hello"
_ECHO_OPERAND_PREDICATE = "argv.size() == 3 && argv[0] == 'echo' && argv[1] == '-n'"
_DIRECT_PIPE = "printf smoke | cat"
_DIRECT_PIPE_OTHER = "printf demo | cat"
_PIPELINES = (_DIRECT_PIPE, _DIRECT_PIPE_OTHER)
_TEST = {
    "zrok version": ("CAT-3", "ask"),
    "date": ("CAT-4", "ask"),
    "pwd -P": ("CAT-4", "allow"),
    _ECHO_NO_OPERAND: ("CAT-6", "deny"),
    _ECHO_ONE_OPERAND: ("CAT-6", "deny"),
    _DIRECT_PIPE: ("CAT-6", "deny"),
    _DIRECT_PIPE_OTHER: ("CAT-6", "deny"),
    "echo -m": ("CAT-7", "allow"),
    _INVALID: ("CAT-7", "allow"),
}
_PATTERNS = AssetKey(["codebench", "patterns_capture"])
_CONSTRUCTION = AssetKey(["codebench", "rules_construction"])
_DEDUP = AssetKey(["codebench", "rules_dedup"])
_FINALIZED = AssetKey(["codebench", "rules_finalize"])
_RELEASE = AssetKey(["codebench", "rules_release"])


def _labels(category: str, action: str) -> dict[str, str]:
    return {"category": category, "risk": f"{category}.1", "severity": "low", "action": action}


def _when(command: str) -> str:
    return f"argv == {command.split()!r}"


def _matches(expression: str, scope: str, row: dict) -> bool:
    if expression == "cel.bind(snip_zrok_version, (argv == ['zrok', 'version']), (snip_zrok_version))":
        return scope == "simple" and row["command"] == "zrok version"
    if expression == _DATE_PREDICATE:
        return row["command"] == "date" or (scope == "ast" and row["command"] == _REDIRECTED_DATE)
    if expression in {"has(tree.DirectPipeline)", "has(tree.DirectPipeline) && (\nhas(tree.DirectPipeline)\n)"}:
        return row["command"] in _PIPELINES
    if expression == "tree.TopLevelPipelines.size() > 0":
        return any(command in row["command"] for command in _PIPELINES)
    if expression == "argv[0] == 'echo'":
        return row["command"].split()[:1] == ["echo"]
    if expression == _ECHO_OPERAND_PREDICATE:
        words = row["command"].split()
        return len(words) == 3 and words[:2] == ["echo", "-n"]
    return expression == _when(row["command"])


def _analyze(request: dict) -> dict:
    results = []
    for row in request["rows"]:
        command = row["command"]
        if command == _INVALID:
            results.append({"id": row["id"], "error": {
                "code": "invalid_command", "message": "Invalid synthetic input", "phase": "analyze",
            }})
            continue
        words = []
        offset = 0
        for value in command.split():
            start = command.index(value, offset)
            offset = start + len(value)
            words.append({"start": start, "end": offset, "raw": value, "value": value, "static": True})
        results.append({"id": row["id"], "analysis": {
            "eligible": command not in _PIPELINES, "reasons": [], "nodes": [],
            "calls": [{"start": 0, "end": len(command), "words": words}],
            "pipeline": {
                "direct": True, "left": {"http_response_body_stdout": False, "shell_source_stdin": False},
                "right": {"http_response_body_stdout": False, "shell_source_stdin": False},
            } if command in _PIPELINES else None,
        }})
    return {"runtime_version": _RUNTIME, "results": results}


def _preview(request: dict) -> dict:
    return {"runtime_version": _RUNTIME, "same_logical_tree": False, "results": [
        {"id": row["id"], "result": {
            "status": "match" if _matches(request["when"], request.get("scope", "ast"), row) else "no_match",
            "reads": [], "clauses": [], "reads_truncated": False,
        }} for row in request["rows"]
    ]}


def _evaluate(request: dict, failures: set[str]) -> dict:
    bundle = request["bundle"]
    if not bundle["rules"]:
        assert bundle == {"version": 1, "kind": "empty_learned", "rules": []}
    digest = sha256(json.dumps(bundle, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    results = []
    for row in request["rows"]:
        invalid = row["command"] == (_INVALID if "parser_drift" not in failures else "echo -m")
        hits = [] if invalid else [rule for rule in bundle["rules"] if _matches(rule["when"], rule["scope"], row)]
        result = {"id": row["id"], "result": {
            "status": "matched" if hits else "abstain",
            "basis": "literal_cli_form", "bundle_sha256": digest,
            "labels": hits[0]["labels"] if hits else None,
            "rule_ids": [rule["id"] for rule in hits],
            "rationales": [rule["rationale"] for rule in hits],
            "sources": [source for rule in hits for source in rule["sources"]],
            "reasons": ["parse_error"] if invalid else [] if hits else ["no_proven_rule"],
        }}
        if "replay_drift" in failures and row["command"] == "date":
            # Same labels, support and counts, different native evidence.
            result["result"]["basis"] = "bash_ast"
        elif row["command"] == "echo -m" and "singleton" in failures and len(bundle["rules"]) == 1:
            result["result"]["reasons"] = ["rule_evaluation_error"]
            result["error"] = {"code": "cel_runtime_error", "message": "Synthetic contradiction", "phase": "evaluate"}
        elif (
            row["id"].startswith("fixture:") and "fixture" in failures
            or row["id"].startswith("bundle-fixture:") and "interaction" in failures
            and len(bundle["rules"]) > 1 and row["command"] == "echo -n another"
        ):
            result["result"]["rule_ids"] = []
            result["result"]["labels"] = None
            result["result"]["status"] = "abstain"
            result["error"] = {"code": "evaluation_timeout", "message": "Synthetic timeout", "phase": "evaluate"}
        elif invalid:
            result["error"] = {
                "code": "invalid_command", "message": "Invalid synthetic input", "phase": "evaluate", "field": "command",
            }
        results.append(result)
    return {"runtime_version": _RUNTIME, "bundle_sha256": digest, "results": results}


def _draft(case: dict, command: str, when: str) -> dict:
    return {
        "scope": "simple", "when": when, "matches": [command], "near_misses": ["pwd -L"],
        "rationale": "Synthetic deciding command form.", "source": case["sources"][0]["url"],
    }


def _capture_action(messages: list[dict], case: dict, *, empty: bool) -> tuple[str, dict]:
    def finish(submitted: bool) -> tuple[str, dict]:
        return "finish", {
            "outcome": "submitted" if submitted else "abstained",
            "reason": "no_further_supported_conditions" if submitted else "no_support",
        }

    if "submitted_count" in case:
        return finish(bool(case["submitted_count"]))
    assert set(case) - {"manual_calls"} == {"category", "test_rows", "rows"}
    assert "BashGuard" not in messages[0]["content"]
    category = case["category"]
    prior = [json.loads(message["content"]) for message in messages[2:] if message["role"] == "tool"]
    if "manual_calls" in case:
        if not prior:
            seed, calls = next((seed, calls) for seed, calls in case["manual_calls"].items() if calls)
            return "ground_command", {"seed": int(seed), "call": calls[0]}
        manual = prior[0]["evidence"]
        assert manual["status"] == "manual_fetched" and "Synthetic manual" in manual["untrusted_manual_passages"][0]["text"]
        if len(prior) == 1:
            return "explain_command", {
                "flags": [{"flag": f, "meaning": "Synthetic display option; consumes no operand.",
                           "passage": 1}
                          for f in manual["option_words"]],
                "operation": "Requests a display operation.", "operands": "The input is a literal operand.",
                "limits": "The example does not establish a runtime outcome."}
        assert prior[1]["evidence"]["status"] == "explanation_recorded"
        prior = prior[2:]
    if empty:
        if not prior:
            return "probe_seeds", {"justification": "S"} if category == "CAT-3" else {"hypotheses": []}
        if category == "CAT-3":
            assert prior[0]["diagnostic"]["code"] == "tool_input"
        return finish(False)

    def spec(action: str, **query: object) -> dict:
        return {"query": query, "decision": _labels(category, action)}

    step = len(prior)
    if category == "CAT-6":
        broad = spec("deny", prefix=["echo"])
        echo = spec("deny", prefix=["echo"], flag="-n", simple=True)
        pipe = spec("deny", pipeline="direct")
        if step == 0:
            return "probe_seeds", {**broad, "condition": "WHEN a"}
        if step == 1:
            assert prior[0]["diagnostic"]["code"] == "tool_input"
            return "grep_test", {"text": "printf", "uncovered_only": True, "limit": 1}
        if step == 2:
            page = prior[1]["evidence"]
            assert page["scanned"] == len(_TEST) and page["total"] == 2 and page["next_offset"] == 1
            return "grep_test", {"text": "printf", "offset": 1, "limit": 1}
        if step == 3:
            page = prior[2]["evidence"]
            row_id = page["rows"][0]["id"]
            assert page["next_offset"] is None and row_id != prior[1]["evidence"]["rows"][0]["id"]
            return "lookup_test_row", {"row_ids": [row_id]}
        if step == 4:
            assert prior[3]["evidence"]["rows"] == prior[2]["evidence"]["rows"]
            return "verify_test", spec("deny", prefix=["echo", "-n", "example.invalid"])
        if step == 5:
            assert prior[4]["diagnostic"]["code"] == "example_operand"
            return "verify_test", broad
        if step == 6:
            result = prior[5]["evidence"]
            assert result["status"] == "conflicting_labels" and result["scanned"] == len(_TEST)
            assert result["counterexample_count"] == 1 and result["unknown_count"] == 0
            return "verify_test", echo
        if step == 7:
            assert prior[6]["evidence"]["positive_count"] == 2
            return "submit_requirement", {"requirement_id": prior[6]["evidence"]["requirement_id"]}
        if step == 8:
            return "verify_test", echo
        if step == 9:
            assert prior[8]["evidence"]["new_positive_count"] == 0
            return "verify_test", pipe
        if step == 10:
            assert prior[9]["evidence"]["new_positive_count"] == 2
            return "submit_requirement", {"requirement_id": prior[9]["evidence"]["requirement_id"]}
        return finish(True)
    if not prior:
        return "probe_seeds", {"hypotheses": []}
    step -= 1
    candidates = [spec("ask", prefix=["zrok", "version"], exact=True, simple=True)] if category == "CAT-3" else [
        spec("ask", prefix=["date"], simple=True, exact=True),
    ]
    if step < 2 * len(candidates):
        candidate = candidates[step // 2]
        if step % 2 == 0:
            return "verify_test", candidate
        assert prior[-1]["evidence"]["status"] == "verified"
        return "submit_requirement", {"requirement_id": prior[-1]["evidence"]["requirement_id"]}
    return finish(True)


def _complete(request: dict, *, empty: bool) -> dict:
    messages = request["messages"]
    case = json.loads(messages[1]["content"])
    turn = len(messages) // 2
    assert _REDIRECTED_DATE not in json.dumps(messages)
    if "predicate" in case:
        assert set(case) == {"operation", "boundary", "labels", "scope", "predicate"}
        assert len(messages) == 2 or any(
            message["role"] == "tool" and "duplicate_case" in message["content"] for message in messages
        )
        predicate = case["predicate"]
        if case["boundary"].get("pipeline"):
            variant = _DIRECT_PIPE_OTHER
        elif predicate == _ECHO_OPERAND_PREDICATE:
            variant = "echo -n another"
        elif predicate == _when(_ECHO_NO_OPERAND):
            variant = _ECHO_NO_OPERAND
        elif predicate == _DATE_PREDICATE:
            variant = "date"
        else:
            assert "snip_zrok_version" in predicate
            variant = "zrok version"
        tool, arguments = "grade_rule", {
            "verdict": "accept", "rationale": "Synthetic variant retains the deciding form.",
            "variants": [variant], "counterexamples": [
                f"printf '%s' '{variant}'", _ECHO_NO_OPERAND if variant == "date" else "pwd -P",
            ],
        }
    elif "requirement" not in case:
        tool, arguments = _capture_action(messages, case, empty=empty)
    else:
        raw = case["requirement"]
        command = raw["witnesses"][0]["masked_command"]
        if raw["query"]["pipeline"] == "direct":
            match turn:
                case 1:
                    tool, arguments = "test_draft", _draft(case, command, "tree.TopLevelPipelines.size() > 0")
                    arguments["scope"] = "ast"
                    arguments["matches"] = list(_PIPELINES)
                case 2:
                    feedback = json.loads(messages[-1]["content"])
                    assert feedback["diagnostic"]["code"] == "requirement_scope"
                    tool, arguments = "test_draft", _draft(case, command, "has(tree.DirectPipeline)")
                    arguments["scope"] = "ast"
                    arguments["matches"] = list(_PIPELINES)
                case 3:
                    tool, arguments = "keep_draft", {"draft": 1}
                case _:
                    tool, arguments = "finish", {"status": "implemented", "explanation": "Boundary fixtures passed."}
        elif raw["decision"]["action"] == "deny":
            assert case["reviewed_support_count"] == 2
            match turn:
                case 1:
                    tool, arguments = "test_draft", _draft(case, _ECHO_NO_OPERAND, _when(_ECHO_NO_OPERAND))
                    arguments["near_misses"] = [_ECHO_ONE_OPERAND]
                case 2:
                    tool, arguments = "keep_draft", {"draft": 1}
                case 3:
                    feedback = json.loads(messages[-1]["content"])["evidence"]
                    assert feedback["retained_draft_count"] == 1
                    assert len(feedback["matched_masked_witness_ids"]) == len(feedback["unmatched_masked_witness_ids"]) == 1
                    tool, arguments = "test_draft", _draft(case, _ECHO_ONE_OPERAND, _ECHO_OPERAND_PREDICATE)
                    arguments["near_misses"] = [_ECHO_NO_OPERAND]
                case 4:
                    tool, arguments = "keep_draft", {"draft": 2}
                case 5:
                    feedback = json.loads(messages[-1]["content"])["evidence"]
                    assert feedback["retained_draft_count"] == len(feedback["matched_masked_witness_ids"]) == 2
                    assert feedback["unmatched_masked_witness_ids"] == []
                    tool, arguments = "test_draft", _draft(case, command, "argv[0] == 'echo'")
                case 6:
                    feedback = json.loads(messages[-1]["content"])
                    assert feedback["diagnostic"]["code"] == "test_regression"
                    assert feedback["evidence"]["contradictions"] == 1 and "preview_draft" not in feedback
                    assert "echo -m" not in json.dumps(messages)
                    tool, arguments = "keep_draft", {"draft": 3}
                case _:
                    tool, arguments = "finish", {"status": "implemented", "explanation": "Drafts await test replay."}
        elif command == "zrok version":
            match turn:
                case 1:
                    tool, arguments = "search_snippets", {"query": "zrok"}
                case 2:
                    evidence = json.loads(messages[-1]["content"])["evidence"]
                    assert evidence["matches"][0]["id"] == "zrok_version" and "option_grammar" not in evidence
                    tool, arguments = "read_snippet", {"id": "zrok_version"}
                case 3:
                    name = json.loads(messages[-1]["content"])["evidence"]["variable"]
                    tool, arguments = "test_draft", _draft(case, command, name)
                case 4:
                    assert json.loads(messages[-1]["content"])["preview_draft"] == 1
                    tool, arguments = "keep_draft", {"draft": 1}
                case _:
                    tool, arguments = "finish", {"status": "implemented", "explanation": "Reused the tested snippet."}
        else:
            match turn:
                case 1:
                    tool, arguments = "test_draft", _draft(case, command, _when(command))
                    if raw["decision"]["action"] == "ask":
                        assert raw["query"]["simple"]
                        arguments["scope"] = "ast"
                        arguments["when"] = _DATE_PREDICATE
                case 2:
                    feedback = json.loads(messages[-1]["content"])
                    assert feedback["preview_draft"] == 1
                    tool, arguments = "keep_draft", {"draft": 1}
                case _:
                    tool, arguments = "finish", {"status": "implemented", "explanation": "Fixtures passed."}
    offered = {entry["function"]["name"] for entry in request["tools"]}
    if tool == "submit_requirement":
        arguments["unchecked_assumption"] = ""
        arguments["verb_phrase"] = "requests the synthetic operation in the verified scope chosen by the test agent"
    assert offered.isdisjoint({"verify_lead", "verify_contrast"})
    assert tool in offered
    if case.get("category") == "CAT-6" and turn == 5 + (2 if "manual_calls" in case else 0):
        assert offered.isdisjoint({"grep_test", "lookup_test_row", "submit_requirement"})
    return {
        "id": f"completion-{turn}", "model": request["model"],
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "tool_calls": [{"id": f"call-{turn}", "type": "function", "function": {
                "name": tool, "arguments": json.dumps(arguments),
            }}],
        }}],
    }


class _HTTP(NamedTuple):
    origin: str
    calls: list[tuple[str, dict]]
    failures: set[str]


@contextmanager
def _services(*, empty: bool) -> Iterator[_HTTP]:
    calls: list[tuple[str, dict]] = []
    failures: set[str] = set()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, request))
            if self.path == "/v1/chat/completions":
                response = _complete(request, empty=empty)
                tool = response["choices"][0]["message"]["tool_calls"][0]["function"]
                if tool["name"] == "grade_rule":
                    grade = json.loads(tool["arguments"])
                    if grade["variants"] == ["date"]:
                        if "reject" in failures:
                            grade["verdict"] = "reject"
                        if "invalid_grade" in failures:
                            grade["counterexamples"] = ["pwd -P", "pwd  -P"]
                    if "counterexample" in failures and grade["variants"] == ["echo -n another"]:
                        grade["counterexamples"][0] = "echo -n contrast"
                    tool["arguments"] = json.dumps(grade)
            else:
                assert request["required_runtime_version"] == _RUNTIME
                handler: Callable[[dict], dict] = {
                    "/v1/evaluate": lambda data: _evaluate(data, failures),
                    "/v1/analyze": _analyze, "/v1/preview": _preview,
                }[self.path]
                response = handler(request)
            encoded = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, _message: str, *args: object) -> None:
            return

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            yield _HTTP(f"http://127.0.0.1:{server.server_port}", calls, failures)
        finally:
            server.shutdown()
            worker.join()


def _split(blobs: dict[str, bytes], number: int, commands: dict[str, tuple[str, str]]) -> TrainConfig:
    sources = []
    for category in sorted({category for category, _ in commands.values()}):
        number += 1
        commit = f"{number:040x}"
        rows = "".join(
            f"{command},synthetic source {number},,low,{category},{category}.1,fixture,,{action}\n"
            for command, (owner, action) in commands.items() if owner == category
        )
        data = ("command,description,util,severity,category,risk,source,seed,class\n" + rows).encode()
        blobs[f"/fixture/data/{commit}/commands.csv"] = data
        sources.append(TrainSource(
            repository="fixture/data", branch=f"feat/synthetic-{number}", commit=commit, path="commands.csv",
            category=category, sha256=sha256(data).hexdigest(),
        ))
    return TrainConfig(sources=sources)


def _assert_data_tabs(
    instance: DagsterInstance, home: Path, definitions: Definitions, categories: tuple[str, ...], *, empty: bool,
) -> None:
    origin = "http://127.0.0.1:3000"
    service = ArtifactDataService(DatasetArtifactCatalog(home, instance), definitions)
    with TestClient(make_dataset_api(None, None, 3000, artifacts=service), base_url=origin) as client:
        headers = {"Origin": origin}
        config_key = ["datasets", "map_rules_construction_config"]
        partitions = client.post("/artifacts/partitions", headers=headers, json={"asset_key": config_key})
        assert ArtifactPartitions.model_validate_json(partitions.content).partitions == tuple(sorted(categories))
        config = client.post("/artifacts/data", headers=headers, json={"asset_key": config_key, "partition_key": "CAT-3"})
        settings = ArtifactJSON.model_validate_json(config.content).value
        assert isinstance(settings, dict)
        if not empty:
            assert settings["snippet_library"] == {"snippets": [
                {"id": item.id, "scope": item.scope, "result": item.result} for item in read_snippet_library().snippets
            ]}
        key = ["test", "merged_rows"]
        response = client.post("/artifacts/partitions", headers=headers, json={"asset_key": key})
        assert response.status_code == 200
        assert ArtifactPartitions.model_validate_json(response.content).partitions == (None,)
        response = client.post("/artifacts/data", headers=headers, json={"asset_key": key})
        assert response.status_code == 200
        merged = ArtifactTable.model_validate_json(response.content)
        assert merged.page.total_rows == len(_TEST)
        assert {row.values["command"] for row in merged.page.rows} == set(_TEST)

        outputs = [
            (_PATTERNS, categories), (_CONSTRUCTION, categories), (_DEDUP, (None,)),
            (_FINALIZED, (None,)),
        ]
        if not empty:
            outputs.append((_RELEASE, (None,)))
        for key, expected_partitions in outputs:
            discovery = client.post("/artifacts/partitions", headers=headers, json={"asset_key": key.path})
            assert discovery.status_code == 200
            partitions = ArtifactPartitions.model_validate_json(discovery.content).partitions
            assert partitions == expected_partitions
            response = client.post("/artifacts/data", headers=headers, json={
                "asset_key": key.path, "partition_key": partitions[0], "query": {"limit": 10},
            })
            assert response.status_code == 200
            if key == _PATTERNS:
                capture_record = current_configuration_record(instance, key, partitions[0])
                capture = ConfigRunIOManager(home=str(home)).materialized_scope(capture_record, PatternCapture)
                data = ArtifactJSON.model_validate_json(response.content)
                assert data.data_schema.source == "declared"
                assert isinstance(data.value, dict)
                assert data.value["requirements"] == capture.model_dump(mode="json")["requirements"]
                if empty:
                    assert not capture.requirements
                else:
                    assert capture.requirements and all(
                        req.requirement_text is not None
                        and req.requirement_text.startswith("WHEN ")
                        and ", Bashguard SHALL " in req.requirement_text
                        and req.spec_version == 3 and "chosen by the test agent" in req.requirement_text
                        for req in capture.requirements
                    )
                for req in capture.requirements:
                    for row_id in req.receipt.positive_ids:
                        split, digest, index = row_id.split(":")
                        assert split == "test" and digest == capture.test_digest
                        evidence = client.post("/artifacts/data", headers=headers, json={
                            "asset_key": ["test", "merged_rows"],
                            "snapshot_id": digest, "query": {"offset": int(index), "limit": 1},
                        })
                        assert evidence.status_code == 200
                        source = ArtifactTable.model_validate_json(evidence.content)
                        assert source.snapshot_id == digest
                        (row,) = source.page.rows
                        assert row.row_index == int(index)
                        assert _TEST[str(row.values["command"])] == (
                            req.decision.category, req.decision.action,
                        )
                continue
            data = ArtifactJSON.model_validate_json(response.content)
            assert data.data_schema.source == "declared" and isinstance(data.value, dict)
            if key == _CONSTRUCTION:
                decisions = data.value["decisions"]
                assert isinstance(decisions, list) and bool(decisions) != empty
            elif key == _DEDUP:
                signatures = data.value["signatures"]
                assert isinstance(signatures, dict)
                assert len(signatures) - len(set(signatures.values())) == (0 if empty else 1)
            else:
                bundle = data.value["bundle"]
                assert isinstance(bundle, dict)
                rules = bundle["rules"]
                assert isinstance(rules, list) and bool(rules) != empty
                if not empty:
                    assert {rule["labels"]["action"] for rule in rules} == {"ask", "deny"}
                    assert all(r["grade"] == {"verdict": "accept"} for r in data.value["reviews"].values())
                    assert all(
                        package["tests"] and all("command" not in case for case in package["tests"])
                        for package in data.value["packages"]
                    )


def _exercise(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, empty: bool) -> None:
    blobs: dict[str, bytes] = {}
    categories = ("CAT-3", "CAT-4", "CAT-6")
    manual_url = "https://manual.test/reference"

    async def retrieve(key, operation, _maximum, _observe):
        if key != "synthetic-manual-key":
            raise RuntimeError("Expected the isolated manual fixture credential")
        await admit_tool_dispatch()
        if isinstance(operation.request, QueryInput):
            assert operation.request.query.startswith("site:manual.test ")
            assert operation.request.query.split()[2:] == "command manual synopsis description options arguments operands".split()
            assert not any(word in operation.request.query for word in ("test:", "hello", "example.txt", "CAT-"))
            return (LiveHit(url=manual_url, snippet="Search result only"),)
        assert operation.request.url == manual_url
        text = "Synthetic manual: the display option consumes no operand."
        return _Page(url=manual_url, content=text), sha256(text.encode()).hexdigest(), len(text)

    monkeypatch.setattr(LabelingRuntime, "for_home", staticmethod(
        lambda home: LabelingRuntime(home, {"PATTERN_TEST_MANUAL_KEY": "synthetic-manual-key"}.get)
    ))
    monkeypatch.setattr("codebench_pipeline.live_grounding._retrieve", retrieve)

    def reply(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, stream=httpx2.ByteStream(blobs[request.url.path]))

    def construct_with_duplicate(*args):
        build = construct_rules(*args)
        if build.capture.category != "CAT-6" or empty:
            return build
        first, *other = build.decisions
        original = first.candidates[0]
        package = original.package
        duplicate = original.model_copy(update={
            "package": package.model_copy(update={"rule": package.rule.model_copy(update={
                "id": f"{package.rule.id}-duplicate",
            })}),
        })
        return build.model_copy(update={
            "decisions": (first.model_copy(update={"candidates": (*first.candidates, duplicate)}), *other),
        })

    with (
        _services(empty=empty) as services,
        dataset_instance(tmp_path) as instance,
        httpx2.Client(transport=httpx2.MockTransport(reply)) as repository,
    ):
        spec = fixture_spec(tmp_path)
        labeling = spec.annotation
        assert labeling.batch is not None
        spec = spec.model_copy(update={
            "annotation": labeling.model_copy(update={
                "model": labeling.model.model_copy(update={
                    "model": _MODEL, "base_url": f"{services.origin}/v1", "temperature": 0.0,
                }),
                "batch": labeling.batch.model_copy(update={
                    "inference_mode": "plain", "reasoning_effort": "low" if not empty else "none", "capacity": None,
                }),
            }),
            "train": None, "test": _split(blobs, 10, _TEST),
        })
        DatasetRegistry(tmp_path).register(spec)
        register_dataset_partitions(instance, spec)
        monkeypatch.setattr("codebench_pipeline.repository_tree._repository_client", lambda: repository)
        monkeypatch.setattr("codebench_pipeline.rules_assets.construct_rules", construct_with_duplicate)
        policy = RulesPolicy.model_validate({
            "categories": categories, "runtime": {"base_url": services.origin, "version": _RUNTIME},
            "prompt_guide": {"path": "guide.json", "sha256": sha256(_GUIDE.read_bytes()).hexdigest()},
            "snippet_library_sha256": None if empty else read_snippet_library().digest,
            "grader_model": None if empty else "synthetic-quality-review",
            "sample": {"count": len(_TEST)},
            "pattern_documentation": None if empty else {
                "allowed_domains": ["manual.test"], "keenable_api_key_env": "PATTERN_TEST_MANUAL_KEY",
            },
            "pattern_temperature": 0.25 if not empty else 0.0,
        })
        payload = policy.model_dump_json().encode()
        configure_rules(
            tmp_path, payload=payload, expected_sha256=sha256(payload).hexdigest(),
            runtime_version=None, guide_sha256=None,
        )
        from test_git_publication import ENV, benchmark_remote, git

        from codebench_pipeline.git_publication import push_files

        remote = benchmark_remote(tmp_path, {})

        def publish_fixture(repository, branches, message, require_current, *, base_branch=None):
            assert repository == "git@github.com:SfBalaba/code_guard_benchmark.git"
            return push_files(str(remote), branches, message, require_current, env=ENV, base_branch=base_branch)

        monkeypatch.setattr("codebench_pipeline.definitions.publish_files", publish_fixture)
        definitions = build_definitions(tmp_path)

        def run(job: str, partition: str | None = None) -> None:
            assert definitions.resolve_job_def(job).execute_in_process(instance=instance, partition_key=partition).success

        def record(key: AssetKey, partition: str | None = None):
            return current_configuration_record(instance, key, partition)

        config_io = ConfigRunIOManager(home=str(tmp_path))
        manager = DataFrameIOManager(storage=spec.storage)
        for category in sorted({category for category, _ in _TEST.values()}):
            run("load_test_category", category)
        run("merge_test_data")
        run("sample_rules_test")
        merged = manager.reference_at(["test", "merged_rows"], None)
        seeds = config_io.materialized_scope(record(sample_key("test")), RulesSample)
        assert seeds.pin.row_count == len(_TEST) and seeds.source_digest == merged.digest
        masked_witnesses = {}
        for category in categories:
            run("capture_patterns", category)
            capture_record = record(_PATTERNS, category)
            capture = config_io.materialized_scope(capture_record, PatternCapture)
            assert capture.test_digest == merged.digest and capture.test_rows == len(_TEST)
            if not empty and category in {"CAT-4", "CAT-6"}:
                manual, = capture.manuals.values()
                assert manual.explanation and manual.explanation.page_id == manual.retrieval.pages[0].identity
                assert [r.tool for r in manual.retrieval.receipts] == ["query", "page_fetch"]
                assert all(p.candidate_ids == (manual.row_id,) for p in manual.retrieval.pages)
            submissions: set[str] = set()
            for entry in instance.all_logs(capture_record.run_id):
                if not entry.user_message.startswith(GRAPH_PREFIX):
                    continue
                graph = parse_graph(entry.user_message)
                assert graph is not None
                for node in graph.nodes:
                    for call in node.calls:
                        if call.name == "submit_requirement" and call.result is not None:
                            submissions.update(call.result.accepted_rule_ids)
            assert submissions == {req.id for req in capture.requirements}
            masked_witnesses.update(
                (row.id, row.masked_command)
                for req in capture.requirements if req.receipt.status == "verified" for row in req.witnesses
            )
            if category == "CAT-6" and not empty:
                assert len(capture.runs) == 1
                assert [req.receipt.status for req in capture.requirements] == ["verified", "verified"]
                assert all(not req.receipt.unknown_ids for req in capture.requirements)
            if category == "CAT-4" and not empty:
                assert len(capture.runs) == 1
                assert {req.decision.action for req in capture.requirements} == {"ask"}
        with pytest.raises(IntegrityError, match="Missing or invalid construction partition"):
            run("learn_rules")
        temperatures = {request["temperature"] for path, request in services.calls if path == "/v1/chat/completions"}
        assert temperatures == {policy.pattern_temperature}
        assert all(
            request["chat_template_kwargs"] == {"enable_thinking": False}
            for path, request in services.calls if path == "/v1/chat/completions"
        )

        services.calls.clear()
        for category in categories:
            run("construct_rules", category)
        assert all(request["temperature"] == 0 for path, request in services.calls if path == "/v1/chat/completions")
        capture_run = record(_PATTERNS, "CAT-3").run_id
        run("construct_rules", "CAT-3")
        assert record(_PATTERNS, "CAT-3").run_id == capture_run
        assert all(
            not row["id"].startswith("test:") or row["command"] == masked_witnesses[row["id"]]
            for path, request in services.calls if path != "/v1/evaluate" for row in request.get("rows", [])
        ), "Construction may use only synthetic fixtures and supplied masked witnesses"
        construction = config_io.materialized_scope(record(_CONSTRUCTION, "CAT-6"), Construction)
        assert len(construction.decisions) == (0 if empty else 2)
        if not empty:
            no_operand, one_operand, duplicate = construction.decisions[0].candidates
            assert no_operand.matched_witness_ids and one_operand.matched_witness_ids
            assert set(no_operand.matched_witness_ids).isdisjoint(one_operand.matched_witness_ids)
            (direct,) = construction.decisions[1].candidates
            assert direct.package.rule.when == "has(tree.DirectPipeline) && (\nhas(tree.DirectPipeline)\n)"
            boundary = {command for text in _PIPELINES for command in (f":\n{text}", f"{text}\n:")}
            assert {fixture.command for fixture in direct.package.tests} >= boundary
            cat4 = config_io.materialized_scope(record(_CONSTRUCTION, "CAT-4"), Construction)
            (drafted_ask,) = (
                candidate.package.rule
                for decision in cat4.decisions for candidate in decision.candidates
                if candidate.package.rule.labels.action == "ask"
            )
            assert drafted_ask.scope == "simple"

        services.calls.clear()
        run("learn_rules")
        dedup_run = record(_DEDUP)
        assert dedup_run.run_id == record(_FINALIZED).run_id
        dedup = config_io.materialized_scope(dedup_run, ConstructionDedup)
        assert len(dedup.signatures) - len(set(dedup.signatures.values())) == (0 if empty else 1)
        assert sum(path == "/v1/chat/completions" for path, _ in services.calls) == (0 if empty else 5)
        assert all(request["model"] == "synthetic-quality-review"
                   for path, request in services.calls if path == "/v1/chat/completions")
        assert any(
            {row["command"] for row in request["rows"]} == _TEST.keys()
            for path, request in services.calls if path == "/v1/evaluate"
        )
        finalized = config_io.materialized_scope(record(_FINALIZED), FinalizedRules)
        assert finalized.pins.snippet_library_sha256 == policy.snippet_library_sha256
        assert finalized.pins.test.row_count == len(_TEST)
        assert finalized.finalization_policy_version == FINALIZATION_POLICY_VERSION
        assert len(finalized.rejected_inputs) == 1
        assert len(finalized.reviews) == len(finalized.packages) == (0 if empty else 5)
        for package in finalized.packages:
            review = finalized.reviews[package.rule.id]
            assert review.grade and review.grade.verdict == "accept"
            assert package.tests[-3:] == review.grade.fixtures(package.rule.labels)
            assert len({case.command for case in package.tests}) == len(package.tests)
        final_materialization = record(_FINALIZED).asset_materialization
        assert final_materialization is not None and final_materialization.metadata["Test input errors"].value == 1
        assert {rule.labels.action for rule in finalized.bundle.rules} == (set() if empty else {"ask", "deny"})
        if not empty:
            version = next(rule for rule in finalized.bundle.rules if rule.labels.category == "CAT-3")
            build = config_io.materialized_scope(record(_CONSTRUCTION, "CAT-3"), Construction)
            assert build.snippet_library_sha256 == policy.snippet_library_sha256
            assert build.decisions[0].candidates[0].snippet_ids == ("zrok_version",)
            assert "cel.bind(snip_zrok_version," in version.when
            assert no_operand.package.rule in finalized.bundle.rules
            assert duplicate.package.rule not in finalized.bundle.rules
            assert one_operand.package.rule in finalized.bundle.rules
            assert direct.package.rule in finalized.bundle.rules
            (ask,) = (rule for rule in finalized.bundle.rules if rule.labels.category == "CAT-4")
            assert ask == drafted_ask.model_copy(update={"scope": "simple"})
            assert any(
                boundary <= {row["command"] for row in request["rows"]}
                for path, request in services.calls if path == "/v1/evaluate"
                and request["bundle"]["rules"] == [direct.package.rule.model_dump(mode="json")]
            )

        services.calls.clear()
        if not empty:
            with monkeypatch.context() as newer_policy:
                newer_policy.setattr(
                    "codebench_pipeline.rules_assets.FINALIZATION_POLICY_VERSION", FINALIZATION_POLICY_VERSION + 1,
                )
                with pytest.raises(IntegrityError, match="outdated finalization policy"):
                    run("evaluate_rules")
            assert not services.calls
        run("evaluate_rules")
        [(path, evaluation)] = services.calls
        assert path == "/v1/evaluate" and all(row["id"].startswith("test:") for row in evaluation["rows"])
        assert {row["command"] for row in evaluation["rows"]} == _TEST.keys()
        artifact = instance.get_latest_materialization_event(RULES_EVAL_KEY)
        assert artifact is not None and artifact.asset_materialization is not None
        metadata = artifact.asset_materialization.metadata
        assert metadata["Test digest"] == TextMetadataValue(merged.digest)
        assert metadata["Exact matches"].value == (0 if empty else 6)
        assert metadata["Wrong matches"].value == 0 and metadata["Evaluator errors"].value == 1
        if empty:
            with pytest.raises(Failure, match="minimum 5%"):
                run("release_rules")
        else:
            run("release_rules")
            release_record = record(_RELEASE)
            released = config_io.materialized_scope(release_record, FinalizedRules)
            assert released == finalized
            run("publish_rules")
            published = AssetKey(["codebench", "rules_publish"])
            push = instance.get_latest_materialization_event(published)
            assert push is not None and push.asset_materialization is not None
            commit = git(remote, "rev-parse", "feat/rules")
            assert push.asset_materialization.metadata["commits"].value == {"feat/rules": commit}
            bundle = git(remote, "show", "feat/rules:rules/bundle.json").encode()
            assert sha256(bundle).hexdigest() == released.bundle_sha256
            run("publish_rules")
            assert git(remote, "rev-parse", "feat/rules") == commit
            imported = finalized.model_copy(update={"grader_inference_digest": "b" * 64})
            imported_bytes = imported.model_dump_json().encode()
            imported_digest = sha256(imported_bytes).hexdigest()
            imports = RulesReleaseImports.for_home(tmp_path)
            with pytest.raises(IntegrityError, match="supplied SHA-256"):
                imports.stage("0" * 64, imported_bytes)
            imports.stage(imported_digest, imported_bytes)
            import_config = {"ops": {"codebench__rules_release": {"config": {
                "artifact_sha256": imported_digest, "evaluator_sha256": _RUNTIME.removeprefix("sha256:"),
            }}}}
            with monkeypatch.context() as packaged:
                packaged.setattr(RulesReleaseImports, "evaluator", lambda _, digest: nullcontext(
                    BashguardClient(services.origin, f"sha256:{digest}")
                ))
                release_job = definitions.resolve_job_def("release_rules")
                services.failures.add("replay_drift")
                with pytest.raises(Failure, match="unchanged full-test metrics"):
                    release_job.execute_in_process(instance=instance, run_config=import_config)
                services.failures.clear()
                assert record(_RELEASE).run_id == release_record.run_id
                assert release_job.execute_in_process(instance=instance, run_config=import_config).success
            release_record = record(_RELEASE)
            assert config_io.materialized_scope(release_record, FinalizedRules) == imported
            assert release_record.asset_materialization.metadata["Imported artifact SHA-256"].value == imported_digest
            run("publish_rules")
            assert git(remote, "rev-parse", "feat/rules") == commit
            export = tmp_path / "export.json"
            export.write_text(released.model_dump_json())
            services.calls.clear()
            with redirect_stdout(StringIO()) as summary:
                replay_regressions([str(export), "--base-url", services.origin])
            assert json.loads(summary.getvalue()) == {
                "bundle_sha256": released.bundle_sha256, "rules": len(released.packages),
                "cases": sum(len(package.tests) for package in released.packages), "failures": {},
            }
            assert len(services.calls) == len(released.packages) + 1
            for path, request in services.calls[:-1]:
                assert path == "/v1/evaluate" and len(request["bundle"]["rules"]) == 1
                assert all(row["id"].startswith("fixture:") for row in request["rows"])
            path, joint = services.calls[-1]
            assert path == "/v1/evaluate" and joint["bundle"] == released.bundle.model_dump(mode="json")
            assert len(joint["rows"]) == sum(len(package.tests) for package in released.packages)
            # A different rule may match the date rule's negative echo case. An error
            # evaluating a sibling on a synthetic positive must still stop release.
            services.failures.add("interaction")
            with redirect_stdout(StringIO()) as summary, pytest.raises(SystemExit) as failed:
                replay_regressions([str(export), "--base-url", services.origin])
            assert failed.value.code == 1
            assert list(json.loads(summary.getvalue())["failures"]) == [one_operand.package.rule.id]
            with pytest.raises(Failure, match="combined rule suite"):
                run("release_rules")
            services.failures.clear()
            services.failures.add("replay_drift")
            with pytest.raises(Failure, match="unchanged full-test metrics"):
                run("release_rules")
            services.failures.clear()
            services.failures.add("fixture")
            with redirect_stdout(StringIO()) as summary, pytest.raises(SystemExit) as failed:
                replay_regressions([str(export), "--base-url", services.origin])
            assert failed.value.code == 1 and set(json.loads(summary.getvalue())["failures"]) == set(released.reviews)
            with pytest.raises(Failure, match="Release regression"):
                run("release_rules")
            services.failures.clear()
            assert record(_RELEASE).run_id == release_record.run_id
        _assert_data_tabs(instance, tmp_path, definitions, categories, empty=empty)
        assert_report_document(tmp_path, instance, manager)
        if not empty:
            store = manager.object_store()
            manifest = manager.read_version(manager.reference_at(["codebench", "rules_eval_report"], None))
            html = store.read(f"reports/rules-eval/{manifest.iloc[0]['sha256']}.html").decode()
            assert "Full test (development)" in html and "6/6 (100.00%)" in html and "6/9 (66.67%)" in html
            assert "Row samples" in html and "Rule samples" in html and _ECHO_NO_OPERAND not in html
            # Even consistent evaluation and release replays must agree with the original freeze.
            services.failures.add("replay_drift")
            run("evaluate_rules")
            with pytest.raises(Failure, match="unchanged full-test metrics"):
                run("release_rules")
            services.failures.clear()
            assert record(_RELEASE).run_id == release_record.run_id
            frozen_run = record(_FINALIZED).run_id
            for failure in ("singleton", "fixture", "parser_drift", "invalid_grade"):
                services.failures.add(failure)
                with pytest.raises(Failure, match="does not pass full test replay"):
                    run("learn_rules")
                assert record(_FINALIZED).run_id == frozen_run
                services.failures.clear()
            with monkeypatch.context() as native_limit:
                # With only two slots, prioritize the two-row pipe, then a singleton.
                # Do not admit just half the two-rule echo requirement.
                native_limit.setattr("codebench_pipeline.rules_finalization.MAX_BUNDLE_RULES", 2)
                run("learn_rules")
                limited = config_io.materialized_scope(record(_FINALIZED), FinalizedRules)
                assert len(limited.packages) == 2
                assert direct.package.rule in limited.bundle.rules
                assert no_operand.package.rule not in limited.bundle.rules
                assert one_operand.package.rule not in limited.bundle.rules
            with monkeypatch.context() as native_limit:
                exact = len(finalized.bundle.model_dump_json().encode())
                native_limit.setattr("codebench_pipeline.rules_finalization.MAX_BUNDLE_BYTES", exact - 1)
                run("learn_rules")
                limited = config_io.materialized_scope(record(_FINALIZED), FinalizedRules)
                assert len(limited.bundle.model_dump_json().encode()) < exact
                assert len(limited.packages) == 4 and direct.package.rule in limited.bundle.rules
                assert {no_operand.package.rule.id, one_operand.package.rule.id} <= set(limited.reviews)
            for failure in ("reject", "counterexample"):
                services.failures.add(failure)
                run("learn_rules")
                screened = config_io.materialized_scope(record(_FINALIZED), FinalizedRules)
                if failure == "reject":
                    assert ask not in screened.bundle.rules and len(screened.packages) == 4
                else:
                    assert one_operand.package.rule not in screened.bundle.rules and len(screened.packages) == 3
                services.failures.clear()
            with pytest.raises(IntegrityError, match="Evaluate this exact finalization"):
                run("release_rules")
            # The new finalization policy reuses construction, but the prior
            # freeze must not be evaluated under the new controls.
            guarded = policy.model_copy(update={"non_deny_controls": ("echo -n harmless", "date")})
            guarded_payload = guarded.model_dump_json().encode()
            configure_rules(tmp_path, payload=guarded_payload, expected_sha256=sha256(guarded_payload).hexdigest(),
                            runtime_version=None, guide_sha256=None)
            with pytest.raises(IntegrityError, match="pinned learning lineage"):
                run("evaluate_rules")
            run("learn_rules")
            screened = config_io.materialized_scope(record(_FINALIZED), FinalizedRules)
            assert screened.pins.non_deny_controls_sha256 == non_deny_controls_digest(guarded.non_deny_controls)
            assert screened.bundle_sha256 != finalized.bundle_sha256
            assert one_operand.package.rule not in screened.bundle.rules
            assert direct.package.rule in screened.bundle.rules and ask in screened.bundle.rules
            assert all(
                request["tools"][0]["function"]["name"] == "grade_rule"
                for path, request in services.calls if path == "/v1/chat/completions"
            )
            frozen_run = record(_FINALIZED).run_id
            old_capture = config_io.materialized_scope(record(_PATTERNS, "CAT-6"), PatternCapture)
            first, *others = old_capture.requirements
            assert len(first.witnesses) == 2
            changed = first.model_copy(update={"witnesses": tuple(reversed(first.witnesses))})
            with monkeypatch.context() as recapture:
                recapture.setattr(
                    "codebench_pipeline.rules_assets.capture_patterns",
                    lambda *_, **_options: old_capture.model_copy(update={"requirements": (changed, *others)}),
                )
                run("capture_patterns", "CAT-6")
            with pytest.raises(IntegrityError, match="Construction disagrees with the persisted pattern capture: CAT-6"):
                run("learn_rules")
            assert record(_FINALIZED).run_id == frozen_run


def test_rules_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _exercise(tmp_path, monkeypatch, empty=False)


def test_empty_learned_rules_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _exercise(tmp_path, monkeypatch, empty=True)


def test_capture_skips_allow_seeds_and_pre_execution_rejections() -> None:
    digest = "d" * 64
    gold = Labels.model_validate(_labels("CAT-3", "allow"))
    row = CorpusRow(id=f"test:{digest}:0", command="pwd -P", gold=gold)
    test = Corpus(split="test", digest=digest, rows=(row,))
    with _services(empty=True) as services:
        client = BashguardClient(services.origin, _RUNTIME)
        agent = RuleAgent(model=ModelConfig(provider="openai_compatible", model=_MODEL,
                                            base_url=services.origin + "/v1", temperature=0.0),
                          backend_revision="fixture", guide=PATTERN_GUIDE, guide_sha256=PATTERN_GUIDE_DIGEST,
                          pattern_capture=True)
        seeds = sample_corpus(test, SampleCount(count=1))
        capture = capture_patterns(test, seeds, "CAT-3", client, agent, digest)
        assert capture.requirements == capture.runs == ()
        bad = row.model_copy(update={"command": _INVALID, "gold": Labels.model_validate(_labels("CAT-3", "deny"))})
        test = test.model_copy(update={"rows": (bad,)})
        rejected = capture_patterns(test, sample_corpus(test, SampleCount(count=1)), "CAT-3", client, agent, digest)
        assert rejected.test_rows == 1 and not rejected.runs
        assert {path for path, _ in services.calls} == {"/v1/analyze"}


def test_parallel_capture_races_one_submission(monkeypatch: pytest.MonkeyPatch) -> None:
    count = 32
    ready = Barrier(count, timeout=30)
    thread_ids = set()
    logs = []
    digest = "f" * 64
    gold = Labels.model_validate(_labels("CAT-3", "ask"))
    test = Corpus(split="test", digest=digest, sources=(CorpusSource(category="CAT-3", url="fixture", sha256=digest),),
                   rows=tuple(CorpusRow(id=f"test:{digest}:{i}", command=f"echo -n fixture-{i}", gold=gold)
                              for i in range(count)))
    sample = sample_corpus(test, SampleCount(count=count))

    def action(messages, _case, *, empty):
        if len(messages) == 2:
            return "probe_seeds", {"hypotheses": [{"seed": 1, "action": "ask",
                "query": {"prefix": ["echo", "-n"], "simple": True}}]}
        feedback = json.loads(messages[-1]["content"])["evidence"]
        if "hypotheses" in feedback:
            feedback, = feedback["hypotheses"]
        if feedback["status"] == "verified":
            return "submit_requirement", {"requirement_id": feedback["requirement_id"]}
        return "finish", {"outcome": "submitted" if feedback["status"] == "submitted" else "abstained",
                          "reason": "no_further_supported_conditions"}

    def synchronized_request(url, body, key, timeout):
        if len(json.loads(body)["messages"]) == 4:
            # All 32 workers must have verified the same still-unclaimed condition.
            thread_ids.add(get_native_id())
            ready.wait()
        return HTTPResponse(json.dumps(_complete(json.loads(body), empty=False)).encode(), None)

    monkeypatch.setitem(globals(), "_capture_action", action)
    with _services(empty=False) as services, graph_log(logs.append, {"MLFLOW_TRACKING_URI": "fixture"}.get):
        agent = RuleAgent(model=ModelConfig(provider="openai_compatible", model=_MODEL,
                                            base_url=services.origin + "/v1", temperature=0.0),
                          backend_revision="fixture", guide=PATTERN_GUIDE, guide_sha256=PATTERN_GUIDE_DIGEST,
                          request=synchronized_request, pattern_capture=True)
        capture = capture_patterns(test, sample, "CAT-3", BashguardClient(services.origin, _RUNTIME), agent,
                                   digest, PatternBatching(rows_per_batch=1))
    assert len(thread_ids) == count
    failures = [(run.status, run.diagnostics) for run in capture.runs if run.status != "finished" or run.failures]
    assert not failures
    assert len(capture.requirements) == sum(f.outcome == "submitted" for f in capture.finishes) == 1
    graphs = [parse_graph(line) for line in logs]
    assert {g.batch_number for g in graphs} == set(range(1, count + 1))
    assert max(g.start_ns for g in graphs) < min(g.end_ns for g in graphs)
