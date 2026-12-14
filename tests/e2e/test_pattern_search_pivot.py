import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import httpx2
import pytest
from test_declared_dataset_graph import fixture_spec
from test_rules_pipeline import _GUIDE, _MODEL, _PATTERNS, _RUNTIME, _services, _split

from codebench_pipeline import rules_assets
from codebench_pipeline.config_assets import ConfigRunIOManager, current_configuration_record
from codebench_pipeline.dataset_cli import configure_rules
from codebench_pipeline.dataset_registry import DatasetRegistry
from codebench_pipeline.definitions import build_definitions
from codebench_pipeline.openai_transport import HTTPResponse
from codebench_pipeline.rules_patterns import PatternCapture
from codebench_pipeline.rules_registration_config import RulesPolicy
from codebench_pipeline.runtime_instance import dataset_instance
from codebench_pipeline.trace_graph_record import GRAPH_PREFIX, parse_graph
from codebench_pipeline.trace_payloads import PAYLOAD_DIR, load_payload
from codebench_pipeline.train_assets import register_dataset_partitions

_CATEGORY = "CAT-4"
_TEST = {
    "sort -r apples": (_CATEGORY, "ask"),
    "sort -r pears": (_CATEGORY, "ask"),
    "sort -r figs": (_CATEGORY, "ask"),
    "sort -u plums": (_CATEGORY, "deny"),
    "sort -u cherries": (_CATEGORY, "deny"),
}
_BROAD = {"prefix": ["sort"]}
_REVERSE = {**_BROAD, "flag": "-r"}
_MISSING = {**_BROAD, "flag": "-f"}
_OTHER_MISSING = {**_BROAD, "flag": "-b"}


@pytest.mark.parametrize("repeat", ("probe", "query", "invalid_search"))
def test_search_pivot_after_discovery_cutoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repeat: str,
) -> None:
    blobs: dict[str, bytes] = {}
    trace_dir = tmp_path / "trace"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "fixture")
    monkeypatch.setenv(PAYLOAD_DIR, str(trace_dir))
    for name in ("CODEBENCH_INFERENCE_GATEWAY", "CODEBENCH_LITELLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    def reply(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, stream=httpx2.ByteStream(blobs[request.url.path]))

    def probe(*queries: dict) -> tuple[str, dict]:
        return "probe_seeds", {"hypotheses": [
            {"seed": 1, "action": "ask", "query": query} for query in queries
        ]}

    def submit(requirement_id: str, phrase: str) -> tuple[str, dict]:
        return "submit_requirement", {
            "requirement_id": requirement_id, "verb_phrase": phrase, "unchecked_assumption": "",
        }

    def action(turn: int, offered: set[str], initial: dict, prior: list[dict]) -> tuple[str, dict]:
        if turn == 1:
            assert offered == {"probe_seeds"}
            assert len(initial["rows"]) == 1
            assert initial["rows"][0]["masked_command"].split()[:2] == ["sort", "-r"]
            return probe(_BROAD, _REVERSE)
        if turn == 12:
            assert offered == {"finish"} and initial["submitted_count"] == 2
            return "finish", {"outcome": "submitted", "reason": "no_further_supported_conditions"}
        failed, verified = prior[0]["evidence"]["hypotheses"]
        assert failed["status"] == "conflicting_labels" and verified["status"] == "verified"
        broad = {"query": _BROAD, "decision": initial["rows"][0]["gold"]}
        reverse = {**broad, "query": _REVERSE}
        match turn:
            case 2:
                return "verify_test", broad
            case 3:
                assert prior[-1]["diagnostic"]["code"] == "repeat_query"
                assert {"probe_seeds", "verify_test", "grep_test", "lookup_test_row", "submit_requirement"} <= offered
                return "verify_test", reverse
            case 4:
                assert prior[-1]["evidence"]["requirement_id"] == verified["requirement_id"]
                assert "lookup_test_row" in offered
                return submit(verified["requirement_id"], "requests reverse sorting")
            case 5:
                assert offered == {"probe_seeds", "verify_test", "finish"}
                return probe(_REVERSE, _MISSING)
            case 6:
                replay, missing = prior[-1]["evidence"]["hypotheses"]
                assert replay["status"] == "previously_probed" and missing["status"] == "witness_not_matched"
                assert offered == {"probe_seeds", "verify_test", "finish"}
                # The fresh probe in the same call must not hide a repeated rejected one.
                return probe(_MISSING, _OTHER_MISSING) if repeat == "probe" else ("verify_test", broad)
            case 7:
                assert offered == {"grep_test", "finish"}
                if repeat == "invalid_search":
                    return "grep_test", {"limit": 0}
                if repeat == "query":
                    return "grep_test", {"query": {"simple": True}, "action": "deny", "uncovered_only": True}
                return "grep_test", {"text": "sort", "action": "deny", "uncovered_only": True}
            case 8:
                assert offered == {"probe_seeds", "verify_test", "finish"}
                return "verify_test", broad
            case 9:
                assert prior[-1]["diagnostic"]["code"] == "repeat_query"
                assert offered == {"probe_seeds", "verify_test", "finish"}
                return "verify_test", reverse
            case 10:
                assert prior[-1]["evidence"]["new_positive_count"] == 0
                assert offered == {"probe_seeds", "verify_test", "finish"}
                search = prior[6]
                if repeat == "invalid_search":
                    assert search["diagnostic"]["code"] == "tool_input"
                    witness = failed["counterexamples"][0]
                else:
                    assert search["evidence"]["scanned"] == len(_TEST)
                    assert search["evidence"]["total"] == 2
                    witness = search["evidence"]["rows"][0]
                program, option, *_ = witness["masked_command"].split()
                assert witness["id"] != initial["rows"][0]["id"]
                return "verify_test", {"query": {"prefix": [program], "flag": option}, "decision": witness["gold"]}
            case 11:
                assert offered == {"submit_requirement", "finish"}
                receipt = prior[-1]["evidence"]
                assert receipt["status"] == "verified" and receipt["new_positive_count"] == 2
                return submit(receipt["requirement_id"], "requests sorting with duplicate lines removed")
        pytest.fail(f"Unexpected turn {turn}")

    def complete(_url: str, raw: bytes, _key: str | None, _timeout: float) -> HTTPResponse:
        request = json.loads(raw)
        messages = request["messages"]
        initial = json.loads(messages[1]["content"])
        prior = [json.loads(message["content"]) for message in messages if message["role"] == "tool"]
        turn = 12 if "submitted_count" in initial else len(prior) + 1
        offered = {entry["function"]["name"] for entry in request["tools"]}
        tool, arguments = action(turn, offered, initial, prior)
        assert tool in offered
        return HTTPResponse(json.dumps({
            "id": f"completion-{turn}", "model": _MODEL,
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "tool_calls": [{"id": f"call-{turn}", "type": "function", "function": {
                    "name": tool, "arguments": json.dumps(arguments),
                }}],
            }}],
        }).encode(), None)

    make_agent = rules_assets._agent
    monkeypatch.setattr(rules_assets, "_agent", lambda *args, **kwargs: replace(
        make_agent(*args, **kwargs), request=complete,
    ))
    with (
        _services(empty=False) as services,
        dataset_instance(tmp_path) as instance,
        httpx2.Client(transport=httpx2.MockTransport(reply)) as repository,
    ):
        spec = fixture_spec(tmp_path)
        annotation = spec.annotation
        assert annotation.batch is not None
        spec = spec.model_copy(update={
            "annotation": annotation.model_copy(update={
                "model": annotation.model.model_copy(update={
                    "model": _MODEL, "base_url": f"{services.origin}/v1", "temperature": 0.0,
                }),
                "batch": annotation.batch.model_copy(update={
                    "inference_mode": "plain", "reasoning_effort": "none", "capacity": None,
                }),
            }),
            "test": _split(blobs, 0, _TEST),
        })
        DatasetRegistry(tmp_path).register(spec)
        register_dataset_partitions(instance, spec)
        monkeypatch.setattr("codebench_pipeline.repository_tree._repository_client", lambda: repository)
        policy = RulesPolicy.model_validate({
            "categories": (_CATEGORY,), "runtime": {"base_url": services.origin, "version": _RUNTIME},
            "prompt_guide": {"path": "guide.json", "sha256": sha256(_GUIDE.read_bytes()).hexdigest()},
            "sample": {"count": 1},
        })
        payload = policy.model_dump_json().encode()
        configure_rules(
            tmp_path, payload=payload, expected_sha256=sha256(payload).hexdigest(),
            runtime_version=None, guide_sha256=None,
        )
        definitions = build_definitions(tmp_path)
        for job, partition in (
            ("load_test_category", _CATEGORY), ("merge_test_data", None),
            ("sample_rules_test", None), ("capture_patterns", _CATEGORY),
        ):
            assert definitions.resolve_job_def(job).execute_in_process(instance=instance, partition_key=partition).success
        assert {path for path, _ in services.calls} == {"/v1/analyze"}
        record = current_configuration_record(instance, _PATTERNS, _CATEGORY)
        capture = ConfigRunIOManager(home=str(tmp_path)).materialized_scope(record, PatternCapture)
        (graph,) = (
            parse_graph(entry.user_message)
            for entry in instance.all_logs(record.run_id) if entry.user_message.startswith(GRAPH_PREFIX)
        )
    assert graph is not None and graph.graph == "patterns_capture"
    calls = [call for node in graph.nodes for call in node.calls]
    tools = [call for call in calls if call.kind == "tool"]
    assert len(calls) == 24 and [call.name for call in tools[9:]] == ["verify_test", "submit_requirement", "finish"]
    assert [call.name for call in tools].count("grep_test") == 1 and tools[6].name == "grep_test"
    (run,) = capture.runs
    assert run.status == "finished" and len(run.request_sha256) == 12
    assert [failure.turn for failure in run.failures] == {
        "probe": [2, 8], "query": [2, 6, 8], "invalid_search": [2, 6, 7, 8],
    }[repeat]
    (fresh,) = (req for req in capture.requirements if req.decision.action == "deny")
    authored = json.loads(load_payload(trace_dir, calls[18].outputs or ""))
    authored_call = authored["choices"][0]["message"]["tool_calls"][0]["function"]
    verified = tools[9]
    assert verified.inputs and verified.outputs
    assert json.loads(load_payload(trace_dir, verified.inputs))["arguments"] == authored_call["arguments"]
    assert authored_call["name"] == "verify_test"
    proposal = json.loads(authored_call["arguments"])
    assert proposal["query"] == {"prefix": ["sort"], "flag": "-u"}
    assert fresh.query.flag == proposal["query"]["flag"] and list(fresh.query.prefix) == proposal["query"]["prefix"]
    assert fresh.decision.model_dump(mode="json") == proposal["decision"]
    feedback = json.loads(json.loads(load_payload(trace_dir, verified.outputs))["content"])["evidence"]
    assert feedback["requirement_id"] == fresh.id
    assert tools[10].result and tools[10].result.accepted_rule_ids == (fresh.id,)
    assert all(
        call.result and call.result.accepted_rule_ids == (req.id,)
        for call, req in zip((tools[3], tools[10]), capture.requirements, strict=True)
    )
    assert fresh.receipt.status == "verified" and fresh.receipt.rows_scanned == feedback["scanned"] == len(_TEST)
    assert fresh.receipt.test_digest == feedback["test_digest"] == capture.test_digest
    assert set(fresh.receipt.positive_ids) == {
        witness["id"] for witness in feedback["witnesses"] if witness["kind"] == "support"
    }
