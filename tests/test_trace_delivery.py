import os
from pathlib import Path
from time import time
from uuid import UUID

import httpx2
import pytest
from dagster import DagsterInstance, OpExecutionContext, build_sensor_context, job, op
from pydantic import JsonValue, TypeAdapter
from test_run_trace_projection import read_spans

from codebench_pipeline import trace_mlflow, trace_sensor
from codebench_pipeline.agent_trace import graph_log, record_graph, tool_call
from codebench_pipeline.trace_payloads import PAYLOAD_DIR

_JSON = TypeAdapter(dict[str, JsonValue])
_BATCH_LIMIT = 6 * 1024


@op
def capture_tools(context: OpExecutionContext) -> None:
    def tools(_: None) -> None:
        for name in ("grep_train", "lookup_train_row", "verify_train", "submit_requirement", "finish", "abstain"):
            with tool_call(name, inputs={"masked_witness": "[MASKED]"}) as measured:
                measured.output({"data": "résultat " * 140})

    with graph_log(context.log.info, os.environ.get), record_graph("patterns_capture") as trace:
        trace.wrap("tools", tools)(None)


@job
def capture() -> None:
    capture_tools()


@op
def summary() -> None:
    pass


@job
def following() -> None:
    summary()


@pytest.mark.parametrize("interrupt", ["timeout", "tick_budget"])
def test_large_trace_resumes_then_unblocks_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt: str,
) -> None:
    posts: list[list[dict[str, JsonValue]]] = []
    stored: dict[str, dict[str, dict[str, JsonValue]]] = {}
    clock = 0.0

    def tracking(request: httpx2.Request) -> httpx2.Response:
        nonlocal clock
        if request.method == "GET":
            return httpx2.Response(200, json={"experiment": {"experiment_id": "42"}})
        assert request.url.path == "/v1/traces"
        assert request.headers["X-MLflow-Experiment-Id"] == "42"
        assert len(request.content) <= _BATCH_LIMIT
        spans = read_spans(_JSON.validate_json(request.content))
        posts.append(spans)
        for span in spans:
            trace_id, span_id = span["traceId"], span["spanId"]
            assert isinstance(trace_id, str) and isinstance(span_id, str)
            stored.setdefault(trace_id, {})[span_id] = span
        if interrupt == "timeout" and len(posts) == 2:
            raise httpx2.ReadTimeout("the server committed, but no acknowledgment reached the client")
        if interrupt == "tick_budget" and len(posts) == 1:
            clock += trace_sensor._DELIVERY_BUDGET_SECONDS
        return httpx2.Response(200, json={})

    def connect(uri: str) -> httpx2.Client:
        return httpx2.Client(base_url=uri, transport=httpx2.MockTransport(tracking))

    monkeypatch.setattr(trace_mlflow, "_BATCH_BYTES", _BATCH_LIMIT)
    monkeypatch.setattr(trace_sensor, "mlflow_client", connect)
    monkeypatch.setattr(trace_sensor, "monotonic", lambda: clock)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://tracking.invalid")
    monkeypatch.setenv("CODEBENCH_MLFLOW_TRACE_START_AT", "")
    monkeypatch.setenv(PAYLOAD_DIR, str(tmp_path / "payloads"))
    with DagsterInstance.ephemeral() as instance:
        enable = time()
        large = capture.execute_in_process(instance=instance)
        next_run = following.execute_in_process(instance=instance)
        sensor = trace_sensor.mlflow_trace_sensor()
        with build_sensor_context(instance=instance, last_sensor_start_time=enable) as context:
            delayed = sensor.evaluate_tick(context)
        if interrupt == "timeout":
            assert "ReadTimeout" in (delayed.skip_message or "")
            assert len(posts) == 2
        else:
            assert "more span batches remain pending" in (delayed.skip_message or "")
            assert len(posts) == 1
        large_id = UUID(large.run_id).hex
        assert set(stored) == {large_id}
        assert all("parentSpanId" in span for span in stored[large_id].values())
        with build_sensor_context(instance=instance, cursor=delayed.cursor) as context:
            finished = sensor.evaluate_tick(context)
        assert "acknowledged 2" in (finished.skip_message or "")
        if interrupt == "timeout":
            assert posts[1] == posts[2]
        assert posts[0] not in posts[1:]
        next_id = UUID(next_run.run_id).hex
        assert [span["traceId"] for span in posts[-1]] == [next_id, next_id]
        root = posts[-2][0]
        assert root["traceId"] == large_id and "parentSpanId" not in root
        children = stored[large_id]
        assert all(span.get("parentSpanId", root["spanId"]) in children for span in children.values())
        assert {span["name"] for span in children.values() if str(span["name"]).startswith("Tool: ")} == {
            "Tool: grep_train", "Tool: lookup_train_row", "Tool: verify_train",
            "Tool: submit_requirement", "Tool: finish", "Tool: abstain",
        }
        with build_sensor_context(instance=instance, cursor=finished.cursor) as context:
            assert "no new terminal runs" in (sensor.evaluate_tick(context).skip_message or "")
