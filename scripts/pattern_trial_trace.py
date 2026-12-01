"""Extract only capture batch inputs and measured call summaries in the MLflow container."""

import json
import sys
from importlib import import_module
from typing import Any, cast
from uuid import UUID


def capture_trace(run_id: str) -> dict[str, Any]:
    # This SDK is installed only in the pinned tracking-server image.
    mlflow = import_module("mlflow")
    mlflow.set_tracking_uri("http://localhost:5000")
    trace_id = f"tr-{UUID(run_id).hex}"
    trace = mlflow.get_trace(trace_id)
    if trace is None or trace.info.state not in ("OK", "ERROR"):
        raise ValueError("Terminal MLflow trace unavailable")
    spans = trace.data.spans
    by_id = {span.span_id: span for span in spans}
    root, = [s for s in spans if s.parent_id is None]
    if root.attributes.get("dagster.run_id") != run_id:
        raise ValueError("Unexpected MLflow trace root")
    if trace.info.state == "ERROR":
        return {
            "trace_id": trace_id, "state": "ERROR",
            "failed_spans": [{"id": s.span_id, "name": s.name} for s in spans
                             if s.attributes.get("codebench.status") == "error"],
        }
    batches: dict[int, Any] = {}
    for agent in spans:
        if not agent.name.startswith("patterns_capture #"):
            continue
        number = int(agent.name.split("#")[1])
        calls: list[dict[str, Any]] = []
        rows = None
        for span in sorted(spans, key=lambda s: s.start_time_ns):
            if not span.name.startswith(("Tool: ", "LLM: ")):
                continue
            visit = by_id[span.parent_id]
            cycle = by_id[visit.parent_id]
            if cycle.parent_id != agent.span_id:
                continue
            if rows is None and span.name.startswith("LLM: "):
                messages = span.inputs["messages"]
                seeds = json.loads(next(m["content"] for m in messages if m["role"] == "user"))
                rows = seeds["rows"]
            call = {
                "id": span.span_id, "cycle": cycle.name, "name": span.name,
                "outcome": span.attributes.get("codebench.business_outcome"),
                "status": span.attributes["codebench.status"],
                "duration_ms": round((span.end_time_ns - span.start_time_ns) / 1e6, 2),
            }
            if span.name.startswith("LLM: "):
                call["request_model"] = span.inputs["model"]
                call["response_model"] = span.outputs.get("model")
                call["temperature"] = span.inputs["temperature"]
            if span.name.startswith("Tool: ") and isinstance(span.outputs, dict):
                content = cast(dict[str, Any], span.outputs).get("content")
                if isinstance(content, str):
                    try:
                        feedback = json.loads(content)
                    except ValueError:
                        feedback = None
                    if isinstance(feedback, dict):
                        response = cast(dict[str, Any], feedback)
                        if isinstance(response.get("evidence"), dict):
                            evidence: dict[str, Any] = response["evidence"]
                            call["receipt"] = {
                                key: evidence[key] for key in ("status", "requirement_id", "new_positive_count",
                                                               "counterexample_count", "unknown_count", "positive_count")
                                if key in evidence
                            }
                        if response.get("diagnostic"):
                            call["diagnostic"] = response["diagnostic"].get("code")
            calls.append(call)
        if not rows or len(calls) != int(agent.attributes["codebench.call_count"]):
            raise ValueError(f"Incomplete input or call trace for batch {number}")
        batches[number] = {
            "rows": rows, "calls": calls, "ids": agent.attributes.get("codebench.accepted_rule_ids", []),
        }
    return {"trace_id": trace_id, "batches": batches, "state": str(trace.info.state)}


if __name__ == "__main__":
    print(json.dumps(capture_trace(sys.argv[1])))
