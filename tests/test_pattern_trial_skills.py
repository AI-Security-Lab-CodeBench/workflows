import argparse
import json
from pathlib import Path

import pytest

from scripts import check_agent_revision as checker


def test_trial_measures_then_waits_for_in_session_judging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = argparse.Namespace(trial_dir=tmp_path, revision="sha", run_id="00000000-0000-4000-8000-000000000001",
                              category="CAT-3", model="fixture", trace_timeout=0, incumbent=None)
    trace = {"state": "OK", "trace_id": "trace", "batches": {"1": {
        "ids": [], "rows": [{"id": "row"}], "calls": [{"id": "span", "name": "LLM: fixture",
            "request_model": "fixture", "response_model": "fixture", "temperature": 0}],
    }}}
    capture = {"runs": [{"status": "finished", "model": "fixture", "backend_revision": "fixture",
                         "request_sha256": ["request"]}], "requirements": [], "train_digest": "train",
               "seeds": "seeds", "guide_sha256": "guide", "inference_digest": "inference"}

    def command(argv: list[str], payload: str = "") -> str:
        if argv[0] == "git":
            return "sha"
        assert argv[0] == "docker"  # No model or subagent process.
        if "inspect" in argv:
            return "worker codebench/app:sha"
        if "codebench-mlflow-1" in argv:
            return json.dumps(trace)
        request = json.loads(payload)
        if "searches" in request:
            return '{"1": []}'
        if "proposals" in request:
            return '{"checks": []}'
        return json.dumps({"capture": capture, "revision_tag": "sha", "category": "CAT-3",
                           "schema": {}, "search_schema": {}, "temperature": 0})

    monkeypatch.setattr(checker, "command", command)
    replies: list[tuple[str, dict[str, object]]] = [
        ("search", {"batch": 1, "queries": [{"offset": 0}]}),
        ("discovery", {"batch": 1, "rationale": "insufficient evidence", "proposals": [], "forms": []}),
        ("review", {"batch": 1, "span_id": "span", "unreadable_ids": [], "form_requirement_ids": [],
                    "advice": "No verified submissions."}),
    ]
    for phase, reply in replies:
        with pytest.raises(checker.AwaitingJudgment, match=phase):
            checker.inspect(args)
        assert json.loads((tmp_path / "metrics.json").read_text())["batches"] == [
            {"batch": 1, "patterns": 0, "model_calls": 1, "tool_calls": 0}]
        packet = json.loads((tmp_path / f"{phase}-1.packet.json").read_text())
        assert ("calls" in packet["input"]) == (phase == "review")
        (tmp_path / f"{phase}-1.json").write_text(json.dumps(reply))
    report = checker.inspect(args)
    assert report["score"] == 0 and not report["pass"]
    assert report["batches"][0]["advice"] == "No verified submissions."
