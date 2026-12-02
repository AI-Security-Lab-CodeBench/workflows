import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import pytest

from scripts import audit_pattern_waves, pattern_wave_trial


def test_offline_capture_to_prose_handoff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    digest = "d" * 64
    expected = {"category": "CAT-1", "risk": "CAT-1.4", "severity": "high", "action": "ask"}
    texts = ["atlas export A", "atlas list A", "atlas export B", "backup export C", "", "remote export D"]
    rows = [{"id": f"train:{digest}:{i}", "masked_command": t, "gold": expected if i not in (1, 5) else {
        **expected, "action": "allow"}, "calls": [{"program": t.split()[0]}] if t else [],
        "direct_pipe": False} for i, t in enumerate(texts)]
    source = tmp_path / "snapshot.json"
    source.write_text(json.dumps({"split": "train", "source_sha256": "a" * 64, "train_digest": digest,
                                 "rows": rows, "batches": {"CAT-1/1": [r["id"] for r in rows[:2]]}}))
    audited = tmp_path / "audit"
    out = audited / "capture"

    def generate(_self, kind: str, prompt: str) -> str:
        packet = json.loads(prompt)["packet"]
        if kind == "discover":
            return json.dumps({"patterns": [{"claim": "atlas or backup export writes the active index", "seeds": [0], "contrast": 1}]})
        if kind == "probe":
            return json.dumps({"broad": "atlas", "specific": "atlas export"})
        if kind == "revise_scope":
            assert [r["row"] for r in packet["evidence"]["conflict_ids"]] == [5]
            return json.dumps({"hypothesis": {"claim": "atlas or backup export writes the index locally", "seeds": [0], "contrast": 1}})
        claim = packet["claims"]["1"] if kind == "audit" else packet["claim"]
        in_scope = {r["row"] for r in packet["rows"] if " export " in r["text"] and
                    ("locally" not in claim or not r["text"].startswith("remote"))}
        assert all("decision" not in r for r in packet["rows"])
        opinion = {"meaningful": True, "in_scope": sorted(in_scope), "uncertain": [], "reason": "Export requested"}
        return json.dumps({"claims": {"1": opinion}} if kind == "audit" else opinion)

    # Replace just the model transport. Exercise both public CLI entry points,
    # leaving discovery, regex execution, independent review and file IO real.
    monkeypatch.setattr(pattern_wave_trial.LocalText, "__init__", lambda self, *args: setattr(self, "calls", Counter()))
    monkeypatch.setattr(pattern_wave_trial.LocalText, "__call__", generate)
    original = os.umask(0o077)
    try:
        monkeypatch.setattr(sys, "argv", ["audit", "--snapshot", str(source), "--batch", "CAT-1/1",
                                          "--out", str(audited), "--model", "fake/a", "--judge-model", "fake/b",
                                          "--chunk", "2", "--repair", "--confirm"])
        audit_pattern_waves.main()
    finally:
        os.umask(original)
    report = json.loads((audited / "audit.json").read_bytes())
    assert report["report_sha256"] == hashlib.sha256((out / "report.json").read_bytes()).hexdigest()
    assert report["claims"]["CAT-1/1:0"]["probe_missed"] == [3]
    assert not report["claims"]["CAT-1/1:0"]["supported_on_known_rows"]
    [retained] = json.loads((audited / "requirements.json").read_bytes())
    assert retained["claim"] == "atlas or backup export writes the index locally" and retained["decision"] == expected
    assert retained["generation"] == "semantic_repair"
    assert (audited / "confirmation.json").is_file() and (audited / "frozen.json").is_file()
    assert retained["contrast"] == rows[1]["id"] and retained["support"] == [rows[i]["id"] for i in [0, 2, 3]]
    assert retained["unsearchable"] == 1 and "regex" not in retained
    assert {row["masked_command"] for row in retained["examples"]} == {texts[i] for i in [0, 2, 3]}
    assert retained["contrast_example"]["masked_command"] == texts[1]
