import json
from threading import Barrier

import pytest

from codebench_pipeline.pattern_waves import Hypothesis, Snapshot, Wave
from scripts.audit_pattern_waves import audit


def snapshot():
    digest = "a" * 64
    labels = {"category": "CAT-1", "risk": "CAT-1.4", "severity": "high", "action": "ask"}
    texts = ["atlas export A", "atlas list A", "quill render A", "atlas export B", "quill render B",
             "atlas export A", "", "archive snapshot", "archive pending"]
    rows = [{"id": f"train:{digest}:{i}", "gold": labels if i != 1 else {**labels, "action": "allow"},
             "masked_command": t, "calls": [{"program": t.split()[0], "option_words": []}] if t else [],
             "direct_pipe": False} for i, t in enumerate(texts)]
    return Snapshot.model_validate_json(json.dumps({
        "split": "train", "train_digest": digest, "source_sha256": "b" * 64, "rows": rows,
        "batches": {"CAT-1/1": [r["id"] for r in rows[:3]]},
    }))


def test_local_wave_from_discovery_to_blind_audit():
    data = snapshot()
    patterns = [{"claim": "atlas export writes the active index", "seeds": [0], "contrast": 1},
                {"claim": "quill render renders a document", "seeds": [2], "contrast": 1}]
    simultaneous = Barrier(2, timeout=10)

    def generate(kind, prompt):
        packet = json.loads(prompt)["packet"]
        if kind == "discover":
            if "readings" not in packet:
                return json.dumps({"patterns": [], "clarify": [0]})
            reading = packet["readings"]["0"]
            assert reading["references"][0]["source"] == "man:atlas"
            assert "PRIVATE PASSAGE" not in prompt
            return json.dumps({"patterns": patterns})
        if kind == "explain":
            assert "PRIVATE PASSAGE" in prompt
            assert "decision" not in packet["witness"]
            return json.dumps({"summary": "Exports data", "parts": [{"part": "export", "meaning": "write index",
                               "basis": "manual", "sources": [1]}], "relationships": [], "unknowns": []})
        if kind == "repair":
            assert packet["result"]["status"] == "conflict"
            return json.dumps({"hypothesis": patterns[0]})
        assert kind == "probe"
        if not packet["previous"]:
            simultaneous.wait()
        if packet["claim"] == patterns[0]["claim"]:
            return json.dumps({"broad": "atlas", "specific": "atlas export" if packet["previous"] else "atlas"})
        return json.dumps({"broad": "quill|atlas list", "specific": "quill render"})

    def judge(kind, prompt):
        packet = json.loads(prompt)["packet"]
        assert all("decision" not in r for r in packet["rows"])
        assert "probes" not in packet
        ids = {r["row"] for r in packet["rows"]}

        def opinion(claim):
            scope = {0, 3, 5, 7} if claim == patterns[0]["claim"] else {2, 4}
            return {"meaningful": True, "reason": "Distinct requested operation",
                    "in_scope": sorted(ids & scope), "uncertain": sorted(ids & {8})}

        if kind == "audit":
            return json.dumps({"claims": {n: opinion(c) for n, c in packet["claims"].items()}})
        assert kind == "review"
        return json.dumps(opinion(packet["claim"]))

    wave = Wave(data, generate, judge, lambda p, flags: ("PRIVATE PASSAGE",))
    records = wave.run(["CAT-1/1"], workers=2, attempts=2)
    repaired, first_pass = records["CAT-1/1"]
    assert [r["check"]["status"] for r in repaired["history"]] == ["conflict", "supported"]
    assert first_pass["status"] == "supported"
    check = repaired["history"][-1]["check"]
    assert check["fresh_ids"] == [3]  # the duplicate of a discovery seed cannot corroborate it
    assert check["unsearchable"] == 1
    report = {"summary": {"train_digest": data.train_digest}, "results": records}
    measured = audit(data, report, judge, workers=2, chunk=3)
    claim = measured["claims"]["CAT-1/1:0"]
    assert claim["supported_on_known_rows"] and claim["probe_missed"] == [7]
    assert claim["uncertain"] == [8] and measured["unsearchable"] == 1


def test_semantic_review_rejects_incidental_matches_and_audit_finds_unretrieved_conflict():
    data = snapshot()
    h = {"claim": "atlas export writes the active index", "seeds": [0], "contrast": None}

    def generate(kind, prompt):
        if kind == "discover":
            return json.dumps({"patterns": [h]})
        return json.dumps({"broad": "atlas export", "specific": "atlas export"})

    def judge(kind, prompt):
        packet = json.loads(prompt)["packet"]
        rows = {r["row"] for r in packet["rows"]}
        scope = ({0, 1, 3, 5} if kind == "audit" else {0, 5}) & rows
        opinion = {"meaningful": True, "in_scope": sorted(scope), "uncertain": [], "reason": "Row inspection"}
        return json.dumps({"claims": {"1": opinion}} if kind == "audit" else opinion)

    wave = Wave(data, generate, judge, lambda p, flags: ())
    results = wave.run(["CAT-1/1"], workers=1, attempts=1)
    assert results["CAT-1/1"][0]["status"] == "semantic_mismatch"
    # Evaluate a frozen provisionally supported artifact. The blind full screen can
    # find a differently labeled in-scope example even when neither regex retrieves it.
    results["CAT-1/1"][0]["status"] = "supported"
    measured = audit(data, {"summary": {"train_digest": data.train_digest}, "results": results},
                     judge, workers=1, chunk=4)
    assert measured["claims"]["CAT-1/1:0"]["conflict_ids"] == [1]
    assert not measured["claims"]["CAT-1/1:0"]["supported_on_known_rows"]


def test_snapshot_rejects_foreign_or_duplicate_seed_members():
    d = snapshot().model_dump(mode="json")
    d["batches"]["CAT-1/2"] = d["batches"]["CAT-1/1"]
    with pytest.raises(ValueError, match="distinct"):
        Snapshot.model_validate_json(json.dumps(d))


def test_business_prose_needs_a_literal_program_per_seed():
    wave = Wave(snapshot(), lambda *_: "", lambda *_: "", lambda *_: ())
    for claim in ("Export the index", "an atlas-like export", "quill render renders a document"):
        with pytest.raises(ValueError, match="literal invocation"):
            wave.check_ids(Hypothesis(claim=claim, seeds=(0,), contrast=None), {0})
    wave.check_ids(Hypothesis(claim="`atlas export` writes the index", seeds=(0,), contrast=None), {0})
