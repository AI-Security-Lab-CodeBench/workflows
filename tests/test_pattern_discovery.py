import json

import pytest

from codebench_pipeline.rules_capture_facts import (
    AnalysisRow,
    NativeAnalysis,
    NativeCall,
    NativeWord,
)
from codebench_pipeline.rules_contracts import Diagnostic, EvaluationError, Labels
from codebench_pipeline.rules_corpus import Corpus, CorpusRow
from codebench_pipeline.rules_patterns import (
    GrepTestInput,
    RequirementSpec,
    SeedProposals,
    _displayable,
    _PatternBatch,
    _Search,
    _SeedWitness,
)
from scripts.check_agent_revision import join_batches
from scripts.pattern_trial_worker import check_proposals


def test_agent_queries_earn_verified_submission_references() -> None:
    digest = "e" * 64
    ask = Labels(category="CAT-3", risk="CAT-3.1", severity="low", action="ask")
    allow = ask.model_copy(update={"action": "allow"})
    examples = (
        ("reader -n one", ask), ("reader -n two", ask), ("reader -n three", allow),
        ("reader -qv four", ask), ("reader -qv five", ask),
        ("viewer -q six", ask), ("viewer -q seven", ask), ("viewer -n eight", allow),
        ("viewer -v nine", ask), ("viewer -v nine", ask),
    )
    rows = tuple(CorpusRow(id=f"test:{digest}:{i}", command=text, gold=gold)
                 for i, (text, gold) in enumerate(examples))
    test = Corpus(split="test", digest=digest, rows=rows)
    analyses = {}
    for row in rows:
        words = []
        offset = 0
        for token in row.command.split():
            start = row.command.index(token, offset)
            offset = start + len(token)
            words.append(NativeWord(start=start, end=offset, raw=token, value=token, static=True))
        call = NativeCall(start=0, end=len(row.command), words=tuple(words))
        analyses[row.id] = AnalysisRow(
            id=row.id, analysis=NativeAnalysis(eligible=True, reasons=(), nodes=(), calls=(call,)),
        )
    search = _Search(test, "CAT-3", analyses)
    for scope in ({"simple": True}, {"literal_only": True}):
        page = search.grep(json.dumps({"query": scope, "limit": 2})).evidence
        assert page and page["total"] == 8 and page["next_offset"] == 2
        assert [row["id"] for row in page["rows"]] == [row.id for row in rows[:2]]
        with pytest.raises(ValueError, match="Provide a prefix"):
            search.evaluate(json.dumps({"query": scope, "decision": ask.model_dump()}))
    with pytest.raises(ValueError, match="require a call prefix"):
        search.grep('{"query":{"simple":true,"flag":"-q"}}')
    browse = {"relation": {"invocation": {"program": "reader"}}}
    page = search.grep(json.dumps({"query": browse})).evidence
    assert page and page["total"] == 4
    with pytest.raises(EvaluationError, match="unbounded_program"):
        search.evaluate(json.dumps({"query": browse, "decision": ask.model_dump()}))
    seed = _SeedWitness(**search.witness(rows[0]).model_dump(), number=1)
    anchored = _PatternBatch(search, (seed,))
    result = anchored.probe_seeds(json.dumps({"hypotheses": [
        {"seed": 1, "action": "ask", "query": {"prefix": ["reader", "-n"], "exact": True}},
        {"seed": 1, "action": "ask", "query": {"prefix": ["reader", "-n"]}},
    ]})).evidence
    assert result
    wrong_length, contradictory = result["hypotheses"]
    assert wrong_length["status"] == "witness_not_matched"
    assert wrong_length["word_counts_of_calls_starting_with_your_prefix"] == [3]
    assert contradictory["status"] == "conflicting_labels" and contradictory["scanned"] == len(rows)
    assert rows[2].id not in json.dumps(result) and contradictory["counterexample_count"] == 1
    assert not anchored.can_submit()
    unresolved = analyses.copy()
    unresolved[rows[-1].id] = AnalysisRow(id=rows[-1].id, error=Diagnostic(code="invalid_command", message="fixture"))
    _, receipt, _ = _Search(test, "CAT-3", unresolved).evaluate(json.dumps({
        "query": {"prefix": ["reader", "-qv"]}, "decision": ask.model_dump(),
    }))
    assert len(receipt.positive_ids) == 2 and not receipt.counterexample_ids
    assert receipt.rows_scanned == len(rows) and receipt.status == "unresolved_evidence"
    for row in (rows[0], rows[2]):
        document = analyses[row.id].analysis
        assert document is not None
        (call,) = document.calls
        dynamic = call.model_copy(update={
            "words": (call.words[0], call.words[1].model_copy(update={"static": False}), call.words[2]),
        })
        unresolved[row.id] = analyses[row.id].model_copy(update={
            "analysis": document.model_copy(update={"calls": (dynamic,)}),
        })
    search_with_unknowns = _Search(test, "CAT-3", unresolved)
    seed = _SeedWitness(**search_with_unknowns.witness(rows[3]).model_dump(), number=1)
    probe = _PatternBatch(search_with_unknowns, (seed,)).probe_seeds(json.dumps({"hypotheses": [
        {"seed": 1, "action": "ask", "query": {"prefix": ["reader", "-qv"]}},
    ]})).evidence
    assert probe
    (unknown,) = probe["hypotheses"]
    assert unknown["status"] == "unresolved_evidence" and unknown["unknown_count"] == 3
    assert unknown["unknown_witness"] == search_with_unknowns.witness(rows[0]).model_dump(mode="json")
    assert rows[2].id not in json.dumps(probe)
    assert "available_to_submit" not in probe
    assert anchored.can_probe()
    repeat = anchored.probe_seeds(json.dumps({"hypotheses": [
        {"seed": 1, "action": "ask", "query": {"prefix": ["reader", "-n"], "exact": True}},
    ]})).evidence
    assert repeat and repeat["hypotheses"][0]["status"] == "previously_probed"
    assert not anchored.can_probe()
    session = _PatternBatch(search)
    rejected = {"query": {"prefix": ["reader", "-n"]}, "decision": ask.model_dump()}
    conflict = session.verify(json.dumps(rejected)).evidence
    assert conflict and conflict["status"] == "conflicting_labels"
    assert rows[2].id not in json.dumps(conflict)
    examples = search.counterexamples(json.dumps(rejected)).evidence
    assert examples and examples["rows"][0]["id"] == rows[2].id
    with pytest.raises(EvaluationError, match="unknown_test_row"):
        search.lookup(json.dumps({"row_ids": [rows[2].id]}))
    with pytest.raises(EvaluationError, match="repeat_query"):
        session.verify(json.dumps(rejected, sort_keys=True))
    assert _displayable("reader -qv") and not _displayable("reader api_key=" + "X" * 24)
    for prefix, expected in [(("reader", "-qv"), {3, 4}), (("viewer", "-q"), {5, 6})]:
        proposal = {"query": {"prefix": prefix}, "decision": ask.model_dump()}
        session = _PatternBatch(search)
        assert not session.can_submit()
        feedback = session.verify(json.dumps(proposal))
        assert feedback.evidence and feedback.evidence["counterexample_count"] == 0
        assert all(w["gold"]["action"] != "allow" for w in feedback.evidence["witnesses"])
        submission = {"requirement_id": feedback.evidence["requirement_id"], "unchecked_assumption": ""}
        with pytest.raises(EvaluationError, match="verb phrase"):
            session.submit(json.dumps({**submission, "verb_phrase": "Deny a request for the display mode"}))
        session.submit(json.dumps({**submission, "verb_phrase": "requests the reviewed display mode."}))
        assert search.requirements[submission["requirement_id"]].requirement_text.startswith(
            "WHEN the command requests the reviewed display mode, Bashguard SHALL")
        assert {rows[i].id for i in expected} == set(search.requirements[
            feedback.evidence["requirement_id"]
        ].receipt.positive_ids)
        captured = {rows[i].id for i in expected}
        page = search.grep('{"uncovered_only":true,"limit":8}').evidence
        assert page is not None
        assert captured.isdisjoint(row["id"] for row in page["rows"])
        independent = {"batch": 1, "witness": rows[min(expected)].id, "spec": proposal}
        assert check_proposals(search, set(), [independent])[0]["result"] == "missed"
        assert check_proposals(search, captured, [independent])[0]["result"] == "not_missed"
        invalid = {**independent, "witness": rows[2].id}
        assert check_proposals(search, set(), [invalid])[0]["result"] == "not_missed"

    persisted = list(search.requirements.values())
    data = {"temperature": 0.25, "capture": {
        "runs": [{"status": "finished", "model": "fixture", "request_sha256": ["request"]} for _ in persisted],
        "test_digest": test.digest, "test_rows": len(rows),
        "requirements": [r.model_dump(mode="json") for r in persisted],
    }}
    trace = {"state": "OK", "batches": {
        str(number): {"ids": [r.id], "calls": [{"name": "LLM: chat_completions", "request_model": "fixture",
                                                 "response_model": "fixture", "temperature": 0.25}],
                      "rows": [r.witnesses[0].model_dump(mode="json")]}
        for number, r in enumerate(persisted, 1)
    }}
    assert len(join_batches(data, trace)) == len(persisted)
    trace["batches"]["1"]["calls"][0]["response_model"] = "different-model"
    with pytest.raises(ValueError, match="Measured model or temperature"):
        join_batches(data, trace)
    trace["batches"]["1"]["calls"] = []
    with pytest.raises(ValueError, match="Incomplete or ambiguous call evidence"):
        join_batches(data, trace)


def test_new_agent_tools_cannot_name_a_legacy_form() -> None:
    for spec in (RequirementSpec, SeedProposals, GrepTestInput):
        schema = json.dumps(spec.model_json_schema())
        assert '"allow"' not in schema and '"form"' not in schema and "http_body_to_shell" not in schema
    for query in ({"form": "local_rsync_dry_run"}, {"pipeline": "http_body_to_shell"}):
        with pytest.raises(ValueError):
            GrepTestInput.model_validate_json(json.dumps({"query": query}))


def test_model_cannot_submit_allow() -> None:
    labels = {"category": "CAT-3", "risk": "CAT-3.1", "severity": "low", "action": "allow"}
    query = {"prefix": ["reader", "-n"]}
    with pytest.raises(ValueError):
        RequirementSpec.model_validate({"decision": labels, "query": query})
    with pytest.raises(ValueError):
        SeedProposals.model_validate({"hypotheses": [{"seed": 1, "action": "allow", "query": query}]})
