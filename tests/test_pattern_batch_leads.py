import json

import pytest

from codebench_pipeline.rules_capture_facts import AnalysisRow, NativeAnalysis, NativeCall, NativeWord
from codebench_pipeline.rules_contracts import Labels
from codebench_pipeline.rules_corpus import Corpus, CorpusRow
from codebench_pipeline.rules_patterns import _batch_leads, _lead_pool, _PatternBatch, _Search
from codebench_pipeline.rules_similarity import CaptureBatch
from scripts.check_agent_revision import join_batches
from scripts.pattern_trial_worker import check_proposals


def test_batches_get_distinct_supported_leads_from_their_own_rows() -> None:
    digest = "e" * 64
    ask = Labels(category="CAT-3", risk="CAT-3.1", severity="low", action="ask")
    allow = ask.model_copy(update={"action": "allow"})
    examples = (
        ("reader -n one", ask), ("reader -n two", ask), ("reader -n three", allow),
        ("reader -q four", ask), ("reader -q five", ask),
        ("viewer -q six", ask), ("viewer -q seven", ask), ("viewer -n eight", allow),
        ("viewer -v nine", ask), ("viewer -v nine", ask),
    )
    rows = tuple(CorpusRow(id=f"train:{digest}:{i}", command=text, gold=gold)
                 for i, (text, gold) in enumerate(examples))
    train = Corpus(split="train", digest=digest, rows=rows)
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
    search = _Search(train, "CAT-3", analyses)
    pool = _lead_pool(search)
    offered = set()

    def leads_for(*indices: int):
        batch = CaptureBatch(id="fixture", category="CAT-3", sources=(), next_rule_id="fixture-01",
                             rows=tuple(search.witness(rows[i]) for i in indices))
        return _batch_leads(batch, search, pool, offered)

    for indices, expected in [((0, 3), {3, 4}), ((5, 8), {5, 6})]:
        leads = leads_for(*indices)
        lead = leads[0]
        assert lead.origin == "batch_seed" and lead.evidence_id in {rows[i].id for i in indices} and lead.support == 2
        if indices == (0, 3):
            assert len(leads) == 2 and leads[1].origin == "additional_train"
            assert leads[1].evidence_id in {rows[5].id, rows[6].id}
        session = _PatternBatch(search, len(search.requirements), leads)
        feedback = session.verify_lead("{}")
        assert feedback.evidence and feedback.evidence["counterexample_count"] == 0
        (near_miss,) = [w for w in feedback.evidence["witnesses"] if w["kind"] == "near_miss"]
        assert near_miss["gold"]["action"] == "allow" and near_miss["id"] not in {rows[i].id for i in expected}
        assert session.has_leads() == (len(leads) > 1)
        session.submit(json.dumps({"requirement_id": feedback.evidence["requirement_id"]}))
        assert {rows[i].id for i in expected} == set(search.requirements[
            feedback.evidence["requirement_id"]
        ].receipt.positive_ids)
        assert all(other.origin == "additional_train" for other in leads_for(*indices))
        captured = {rows[i].id for i in expected}
        page = search.grep('{"uncovered_only":true,"limit":8}').evidence
        assert page is not None
        assert captured.isdisjoint(row["id"] for row in page["rows"])
        independent = {"batch": 1, "witness": lead.evidence_id,
                       "spec": {"query": lead.query.model_dump(mode="json"), "decision": ask.model_dump()}}
        assert check_proposals(search, set(), [independent])[0]["result"] == "missed"
        assert check_proposals(search, captured, [independent])[0]["result"] == "not_missed"
        invalid = {**independent, "witness": rows[2].id}
        assert check_proposals(search, set(), [invalid])[0]["result"] == "not_missed"

    persisted = list(search.requirements.values())
    data = {"temperature": 0.25, "capture": {
        "runs": [{"status": "finished", "model": "fixture", "request_sha256": ["request"]} for _ in persisted],
        "train_digest": train.digest, "train_rows": len(rows),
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
