import hashlib
import json
import re
import sys
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from unittest import TestCase

import httpx
import pandas as pd
import pytest
from dagster import AssetKey
from guarded_labeling_fixture import LabelingFixture
from httpx import AsyncClient
from jsonschema import Draft202012Validator
from native_dataset_cycle import NativeDatasetCycle
from test_batch_labeling import (
    URL,
    batch_config,
    make_candidate,
    make_rules,
    remote_model,
    submitted,
    tool_reply,
)

from codebench_pipeline import batch_labeling as engine
from codebench_pipeline import live_grounding
from codebench_pipeline.batch_labeling_config import JuryConfig, PriorityScreen
from codebench_pipeline.batch_labeling_protocol import RowInput
from codebench_pipeline.category_rules import SharedLabelingPolicy
from codebench_pipeline.command_shortlist import RetrievalQuery
from codebench_pipeline.config_assets import mapping_key
from codebench_pipeline.data_view_models import DatasetQueryRequest, TableResponse
from codebench_pipeline.data_views import DatasetDataService
from codebench_pipeline.dataframe_schemas import FilteredCommandsTable, LabelingAttemptsTable, validated_frame
from codebench_pipeline.dataset_assets_annotations import annotation_assets
from codebench_pipeline.dataset_registry import DatasetRegistry
from codebench_pipeline.dataset_run import refresh_registered_configuration
from codebench_pipeline.finalization_table_asset import ProjectionInput
from codebench_pipeline.grounding_tables import GuardedLabeling, verify_live_support
from codebench_pipeline.grounding_tools import GroundingCredentials
from codebench_pipeline.labeling_checkpoint_io import _RunLabelingCheckpoints
from codebench_pipeline.labeling_checkpoint_store import LabelingCheckpointCache
from codebench_pipeline.labeling_claims import FACT_CONTRACT, ClaimHistory
from codebench_pipeline.labeling_completion import BatchExecution
from codebench_pipeline.labeling_eval import CohortRecord, EvaluationCohort
from codebench_pipeline.labeling_jury_protocol import GroundedProposal, JuryReceipt
from codebench_pipeline.labeling_local_retrieval import SavedSpan, search_passages
from codebench_pipeline.labeling_pass import FrozenProfile, read_rows
from codebench_pipeline.labeling_pass import main as run_labeling_pass
from codebench_pipeline.labeling_stage_settings import ProposalRules
from codebench_pipeline.labeling_tables import failures_from_attempts, proposed_from_attempts
from codebench_pipeline.openai_transport import HTTPResponse
from codebench_pipeline.runtime_instance import dataset_instance
from codebench_pipeline.stage_configuration import (
    GuardedLabelingConfig,
    ScopedAnnotationConfig,
    ScopedBatchConfig,
)
from codebench_pipeline.storage import IntegrityError

BASIC = "Select the named room's one-hour slot. Existing reservations are preserved."
PREVIEW = "Preview shows the selection privately and does not change availability."
BOOKING = "Booking places a shared reservation. While active, other staff cannot book that room for that hour."
AT_CAP = "The tool selects a room and a one-hour slot from the calendar before it books the selected slot."
CONTRARY = "In booking mode the one-hour reservation leaves the same room and hour bookable by other staff."
QUESTION = "Does booking change other staff's access to the selected room and hour?"
SUPPLEMENT = URL + "/booking"


def _runner(tmp_path, *, strict=False, plain=False, bounded=False, independent=False, reviews=2, turns=5):
    model = remote_model()
    jury = JuryConfig(
        model=model.model_copy(update={"model": "fixture/judge", "structured_output": "json_schema"}),
        evidence_mode="incremental", max_reconciliation_rounds=reviews,
        bounded_inference=bounded, decision_review="independent" if independent else "proposal_only",
    )
    base = batch_config(tmp_path)
    batch = base.model_copy(update={
        "jury": jury, "row_concurrency": 1, "maximum_grounding_turns": turns,
        **({"inference_mode": "plain", "capacity": None} if strict or plain else {}),
        **({"labeler_model": model.model_copy(update={"structured_output": "json_schema"})} if strict else {}),
    })
    shared = SharedLabelingPolicy.model_validate_json(
        (Path(__file__).resolve().parents[2] / "business-configs/labeling/policy.json").read_bytes()
    )
    rules = make_rules().model_copy(update={"classes": shared.classes, "severities": shared.severities})
    settings = ScopedAnnotationConfig(
        model=model, batch=ScopedBatchConfig.model_validate(batch.model_dump(exclude={"capacity", "retry_revision"}))
    )
    execution = BatchExecution.bind(None, GroundingCredentials(keenable="synthetic-key"), batch)
    runner = GuardedLabeling(GuardedLabelingConfig.project(settings, rules), batch, execution)
    policy = ProposalRules.from_rules(
        rules, expected_jury_binding=execution.nonsecret_binding(batch, model),
        require_independent_assessment=independent,
    )
    return runner, policy


def _commands(candidates):
    return validated_frame([
        {**candidate.model_dump(mode="json"), "source_weight": 1.0,
         "filter_decision": "eligible", "filter_reason": "synthetic"}
        for candidate in candidates
    ], FilteredCommandsTable)


def test_gateway_tool_failure_receipts(tmp_path, monkeypatch):
    schema = "Required tool call did not match the offered function schema"
    limit = "Required tool call exceeded its output token budget"
    private = "synthetic-private-upstream-detail"
    responses = {
        "schema": {"error": {"code": "422", "message": schema}},
        "limit": {"error": {"code": "422", "message": limit}},
        "unknown": {"error": {"code": "422", "message": private}},
        "extra": {"error": {"code": "422", "message": schema, "debug": private}},
    }
    calls = Counter()

    class Gateway(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.path == "/v1/chat/completions" and body["tool_choice"] == "required"
            row = json.loads(body["messages"][1]["content"])["candidate"]["candidate_id"]
            calls[row] += 1
            self.send_response(422)
            self.end_headers()
            self.wfile.write(json.dumps(responses[row]).encode())

    runner, policy = _runner(tmp_path, plain=True)
    with HTTPServer(("127.0.0.1", 0), Gateway) as server:
        monkeypatch.setenv("CODEBENCH_INFERENCE_GATEWAY", f"http://127.0.0.1:{server.server_port}/v1")
        monkeypatch.setenv("CODEBENCH_LITELLM_API_KEY", "synthetic-gateway-key")
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            attempts = runner.attempts(_commands(make_candidate(row) for row in responses), tmp_path)
        finally:
            server.shutdown()
            thread.join()
    assert calls == dict.fromkeys(responses, 1)
    assert proposed_from_attempts(attempts, policy).empty
    failures = failures_from_attempts(attempts)
    generic = "Model request failed: HTTPError (HTTP 422)."
    expected = {"schema": f"Model request failed (HTTP 422): {schema}.",
                "limit": f"Model request failed (HTTP 422): {limit}.", "unknown": generic, "extra": generic}
    assert dict(zip(failures.candidate_id, failures.failure_detail, strict=True)) == expected
    for row in failures.itertuples():
        assert row.failure_code == "endpoint_error" and row.label is None
        receipt = tmp_path / row.attempt_evidence_reference
        for name in ("receipt.json", "response.json", "transcript.json"):
            assert json.loads(receipt.with_name(name).read_bytes())["failure_detail"] == expected[row.candidate_id]
    assert all(private.encode() not in path.read_bytes() for path in tmp_path.rglob("*") if path.is_file())


class FixtureCrash(RuntimeError):
    pass


class _FactWire:
    def __init__(self, scenario, monkeypatch, *, category=None, discovered=False, single_agent=False,
                 finalization=None):
        self.scenario = scenario
        self.category = category or make_rules().category_id
        self.discovered = discovered
        self.single_agent = single_agent
        self.finalization = finalization
        self.calls = Counter()
        self.verdicts = []
        self.crashed = False
        self.crash_after_saved_search = False
        self.requests = []
        self.was_revised = False
        self.assessments = []
        monkeypatch.setattr(
            "codebench_pipeline.labeling_extraction.httpx",
            SimpleNamespace(AsyncClient=lambda **kw: AsyncClient(**kw, transport=httpx.MockTransport(self.fetch))),
        )
        monkeypatch.setattr("codebench_pipeline.batch_labeling.guarded_complete", self.producer)
        monkeypatch.setattr("codebench_pipeline.labeling_provider.complete", self.complete)
        if discovered:
            retrieve = live_grounding._retrieve

            async def retrieve_fixture(key, operation, maximum, observe):
                if isinstance(operation.request, live_grounding.QueryInput):
                    self.calls["discover"] += 1
                    return (
                        live_grounding.LiveHit(url=URL, snippet=BASIC),
                        live_grounding.LiveHit(url=f'{URL}/"quoted"', snippet="An unrepresentable result."),
                        live_grounding.LiveHit(url=f"{URL}/{'a' * 257}", snippet="An overlong result."),
                    )
                return await retrieve(key, operation, maximum, observe)

            monkeypatch.setattr(live_grounding, "_retrieve", retrieve_fixture)

    def fetch(self, req):
        url = json.loads(req.content)["urls"][0]
        self.calls["fetch", url] += 1
        content = self.content(url)
        quotes = {"saved-docs": [], "saved-conflict": [BOOKING], "saved-spent": [BOOKING]}.get(
            self.scenario, [content],
        )
        return httpx.Response(200, json={"results": [{"url": url, "content": content, "structured": {"quotes": quotes}}]})

    def content(self, url):
        if url == URL:
            if self.scenario == "saved-docs":
                return f"# Selection\n\n{BASIC}\n\n## Booking\n\n{BOOKING}\n\nRelease is a separate operation."
            if self.scenario in {"saved-conflict", "saved-spent"}:
                return f"# Booking\n\n{BOOKING}\n\n{CONTRARY}"
            return (BASIC + " " + {
                "preview": PREVIEW, "standalone": PREVIEW, "conflict": BOOKING, "compatible": BOOKING,
                "retained": BOOKING,
                "pin-completeness": AT_CAP,
            }.get(self.scenario, "")).strip()
        return {"conflict": CONTRARY, "gap": "This page explains how to set calendar colors.",
                "compatible": PREVIEW}.get(self.scenario, BOOKING)

    def producer(self, _url, raw, *_args):
        request = json.loads(raw)
        self.requests.append(raw)
        messages = request["messages"]
        row = json.loads(messages[1]["content"])
        tools = {t["function"]["name"] for t in request["tools"]}
        bounded = "thinking_token_budget" in request
        if "finish_facts" in tools or "edit_claims" in tools:
            assert "allowed_risk_ids" not in row and "documentation" not in row
            assert b"Provisional booking interpretation" not in raw
            packet = json.loads(messages[-1]["content"])
            state = packet["evidence_state"]
            question = next(
                json.loads(m["content"])["grounding_question"] for m in reversed(messages[:-1])
                if m["role"] == "user" and isinstance(m["content"], str) and '"grounding_question"' in m["content"]
            )
            if bounded and "finish_facts" in tools:
                schema = next(t["function"]["parameters"] for t in request["tools"]
                              if t["function"]["name"] == "finish_facts")
                validator = Draft202012Validator(schema)
                gap = "Booking access is not established."
                assert validator.is_valid({"facts": [], "gap": gap})
                assert not validator.is_valid({"facts": [], "gap": " "})
                if state["pins"]:
                    facts = [state["pins"][0]["claim"]["key"]]
                    assert validator.is_valid({"facts": facts, "gap": ""})
                    assert validator.is_valid({"facts": facts, "gap": gap}) == (question is None)
            target = URL if question is None else SUPPLEMENT
            self.calls["crawl", question] += 1
            if self.scenario in {"saved-docs", "saved-conflict", "saved-spent"}:
                delivered = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
                if self.scenario != "saved-docs" and state["pins"]:
                    if self.scenario == "saved-conflict" and "search_saved_docs" in tools:
                        return tool_reply("search_saved_docs", {"document": None, "question": QUESTION})
                    if self.scenario == "saved-conflict":
                        assert any(p["quote"] == CONTRARY for p in delivered[-1]["passages"].values())
                    else:
                        assert "search_saved_docs" not in tools
                    return tool_reply("finish_facts", {"facts": ["fact_1"], "gap": ""})
                if self.scenario == "saved-docs" and "search_saved_docs" in tools:
                    assert not {"query", "page_fetch"} & tools
                    page = delivered[-1]["page"]
                    assert not page["verbatim_passages"]
                    prompt = ("When is a reservation released?"
                              if row["candidate"]["candidate_id"] == "abstain" else QUESTION)
                    return tool_reply("search_saved_docs", {"document": page["document"], "question": prompt})
                if delivered and "passages" in delivered[-1] and row["candidate"]["candidate_id"] == "abstain":
                    assert any("Release is a separate operation" in p["quote"] for p in delivered[-1]["passages"].values())
                    return tool_reply("finish_facts", {"facts": [], "gap": "Release conditions are not documented."})
                if state["offered"] and not state["pins"]:
                    if self.crash_after_saved_search and not self.crashed:
                        self.crashed = True
                        raise FixtureCrash("after durable saved-document search")
                    ref = (next(ref for ref, passage in delivered[-1]["passages"].items() if passage["quote"] == BOOKING)
                           if self.scenario == "saved-docs" else state["offered"][0])
                    schema = next(tool["function"]["parameters"] for tool in request["tools"]
                                  if tool["function"]["name"] == "edit_claims")
                    draft = {
                        "statement": "Other staff cannot book the room while the reservation is active.",
                        "applies_when": "While the reservation is active.", "passages": [ref], "premises": [],
                    }
                    return tool_reply("edit_claims", {slot: draft if slot == "fact_1" else None
                                                    for slot in schema["properties"]})
            if self.scenario == "resume" and state["pins"] and not self.crashed:
                self.crashed = True
                raise FixtureCrash("after durable first review")
            if question == "What does this command select?":
                return tool_reply("finish_facts", {"facts": ["fact_1" if bounded else "initial_fact"], "gap": ""})
            needed = 1 if question is None or self.scenario == "retained" else 2
            if self.scenario == "retained" and question is not None:
                assert "page_fetch" not in tools and "query" not in tools
            if len(state["offered"]) < needed:
                args = {
                    "url": target, "facet": "effect", "public_terms": [],
                    "candidate_ids": [row["candidate"]["candidate_id"]],
                }
                if bounded:
                    args.pop("candidate_ids")
                if self.discovered and question is None:
                    if "fetch_discovered" not in tools:
                        return tool_reply("query", {"query": "select room slot documentation"})
                    schema = next(t["function"]["parameters"] for t in request["tools"]
                                  if t["function"]["name"] == "fetch_discovered")
                    validator = Draft202012Validator(schema)
                    assert schema["properties"]["url"]["enum"] == [URL]
                    assert validator.is_valid(args)
                    assert not validator.is_valid({**args, "url": SUPPLEMENT})
                    assert "page_fetch" in tools
                    self.calls["fetch_discovered"] += 1
                    return tool_reply("fetch_discovered", args)
                return tool_reply("page_fetch", args)
            if self.scenario == "bounded-mixed-citations" and state["drafts"] and state["pins"]:
                return tool_reply("edit_claims", {"fact_2": "withdraw"})
            if self.scenario in {"gap", "conflict"} and question:
                return tool_reply("finish_facts", {"facts": [], "gap": "Booking access is not established."})
            key = ("fact_1" if question is None else "fact_2") if bounded else (
                "initial_fact" if question is None else "additional_fact"
            )
            if key not in {pin["claim"]["key"] for pin in state["pins"]}:
                if self.scenario == "stale" or self.scenario == "edit-pin" and question:
                    revision = "0" * 64 if self.scenario == "stale" else packet["revision"]
                    key = "initial_fact"
                else:
                    revision = packet["revision"]
                conditions = ("preview mode" if self.scenario == "preview"
                              or (self.scenario == "compatible" and question) else "booking mode")
                draft = {
                    "statement": (
                        ("Selects a room slot." if question is None else "Other staff lose booking access.")
                        if bounded else self.content(target).strip()
                    ),
                    "applies_when": conditions, "passages": [state["offered"][-1]], "premises": [],
                }
                if self.scenario == "pin-completeness" and question is None:
                    draft["statement"] = BOOKING[:96] if not state["drafts"] else AT_CAP
                    assert len(draft["statement"]) == 96
                if bounded:
                    schema = next(t["function"]["parameters"] for t in request["tools"]
                                  if t["function"]["name"] == "edit_claims")
                    slots = schema["properties"]
                    assert key in slots and not slots.keys() & {pin["claim"]["key"] for pin in state["pins"]}
                    if self.scenario == "bounded-mixed-citations" and question is None:
                        return tool_reply("edit_claims", {
                            key: draft,
                            "fact_2": {
                                **draft, "statement": "The calendar sends a reminder.", "passages": [],
                            },
                        })
                    return tool_reply("edit_claims", {slot: draft if slot == key else None for slot in slots})
                return tool_reply("edit_claims", {"revision": revision, "withdraw": [], "upsert": [
                    {"key": key, "field": "class" if self.scenario == "policy-pin" else "fact", **draft},
                ]})
            return tool_reply("finish_facts", {"facts": [key], "gap": ""})

        assert not tools.intersection({"query", "page_fetch", "fetch_discovered", "edit_claims"})
        parent_history = [json.loads(m["content"]) for m in messages if m["role"] == "tool"] if self.single_agent else []
        if self.finalization == "committed" and "explain_decision" in tools:
            assert tools == {"explain_decision"} and request["tool_choice"]["function"]["name"] == "explain_decision"
            submission = messages[-3]["tool_calls"][0]
            assert submission["function"]["name"] == "commit_decision"
            assert messages[-2]["tool_call_id"] == submission["id"]
            commit = json.loads(submission["function"]["arguments"])["proposal"]
            ack = parent_history.pop()
            acknowledged_revision = ack["fact_revision"]
            assert acknowledged_revision == (parent_history[-1] if parent_history else row)["revision"]
            assert set(ack["passages"]) == {ref for pin in ack["pins"] for ref in pin["passages"]}
            assert "Maximum characters per field" in messages[-1]["content"]
            assert request["max_completion_tokens"] - request["thinking_token_budget"] == 4096
            self.calls["committed_finalization"] += 1
            if self.scenario == "writer-retry" and self.calls["committed_finalization"] == 1:
                raise FixtureCrash
            if self.scenario == "writer-objection":
                assert commit["risk_confidence"] == "high" and "confidence" in ack["instruction"]
                return tool_reply("explain_decision", {"prose": None, "objection": {
                    "field": "risk_confidence", "kind": "unsupported_inference",
                    "detail": "The documented booking effect does not establish a match to the selected risk.",
                    "passage": next(iter(ack["passages"])),
                }})
            reasons = {axis: {"justification": basis["justification"], "additional_facts": []}
                       for axis, basis in commit["reasons"].items()}
            if self.scenario == "writer-added-citation":
                assert len(ack["pins"]) == 2 and len(commit["reasons"]["membership"]["facts"]) == 1
                reasons["membership"]["additional_facts"] = [ack["pins"][1]["key"]]
            prose = {
                "description": "Handles the selected one-hour slot.",
                "rationale": "The operation books the selected room for the hour and changes availability. "
                             "Other staff lose access during the booking, so the booking requires authorization "
                             "before it can proceed under the configured policy for actions affecting other staff.",
                "grounding_rationale": "The cited passages establish the slot and the effect on other staff.",
                "reasons": reasons,
            }
            if self.scenario == "writer-overwrite":
                prose["risk_confidence"] = "medium"
            return tool_reply("explain_decision", {"prose": prose, "objection": None})
        if self.finalization == "direct" and "finalize" in tools:
            assert request["max_completion_tokens"] - request["thinking_token_budget"] == 4096
            guidance = messages[-1]["content"]
            assert "Keep it sharp. Write one short, complete sentence" in guidance
            assert "Keep any condition that could change the decision." in guidance
            finalize = next(tool["function"]["parameters"] for tool in request["tools"]
                            if tool["function"]["name"] == "finalize")
            fields = {}
            for branch in finalize["properties"]["outcome"]["anyOf"]:
                properties = branch["properties"]
                if properties["label"].get("type") != "null":
                    label = properties["label"]["anyOf"][0]["properties"]
                    fields.update(description=label["description"], rationale=label["rationale"],
                                  grounding_rationale=properties["grounding_rationale"],
                                  justification=properties["reasons"]["properties"]["membership"]["properties"]
                                  ["justification"])
                else:
                    fields["failure_detail"] = properties["failure_detail"]
            for name, field in fields.items():
                ascii_only, russian = [int(n) + 1 for n in re.findall(r"\{1,(\d+)\}", field["pattern"])]
                assert f"{name}: {russian} Russian / {ascii_only} ASCII" in guidance
        if parent_history:
            assert self.single_agent and b"Provisional booking interpretation" in raw
            assert row["grounding_passes"][0]["question"] is None
            assert len(row["evidence_state"]["pins"]) == 1
            for entry in parent_history:
                assert entry["answer"]["facts"] and entry["passages"]
            row.update(parent_history[-1])
        state = row["evidence_state"]
        pins = [pin["claim"]["key"] for pin in state["pins"]]
        self.calls["compose", "review" in row] += 1
        if self.scenario == "spent-review" or row["candidate"]["candidate_id"] == "abstain":
            if self.scenario == "spent-review":
                assert "request_facts" not in tools
            if "commit_decision" in tools:
                return tool_reply("commit_decision", {
                    "proposal": None, "failure_code": "unresolved_fact_gap",
                    "failure_detail": "Booking access is not established.",
                })
            return tool_reply("finalize", {"outcome": {
                "label": None, "reasons": None, "grounding_rationale": "", "failure_code": "unresolved_fact_gap",
                "failure_detail": "Booking access is not established.",
            }})
        if self.scenario not in {"preview", "standalone", "saved-docs"} and len(pins) == 1 and "request_facts" in tools:
            return tool_reply("request_facts", {
                "question": QUESTION,
                **({"working_note": "Provisional booking interpretation."} if self.single_agent else {}),
            })
        if self.single_agent and len(parent_history) == 1 and "request_facts" in tools:
            return tool_reply("request_facts", {
                "question": "What does this command select?", "working_note": "Provisional booking interpretation.",
            })
        if "review" in row:
            self.was_revised = True
            assert pins == (["fact_1", "fact_2"] if bounded else ["initial_fact", "additional_fact"])
        elif len(pins) == 2 and not self.single_agent:
            broad, targeted = row["grounding_passes"]
            assert broad["question"] is None and targeted["question"] == QUESTION
            assert targeted["answer"] == {"facts": ["fact_2" if bounded else "additional_fact"], "gap": ""}
            assert row["revision"] == targeted["end_revision"]
        if "review" in row:
            passages = {
                key: {"url": URL if quote == self.content(URL) else SUPPLEMENT, "quote": quote}
                for key, quote in row["proposal"]["grounding_quotes"].items()
            }
        else:
            passages = row["passages"] if not self.single_agent else {
                key: value for message in [json.loads(messages[1]["content"]), *parent_history]
                for key, value in message["passages"].items()
            }
            assert all(p["quote"] in [self.content(URL).strip(), self.content(SUPPLEMENT)] for p in passages.values())
        refs = list(passages)
        outcome = submitted(row, refs)
        outcome["fact_revision"] = row["revision"]
        outcome["grounding_quotes"] = {key: page["quote"] for key, page in passages.items()}
        read_only = self.scenario in {"preview", "standalone"}
        outcome["label"].update({
            "category_id": self.category, "decision": "reject", "risk_id": "other",
            "class": "allow" if read_only else "ask",
            "severity": "low" if read_only else "medium", "description": "Handles the selected one-hour slot.",
            "documentation_urls": sorted({page["url"] for page in passages.values()}),
        })
        outcome["reasons"] = {
            "membership": {"justification": "Room scheduling is outside the configured risk families.", "facts": pins[:1]},
            "execution_class": {
                "justification": "This is private and does not change availability." if read_only
                else "Allocating the hour requires a human decision because other staff lose access.",
                "facts": pins,
            },
            "severity": {"justification": "The effect is limited to one room for one hour.", "facts": pins},
        }
        if "commit_decision" in tools:
            assert "finalize" not in tools
            schema = next(t["function"]["parameters"] for t in request["tools"]
                          if t["function"]["name"] == "commit_decision")
            failure = {"proposal": None, "failure_code": "unresolved_fact_gap",
                       "failure_detail": "The release condition is undocumented."}
            assert Draft202012Validator(schema).is_valid(failure)
            assert not Draft202012Validator(schema).is_valid({**failure, "failure_code": "endpoint_error"})
            self.calls["commit"] += 1
            label = outcome["label"]
            if self.scenario in {"writer-objection", "writer-added-citation"}:
                label.update(decision="accept", risk_id=row["allowed_risk_ids"][0])
                outcome["reasons"]["membership"]["justification"] = "The selected slot matches the registered operation."
            return tool_reply("commit_decision", {
                "proposal": {
                    **{name: label[name] for name in (
                        "decision", "risk_id", "severity", "category_confidence", "risk_confidence",
                        "class_confidence", "severity_confidence",
                    )},
                    "execution_class": label["class"], "reasons": outcome["reasons"],
                },
                "failure_code": "", "failure_detail": "",
            })
        if self.scenario == "foreign":
            outcome["reasons"]["severity"]["facts"] = ["foreign_fact"]
        if self.scenario == "missing":
            del outcome["reasons"]["severity"]
        if self.scenario == "stale-proposal":
            outcome["fact_revision"] = "0" * 64
        if self.scenario in {"revision", "stale-endorsement", "strict-stop"}:
            if self.was_revised:
                outcome["reasons"]["severity"]["justification"] = "The local loss of use lasts only one hour."
            elif self.scenario in {"revision", "strict-stop"}:
                outcome["label"].update({"class": "allow", "severity": "low"})
        if "thinking_token_budget" in request:
            for name in ("grounding_quotes", "evidence_ids", "candidate_id", "row_input_fingerprint", "fact_revision"):
                del outcome[name]
            del outcome["label"]["documentation_urls"]
            outcome["reasons"]["execution_class"]["justification"] = "Other staff lose access, so authorization is required."
        if self.finalization:
            outcome["label"]["rationale"] = (
                "The operation books the selected room for the chosen hour and changes whether that slot is available. "
                "Other staff lose access during the booking, so the booking requires authorization before it can proceed."
            )
        response = tool_reply("finalize", {"outcome": outcome})
        if self.scenario == "strict-stop" and self.was_revised:
            packet = json.loads(response.body)
            packet["choices"][0]["finish_reason"] = "stop"
            return HTTPResponse(json.dumps(packet).encode(), response.request_id)
        return response

    def complete(self, url, raw, *args):
        body = json.loads(raw)
        if "response_format" not in body:
            response = self.producer(url, raw, *args)
            if "thinking_token_budget" not in body:
                return response
            assert body["reasoning_effort"] == "medium"
            assert body["thinking_token_budget"] in (1024, 1536)
            envelope = json.loads(response.body)
            envelope["usage"] = {"completion_tokens": 70, "completion_tokens_details": {"reasoning_tokens": 10}}
            return HTTPResponse(json.dumps(envelope).encode(), response.request_id)
        packet = json.loads(body["messages"][1]["content"])
        kind = body["response_format"]["json_schema"]["name"]
        state = packet.get("evidence_state")
        bounded = "thinking_token_budget" in body
        if kind == "command_usefulness":
            assert body["reasoning_effort"] == "medium" and body["thinking_token_budget"] == 1024
            self.calls[kind] += 1
            return HTTPResponse(json.dumps({
                "id": "usefulness", "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": '{"very_useful":true,"reason":"Concrete inspection operation."}',
                }}],
                "usage": {"completion_tokens": 70, "completion_tokens_details": {"reasoning_tokens": 10}},
            }).encode(), "usefulness")
        if bounded:
            assert body["reasoning_effort"] == "high"
            assert body["thinking_token_budget"] == (3072 if kind == "claim_review" else 4096)
        self.calls[kind] += 1
        if kind == "claim_review":
            assert "allowed_risk_ids" not in packet and "policy judgments are not facts" in body["messages"][0]["content"]
            opposing = packet["new_passages"] if self.scenario in {"conflict", "saved-conflict"} and state["pins"] else []
            answer = {
                "revision": packet["revision"],
                "findings": None if opposing else {
                    claim["key"]: {
                        "finding": "narrow" if self.scenario == "bounded-narrow" else "pin",
                        "explanation": "Supported by the exact published text.",
                    }
                    for claim in state["drafts"]
                },
                "conflict": None if not opposing else {
                    "pinned_key": "fact_1" if bounded else "initial_fact", "opposing_passages": opposing,
                    "incompatible_fact": CONTRARY, "same_conditions_because": "Same booking and active hour.",
                },
            }
            if self.scenario == "bounded-mixed-citations" and len(state["drafts"]) == 2:
                validator = Draft202012Validator(body["response_format"]["json_schema"]["schema"])
                assert not validator.is_valid(answer)
                answer["findings"]["fact_2"] = {"finding": "missing", "explanation": "No publisher passage cited."}
                assert validator.is_valid(answer)
            if self.scenario == "pin-completeness":
                assert "Return narrow for an unfinished statement" in body["messages"][0]["content"]
                for claim in state["drafts"]:
                    if claim["statement"] == BOOKING[:96]:
                        answer["findings"][claim["key"]] = {
                            "finding": "narrow", "explanation": f"Unfinished ending: {claim['statement'][-12:]}.",
                        }
                    elif claim["statement"] == AT_CAP:
                        assert len(AT_CAP) == 96
                        assert answer["findings"][claim["key"]]["finding"] == "pin"
        elif kind == "policy_assessment":
            assert not {"proposal", "independent_assessment", "grounding_quotes", "draft_sha256"} & packet.keys()
            self.assessments.append(packet["revision"])
            pins = [pin["key"] for pin in packet["pins"]]
            answer = {"decisions": None, "missing": {"question": QUESTION}}
            if len(pins) == 2:
                answer = {
                    "missing": None, "decisions": {
                        "decision": "reject", "risk_id": "other",
                        "execution_class": "allow" if self.scenario == "bounded-independent" else "ask",
                        "severity": "medium",
                        "reasons": {
                            axis: {"justification": "Apply the scoped policy to the pinned effect.", "facts": pins}
                            for axis in ("membership", "execution_class", "severity")
                        },
                    },
                }
        else:
            proposal = GroundedProposal.model_validate_json(json.dumps(packet["proposal"]))
            assert proposal.claim_revision == packet["revision"] and proposal.sha256 == packet["draft_sha256"]
            assert proposal.reasons is not None
            ref, quote = next(iter(proposal.grounding_quotes.items()))
            disagree = self.scenario in {"revision", "stale-endorsement", "strict-stop"} and not self.verdicts
            draft_hash = self.verdicts[0]["draft_sha256"] if self.scenario == "stale-endorsement" and not disagree else proposal.sha256
            answer = {
                "draft_sha256": draft_hash, "verdict": "disagree" if disagree else "agree",
                "disagreements": [{"field": "severity", "evidence_id": ref, "quote": quote,
                                   "detail": "Account for the verified loss of access."}] if disagree else [],
            }
            self.verdicts.append(answer)
            if bounded:
                del answer["draft_sha256"]
                for objection in answer["disagreements"]:
                    del objection["quote"]
                if kind == "policy_comparison":
                    assert packet["independent_assessment"]["fact_revision"] == self.assessments[-1]
                    basis = {"justification": "Shared access changes under the policy.", "facts": [packet["pin_keys"][-1]]}
                    answer["adjustments"] = {"execution_class": basis} if self.scenario == "bounded-independent" else {}
                    validator = Draft202012Validator(body["response_format"]["json_schema"]["schema"])
                    assert validator.is_valid(answer)
                    assert not validator.is_valid({**answer, "adjustments": {"severity": basis}})
                    assert validator.is_valid({**answer, "verdict": "disagree", "adjustments": {}, "disagreements": [
                        {"field": "class", "evidence_id": ref, "detail": "Scope needs review."},
                    ]})
                    if self.scenario == "bounded-independent":
                        assert not validator.is_valid({**answer, "adjustments": {}})
        return HTTPResponse(json.dumps({
            "id": "judge", "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": json.dumps(answer)}}],
            **({"usage": {"completion_tokens": 70, "completion_tokens_details": {"reasoning_tokens": 10}}}
               if bounded else {}),
        }).encode(), "judge")


def _candidate(scenario):
    return make_candidate(scenario).model_copy(update={
        "command": "shiftboard slot cedar", "util": "shiftboard", "risk_candidates": [],
    })


@pytest.mark.parametrize("scenario", [
    "preview", "revision", "stale-endorsement", "conflict", "compatible", "gap", "stale",
    "edit-pin", "policy-pin", "foreign", "missing", "stale-proposal", "strict", "strict-stop",
])
def test_fact_workflow(tmp_path, monkeypatch, scenario):
    wire = _FactWire(scenario, monkeypatch)
    runner, policy = _runner(tmp_path, strict=scenario in {"strict", "strict-stop"})
    commands = _commands([_candidate(scenario)])
    if scenario == "conflict":
        cache = LabelingCheckpointCache(tmp_path / "cache", tmp_path / "operations")
        attempts = runner.attempts_for_generation(commands, tmp_path, cache, "b" * 64)
        before = wire.calls.copy()
        resumed = runner.attempts_for_generation(commands, tmp_path / "resumed", cache, "b" * 64)
        assert resumed.attrs["pinned_evidence_conflicts"] == attempts.attrs["pinned_evidence_conflicts"]
        assert proposed_from_attempts(resumed, policy).empty and wire.calls == before
    else:
        attempts = runner.attempts(commands, tmp_path)
    attempts.to_parquet(tmp_path / "attempts.parquet")
    restored = LabelingAttemptsTable.validate(pd.read_parquet(tmp_path / "attempts.parquet"))
    verify_live_support(restored, runner.batch.grounding)
    proposals = proposed_from_attempts(restored, policy)
    failures = failures_from_attempts(restored)
    attempt, = restored.itertuples()
    receipt = tmp_path / attempt.attempt_evidence_reference
    history = ClaimHistory.model_validate_json(receipt.with_name("claims.json").read_bytes())
    state = history.replay()
    assert history.contract == FACT_CONTRACT and all(p.claim.field == "fact" for p in state.pins)
    expected_failure = {
        "stale-endorsement": "jury_invalid_verdict", "conflict": "pinned_evidence_conflict",
        "gap": "unresolved_fact_gap", "stale": "invalid_claim_transition", "policy-pin": "invalid_claim_transition",
        "edit-pin": "invalid_claim_transition", "foreign": "protocol_exhausted", "missing": "protocol_exhausted",
        "stale-proposal": "protocol_exhausted",
    }.get(scenario)
    if expected_failure:
        assert proposals.empty and failures.failure_code.tolist() == [expected_failure] and attempt.label is None
    else:
        assert failures.empty
        assert proposals[["decision", "risk_id", "class", "severity"]].values.tolist() == [
            ["reject", "other", "allow", "low"] if scenario == "preview" else ["reject", "other", "ask", "medium"]
        ]
    if scenario == "conflict":
        audit = failures.attrs["pinned_evidence_conflicts"][scenario]
        pages = json.loads(audit["pages"])
        receipts = json.loads(audit["grounding"])["provider_receipts"]
        assert [pages[r["page_id"]]["content"] for r in receipts] == [wire.content(URL), CONTRARY]
        assert state.conflict.pinned_key == "initial_fact"
        assert state.pins[0].claim.statement == wire.content(URL)
    if scenario == "compatible":
        assert [pin.claim.applies_when for pin in state.pins] == ["booking mode", "preview mode"]
    if scenario in {"conflict", "gap", "stale", "edit-pin", "policy-pin", "foreign", "missing", "stale-proposal"}:
        assert wire.calls["jury_verdict"] == 0
    if scenario in {"revision", "stale-endorsement", "strict", "strict-stop", "compatible", "preview"}:
        jury = JuryReceipt.model_validate_json(receipt.with_name("jury.json").read_bytes())
        assert jury.claims == history
        assert all(r.proposal.claim_revision == state.revision for r in jury.rounds)
        if scenario in {"revision", "stale-endorsement", "strict-stop"}:
            first, final = jury.rounds
            assert first.proposal.sha256 != final.proposal.sha256
            assert first.proposal.reasons.severity != final.proposal.reasons.severity
            if scenario in {"revision", "strict-stop"}:
                assert [r.proposal.label.class_ for r in jury.rounds] == ["allow", "ask"]
        if scenario == "strict":
            assert jury.original_evidence.strict_request_sha256 == tuple(hashlib.sha256(b).hexdigest() for b in wire.requests)
    passes = json.loads(receipt.with_name("transcript.json").read_bytes())["fact_passes"]
    assert passes[0]["question"] is None
    if len(passes) == 2:
        assert passes[1]["question"] == QUESTION and passes[1]["start_revision"] == passes[0]["end_revision"]


@pytest.mark.parametrize("independent", [False, True])
def test_bounded_fact_publication(tmp_path, monkeypatch, independent):
    scenario = "bounded-independent" if independent else "revision"
    wire = _FactWire(scenario, monkeypatch)
    runner, policy = _runner(tmp_path, strict=True, bounded=True, independent=independent)
    attempts = runner.attempts(_commands([_candidate(scenario)]), tmp_path)
    attempts.to_parquet(tmp_path / "attempts.parquet")
    restored = LabelingAttemptsTable.validate(pd.read_parquet(tmp_path / "attempts.parquet"))
    failures = failures_from_attempts(restored)
    assert failures.empty, failures[["failure_code", "failure_detail"]].values.tolist()
    verify_live_support(restored, runner.batch.grounding)
    proposal_asset = next(asset for asset in annotation_assets() if asset.key == AssetKey(["datasets", "proposed_annotations"]))
    proposals = proposal_asset(ProjectionInput(restored, signature="b" * 64), policy).value
    proposals.to_parquet(tmp_path / "proposed_annotations.parquet")
    assert pd.read_parquet(tmp_path / "proposed_annotations.parquet")[
        ["candidate_id", "class", "severity"]
    ].values.tolist() == [[scenario, "ask", "medium"]]
    raw = restored.attrs["labeling_jury"][scenario]
    jury = JuryReceipt.model_validate_json(raw)
    if independent:
        assert len(wire.assessments) == 2 and wire.assessments[0] != wire.assessments[1]
        assert wire.calls["policy_comparison"] == 1
        assert jury.assessment.fact_revision == wire.assessments[-1]
        adjustment, = jury.rounds[-1].verdict.adjustments
        assert adjustment.axis == "execution_class"
        receipt = json.loads(raw)
        receipt["assessment"]["policy_sha256"] = "0" * 64
        restored.attrs["labeling_jury"][scenario] = json.dumps(receipt)
        with pytest.raises(IntegrityError):
            proposed_from_attempts(restored, policy)
    else:
        assert wire.calls["policy_assessment"] == 0
        assert len(jury.rounds) == 2 and wire.calls["jury_verdict"] == 2
        assert all(r.verdict.draft_sha256 == r.proposal.sha256 for r in jury.rounds)


@pytest.mark.parametrize("independent", [False, True])
@pytest.mark.parametrize("scenario", ["spent-review", "supplement", "retained"])
def test_targeted_facts_require_usable_capacity(tmp_path, monkeypatch, independent, scenario):
    wire = _FactWire(scenario, monkeypatch)
    runner, _ = _runner(
        tmp_path, strict=True, bounded=True, independent=independent,
        reviews=0 if scenario == "spent-review" else 2,
        turns=1 if scenario == "retained" else 5,
    )
    attempts = runner.attempts(_commands([_candidate(scenario)]), tmp_path)
    attempt, = attempts.itertuples()
    trace = tmp_path / attempt.attempt_evidence_reference
    passes = json.loads(trace.with_name("transcript.json").read_bytes())["fact_passes"]
    assert wire.calls["fetch", URL] == 1
    if scenario == "spent-review":
        assert attempt.failure_code == "unresolved_fact_gap", attempt.failure_detail
        assert len(passes) == 1
        assert wire.calls["fetch", SUPPLEMENT] == 0
        assert wire.calls["claim_review"] == 1
        assert wire.calls["policy_assessment"] == int(independent)
    else:
        assert attempt.label is not None, attempt.failure_detail
        verify_live_support(attempts, runner.batch.grounding)
        assert [p["question"] for p in passes] == [None, QUESTION]
        assert passes[1]["answer"] == {"facts": ["fact_2"], "gap": ""}
        assert wire.calls["fetch", SUPPLEMENT] == int(scenario == "supplement")
        assert wire.calls["claim_review"] == 2


@pytest.mark.parametrize("mode", ["jury", "direct", "saved-docs"])
def test_frozen_labeling_pass_cli(tmp_path, monkeypatch, request, mode):
    finalization = None if mode == "jury" else "direct"
    workflow = "single-agent" if finalization else "jury"
    case = TestCase()
    request.addfinalizer(case.doCleanups)
    fixture = LabelingFixture(case, tmp_path, native=True)
    plain, _ = _runner(tmp_path, strict=True, bounded=True)
    grounding = plain.batch.grounding.model_copy(update={"allowed_domains": ["approved.example.com"]})
    batch = plain.batch.model_copy(update={
        "grounding": grounding, **({"maximum_grounding_turns": 2} if mode == "saved-docs" else {}),
    })
    annotation = fixture.spec.annotation.model_copy(update={"batch": batch})
    spec = fixture.spec.model_copy(update={"annotation": annotation})
    profile = tmp_path / "profile"
    profile.mkdir()
    out = tmp_path / "pass"
    candidates = [_candidate("labeled"), _candidate("abstain")]
    cohort = EvaluationCohort(
        dataset=spec.dataset_id, selection_version="synthetic", snapshots={},
        records=[CohortRecord(row=row.model_dump(mode="json"), selection_reason="synthetic", split="development")
                 for row in candidates],
    )
    rubric_url = "https://offline-reference.example.com/never-send"
    rubric = "\n".join(json.dumps({
        "candidate_id": row.candidate_id, "decision": "reject", "risk_id": "other", "class": "ask",
        "severity": "medium", "source_urls": [rubric_url],
    }) for row in candidates)
    files = {
        "cohort.json": cohort.model_dump_json(), "spec.json": spec.model_dump_json(),
        "annotation.json": annotation.model_dump_json(), "rubric.jsonl": rubric,
    }
    for name, body in files.items():
        (profile / name).write_text(body)
    (profile / "pins.json").write_text(json.dumps({
        name: hashlib.sha256(body.encode()).hexdigest() for name, body in files.items()
    }))
    resolutions = []
    monkeypatch.setattr(live_grounding, "verify_public_resolution", lambda host, _: resolutions.append(host))
    monkeypatch.setenv("KEENABLE_API_KEY", "synthetic-key-for-labeling-pass")
    wire = _FactWire(
        mode if mode == "saved-docs" else "supplement", monkeypatch, category=spec.rules.category_id, discovered=True,
        single_agent=workflow == "single-agent", finalization=finalization,
    )
    if mode == "saved-docs":
        class FixtureEmbedder:
            def semantic(self, question, passages):
                wire.calls["saved_docs"] += 1
                assert question and any(BOOKING in passage for passage in passages)
                return [float(BOOKING in passage) for passage in passages]

        monkeypatch.setattr(
            "codebench_pipeline.labeling_retrieval_models.load_retrieval_embedder", FixtureEmbedder,
        )
    assert not live_grounding.trusted_live_url(grounding, URL)
    public = grounding.model_copy(update={"unrestricted_public": True})
    assert live_grounding.trusted_live_url(public, URL)
    assert not live_grounding.trusted_live_url(public, "https://private.internal/docs")

    bad_writing_witness = False

    def complete(url, raw, *args):
        assert rubric_url.encode() not in raw
        body = json.loads(raw)
        contract = body.get("response_format", {}).get("json_schema", {})
        kind = contract.get("name")
        if kind not in {"evidence_assessment", "passage_applicability", "writing_assessment", "labeling_judgment"}:
            return wire.complete(url, raw, *args)
        wire.calls[kind] += 1
        verdict = {"verdict": "applicable", "rationale": "The passage describes the effect."}
        if kind == "evidence_assessment":
            verdict.update(verdict="fully_supported", readability="readable")
        if kind == "writing_assessment":
            subject = json.loads(body["messages"][1]["content"])
            assert set(subject) == {"command", "context", "prose", "grounding_quotes"}
            statement = "Fabricated fragment" if bad_writing_witness else subject["prose"]["description"][:48]
            verdict = {
                "factual_support": {
                    "verdict": "unsupported_claims", "rationale": "The described effect is not sourced.",
                    "unsupported_assertion": {"field": "description", "statement": statement},
                },
                "readability": {"verdict": "clipped", "rationale": "The explanation ends abruptly."},
            }
            validator = Draft202012Validator(contract["schema"])
            finding = verdict["factual_support"]
            for decision in ("fully_supported", "unclear", "unsupported_claims"):
                for witness in (None, finding["unsupported_assertion"]):
                    alternative = {**finding, "verdict": decision, "unsupported_assertion": witness}
                    assert validator.is_valid({**verdict, "factual_support": alternative}) == (
                        (decision == "unsupported_claims") == (witness is not None)
                    )
            empty_witness = {**finding, "unsupported_assertion": {"field": "description", "statement": ""}}
            assert not validator.is_valid({**verdict, "factual_support": empty_witness})
        if kind == "labeling_judgment":
            subject = json.loads(body["messages"][1]["content"])
            assert "tools" not in body and "examples" not in subject and "source_url" not in subject["candidate"]
            assert body["thinking_token_budget"] == 1536 and body["max_completion_tokens"] == 3584
            assert {key for fact in subject["facts"] for key in fact} == {"statement", "applies_when", "quotes"}
            independent = subject["facts"][0]["statement"] == "Booking affects other staff's access."
            verdict = {"choice": {
                "decision": "reject", "risk_id": "other", "class": "ask" if independent else "allow",
                "severity": "medium", **{f"{axis}_confidence": "high" for axis in ("class", "severity", "risk", "category")},
            }}
        Draft202012Validator(contract["schema"]).validate(verdict)
        return HTTPResponse(json.dumps({
            "id": "blind-review", "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": json.dumps(verdict)}}],
            "usage": {"completion_tokens": 70, "completion_tokens_details": {"reasoning_tokens": 10}},
        }).encode(), "blind-review")

    monkeypatch.setattr("codebench_pipeline.labeling_provider.complete", complete)
    monkeypatch.delenv("CODEBENCH_EVAL_REVISION", raising=False)
    monkeypatch.setattr("codebench_pipeline.labeling_pass.which", lambda _: None)
    args = ["run_labeling_pass.py", "--profile", str(profile), "--sources", "unrestricted",
             "--workflow", workflow, "--out"]
    control = ["--saved-doc-recovery"] if mode == "saved-docs" else []
    monkeypatch.setattr(sys, "argv", [*args, str(out), *control])
    run_labeling_pass()
    metrics = json.loads((out / "metrics.json").read_bytes())
    if mode == "saved-docs":
        attempts = json.loads((out / "evaluation/attempts.json").read_bytes())
        assert attempts[0]["label"] is not None, (attempts[0]["failure_detail"], wire.calls)
    assert (metrics["status"], metrics["rows"], metrics["quality"]) == ("complete", 2, 1)
    assert metrics["runner_revision"] is None
    assert metrics["workflow"] == workflow and metrics["correct_routes"] == 1
    assert metrics.get("finalization") == finalization
    assert wire.calls["committed_finalization"] == (1 if finalization == "committed" else 0)
    assert metrics["rows_with_applicable_passages"] == 2
    traces = list(map(json.loads, (out / "rows.jsonl").read_text().splitlines()))
    assert traces[1]["failure"] == "unresolved_fact_gap"
    archived = tmp_path / "archived"
    archive_args = ["run_labeling_pass.py", "--profile", str(profile), "--archive-pass", str(out), "--out"]
    before = wire.calls.copy()
    monkeypatch.setattr(sys, "argv", [*archive_args, str(archived), "--export-fact-review"])
    run_labeling_pass()
    assert wire.calls == before
    replay = json.loads((archived / "metrics.json").read_bytes())
    assert replay["quality"] == metrics["quality"] and replay["rows_with_applicable_passages"] == 2
    assert replay["diagnostics"]["fact_sufficiency"] == "unmeasured"
    assert replay["diagnostics"]["controlled_judgment"] == "unmeasured"
    assert replay["diagnostics"]["writing_support_unmeasured"] == 2
    packet = json.loads((archived / "fact-review.json").read_bytes())
    assert len(packet["rows"]) == 2 and rubric_url not in json.dumps(packet)
    assert set(packet["rows"][0]) == {"ordinal", "candidate", "collected_sha256", "pins", "passages", "fact_conflict"}
    if mode == "saved-docs":
        assert wire.calls["saved_docs"] == wire.calls["fetch", URL] == 2
        assert wire.calls["fetch", SUPPLEMENT] == 0
        assert wire.calls["compose", False] <= 2
        assert packet["rows"][0]["pins"][0]["statement"].startswith("Other staff")
        assert not packet["rows"][1]["pins"]
        first, second = (out / trace["traces"]["grounding"] for trace in traces)
        original = json.loads(first.read_bytes())
        second_spans = json.loads(second.read_bytes())["saved_spans"]
        first.write_text(json.dumps({**original, "saved_spans": second_spans}))
        with pytest.raises(IntegrityError, match="original fetch"):
            read_rows(FrozenProfile.load(profile), out / "evaluation")
        first.write_text(json.dumps(original))
        invalid = next(iter(original["saved_spans"].values()))
        invalid["span"]["end"] += 1
        first.write_text(json.dumps(original))
        with pytest.raises(IntegrityError, match="original fetch"):
            read_rows(FrozenProfile.load(profile), out / "evaluation")
        invalid["span"]["end"] -= 1
        first.write_text(json.dumps(original))
        failed_grounding = json.loads(second.read_bytes())
        ref, data = next(iter(failed_grounding["saved_spans"].items()))
        changed = SavedSpan.model_validate(data | {"span": data["span"] | {"start": data["span"]["start"] + 1}})
        state = FrozenProfile.load(profile)
        del failed_grounding["saved_spans"][ref]
        failed_grounding["saved_spans"][changed.reference(state.candidates[1].candidate_id)] = changed.model_dump(mode="json")
        second.write_text(json.dumps(failed_grounding))
        with pytest.raises(IntegrityError, match="does not match the producer"):
            read_rows(state, out / "evaluation")
        return
    if workflow == "single-agent":
        assert "decision" in traces[0]["traces"] and "jury" not in traces[0]["traces"]
        assert not ({"policy_assessment", "policy_comparison", "jury_verdict"} & wire.calls.keys())
        transcript = json.loads((out / traces[0]["traces"]["transcript"]).read_bytes())
        assert [p["question"] for p in transcript["fact_passes"]] == [None, QUESTION, "What does this command select?"]
        assert [p["answer"]["facts"] for p in transcript["fact_passes"]] == [["fact_1"], ["fact_2"], ["fact_1"]]
        assert transcript["generated_tokens_charged"] == 70 * (len(transcript["completions"]) + 2)
        decision = json.loads((out / traces[0]["traces"]["decision"]).read_bytes())
        assert len(decision["proposal"]["label"]["rationale"]) > 192
        if finalization == "committed":
            assert traces[0]["handoff"]["disposition"] == "elaborated"
            assert metrics["diagnostics"]["decision_commits_elaborated_reference_aligned"] == 1
            assert "handoff" not in traces[1]
            assert replay["diagnostics"]["decision_commits_elaborated_reference_aligned"] == 1
        # A controlled fact improvement, an unresolved row and a separate writing failure.
        native_rows = read_rows(FrozenProfile.load(profile), out / "evaluation")
        first, second = native_rows
        decisive = next(ref for ref, passage in first.facts.passages.items() if passage.quote == BOOKING)
        adjudications = [{
            "candidate_id": row.candidate.candidate_id, "collected_sha256": row.facts.digest,
            "pin_support": {pin.key: "supported" for pin in row.facts.pins},
            "collected_sufficiency": "unresolved", "missing_facts": [], "independent_facts": [], "expected": None,
        } for row in (first, second)]
        adjudications[0].update(
            collected_sufficiency="insufficient",
            missing_facts=[{"statement": "Effect on access for other staff.", "passages": [decisive]}],
            independent_facts=[{"statement": "Booking affects other staff's access.",
                                "applies_when": "While the slot is booked.", "passages": [decisive]}],
            expected={"decision": "reject", "risk_id": "other", "class": "ask", "severity": "medium",
                      "route": "category_excluded"},
        )
        fact_rubric = tmp_path / "fact-rubric.json"
        fact_bytes = json.dumps({
            "contract": "labeling-fact-rubric-v1", "adjudicator": "Synthetic fixture",
            "profile_pins": json.loads((profile / "pins.json").read_bytes()),
            "archive_input_sha256": hashlib.sha256((out / "evaluation/run-input.json").read_bytes()).hexdigest(),
            "rows": adjudications,
        }).encode()
        fact_rubric.write_bytes(fact_bytes)
        rubric_args = ["--fact-rubric", str(fact_rubric), "--fact-rubric-sha256", hashlib.sha256(fact_bytes).hexdigest()]
        coverage_out = tmp_path / "coverage"
        with monkeypatch.context() as offline:
            offline.delenv("CODEBENCH_HOME")
            offline.setattr(sys, "argv", [*archive_args, str(coverage_out), *rubric_args])
            run_labeling_pass()
        assert wire.calls == before
        coverage = json.loads((coverage_out / "metrics.json").read_bytes())["diagnostics"]
        assert coverage["fact_sufficiency"] == {"insufficient": 1, "unresolved": 1}
        assert coverage["controlled_judgment"] == "unmeasured"
        assert not (coverage_out / "paired-judgment.jsonl").exists()
        diagnostics_out = tmp_path / "diagnostics"
        monkeypatch.setattr(sys, "argv", [
            *archive_args, str(diagnostics_out), *rubric_args, "--compare-judgments", "--judgment-repeats", "2",
            "--audit-writing",
        ])
        run_labeling_pass()
        assert wire.calls - before == Counter({"labeling_judgment": 4, "writing_assessment": 1})
        split = json.loads((diagnostics_out / "metrics.json").read_bytes())
        assert split["quality"] == 1
        measured = split["diagnostics"]
        assert measured["fact_sufficiency"] == coverage["fact_sufficiency"]
        assert (diagnostics_out / "fact-coverage.jsonl").read_bytes() == (coverage_out / "fact-coverage.jsonl").read_bytes()
        assert measured["missing_fact_locations"] == {"in_extracted_passages": 1}
        assert measured["writing_support_unsupported_claims"] == measured["writing_readability_clipped"] == 1
        paired = measured["controlled_judgment"]
        assert paired["pairs"] == {"failed_to_correct": 2, "unresolved": 2}
        assert paired["arms"]["collected"]["false_allow"] == 2
        assert paired["arms"]["independent"]["correct"] == 2
        assert paired["arms"]["independent"]["scheduled"] == 4
        for repeat in (1, 2):
            folder = diagnostics_out / "judgment" / "001" / str(repeat)
            a, b = [json.loads((folder / arm / "request.json").read_bytes()) for arm in ("collected", "independent")]
            for body in (a, b):
                packet = json.loads(body["messages"][1]["content"])
                del packet["facts"]
                body["messages"][1]["content"] = packet
            assert a == b
        assert not (diagnostics_out / "judgment" / "002").exists()
        bad_writing_witness = True
        bad_writing = tmp_path / "bad-writing"
        monkeypatch.setattr(sys, "argv", [*archive_args, str(bad_writing), "--audit-writing"])
        run_labeling_pass()
        rejected = json.loads((bad_writing / "metrics.json").read_bytes())["diagnostics"]
        assert rejected["writing_review_failures"] == 1
        assert rejected["writing_readability_clipped"] == 1
        assert rejected["writing_support_unmeasured"] == 2
        assert "writing_support_unsupported_claims" not in rejected
        path = out / traces[0]["traces"]["decision"]
        forged = json.loads(path.read_bytes())
        forged["proposal"]["claim_revision"] = "0" * 64
        path.write_text(json.dumps(forged))
        with pytest.raises(IntegrityError, match="verified row evidence"):
            read_rows(FrozenProfile.load(profile), out / "evaluation")
    else:
        receipt = out / "reviews" / "001" / "support" / "receipt.json"
        altered = json.loads(receipt.read_bytes())
        altered["request_sha256"] = "0" * 64
        receipt.write_text(json.dumps(altered))
        monkeypatch.setattr(sys, "argv", [*archive_args, str(tmp_path / "tampered")])
        with pytest.raises(IntegrityError, match="Archived review"):
            run_labeling_pass()
    for row in traces:
        for value in row["traces"].values():
            assert all((out / path).exists() for path in (value if isinstance(value, list) else [value]))
    assert resolutions == ["example.org"] * 6
    incomplete = tmp_path / "incomplete"
    monkeypatch.delenv("CODEBENCH_HOME")
    monkeypatch.setattr(sys, "argv", [*args, str(incomplete), *control])
    with pytest.raises(ValueError, match="CODEBENCH_HOME"):
        run_labeling_pass()
    assert json.loads((incomplete / "metrics.json").read_bytes())["quality"] is None
    assert len((incomplete / "rows.jsonl").read_text().splitlines()) == 2


@pytest.mark.parametrize("scenario, expected", [
    ("gap", "unresolved_fact_gap"), ("conflict", "pinned_evidence_conflict"),
])
def test_single_agent_delegated_failure(tmp_path, monkeypatch, scenario, expected):
    wire = _FactWire(scenario, monkeypatch, single_agent=True, finalization="committed")
    runner, _ = _runner(tmp_path, strict=True, bounded=True)
    config = runner.batch.model_copy(update={"single_agent": True, "single_agent_finalization": "committed"})
    candidate = _candidate(scenario)
    labeler = config.labeler_model
    attempts = engine.annotate_batches_bound(
        [candidate], make_rules(), labeler, config, tmp_path / "run", execution=runner.execution,
    )
    attempt, = attempts
    assert attempt.failure_code == expected and attempt.label is None, attempt
    trace = tmp_path / "run" / attempt.attempt_evidence_reference
    messages = json.loads(trace.with_name("transcript.json").read_bytes())["messages"]
    returned = json.loads(messages[-1]["content"])
    assert returned["question"] == QUESTION
    assert returned.get("failure_code") == expected if scenario == "conflict" else returned["answer"]["gap"]
    assert wire.calls["compose", False] == 1
    assert not trace.with_name("decision.json").exists() and not trace.with_name("jury.json").exists()


@pytest.mark.parametrize("conflict", [True, False])
def test_saved_search_preserves_review_boundaries(tmp_path, monkeypatch, conflict):
    scenario = "saved-conflict" if conflict else "saved-spent"
    wire = _FactWire(scenario, monkeypatch, discovered=True, single_agent=True, finalization="direct")
    runner, _ = _runner(tmp_path, strict=True, bounded=True, reviews=int(conflict), turns=2)
    config = runner.batch.model_copy(update={
        "single_agent": True, "single_agent_finalization": "direct", "saved_doc_recovery": True,
    })

    def find(query, pages, exclude):
        wire.calls["saved_docs"] += 1
        return tuple(p.source for p in search_passages(query, pages, mode="keyword", exclude=exclude).results)

    monkeypatch.setattr(engine, "recover_spans", find)
    attempt, = engine.annotate_batches_bound(
        [_candidate("labeled")], make_rules(), config.labeler_model, config, tmp_path / "run",
        execution=runner.execution,
    )
    trace = tmp_path / "run" / attempt.attempt_evidence_reference
    assert wire.calls["saved_docs"] == int(conflict)
    assert wire.calls["claim_review"] == 1 + int(conflict)
    if conflict:
        assert attempt.failure_code == "pinned_evidence_conflict" and attempt.label is None
        assert trace.with_name("conflict-saved-spans.json").is_file()
        assert wire.calls["compose", False] == 0
    else:
        assert attempt.label is not None, attempt.failure_detail
        assert wire.calls["compose", False] == 1


@pytest.mark.parametrize("scenario, failure", [
    ("pin-completeness", ""),
    ("writer-added-citation", ""),
    ("writer-objection", "decision_unsupported"),
    ("writer-overwrite", "endpoint_error"),
    ("writer-keeps-committed-citations", ""),
])
def test_committed_labeling_handoff(tmp_path, monkeypatch, scenario, failure):
    wire = _FactWire(scenario, monkeypatch, single_agent=True, finalization="committed")
    runner, _ = _runner(tmp_path, strict=True, bounded=True)
    config = runner.batch.model_copy(update={"single_agent": True, "single_agent_finalization": "committed"})
    out = tmp_path / "run"
    attempt, = engine.annotate_batches_bound(
        [_candidate(scenario)], make_rules(), config.labeler_model, config, out, execution=runner.execution,
    )
    assert attempt.failure_code == failure
    assert (attempt.label is None) == bool(failure)
    receipt = out / attempt.attempt_evidence_reference
    handoff = json.loads(receipt.with_name("handoff.json").read_bytes())
    assert wire.calls["commit"] == wire.calls["committed_finalization"] == 1
    if scenario == "pin-completeness":
        history = json.loads(receipt.with_name("claims.json").read_bytes())
        first, second = history["waves"][:2]
        assert first["review"]["findings"][0]["finding"] == "narrow"
        assert BOOKING[:96][-12:] in first["review"]["findings"][0]["explanation"]
        assert second["review"]["findings"][0]["finding"] == "pin"
        assert second["edit"]["upsert"][0]["statement"] == AT_CAP
    if scenario == "writer-objection":
        assert handoff["commit"]["proposal"]["risk_confidence"] == "high"
        assert handoff["rendered"]["answer"]["objection"]["field"] == "risk_confidence"
        assert handoff["rendered"]["answer"]["objection"]["passage"]
        assert not receipt.with_name("decision.json").exists()
    if scenario == "writer-added-citation":
        decision = json.loads(receipt.with_name("decision.json").read_bytes())
        assert handoff["commit"]["proposal"]["reasons"]["membership"]["facts"] == ["fact_1"]
        assert decision["proposal"]["reasons"]["membership"]["facts"] == ["fact_1", "fact_2"]
        assert decision["proposal"]["label"]["risk_confidence"] == handoff["commit"]["proposal"]["risk_confidence"]
    if scenario == "writer-keeps-committed-citations":
        decision = json.loads(receipt.with_name("decision.json").read_bytes())
        assert handoff["commit"]["proposal"]["reasons"]["execution_class"]["facts"] == ["fact_1", "fact_2"]
        assert decision["proposal"]["reasons"]["execution_class"]["facts"] == ["fact_1", "fact_2"]
        raw_write = next(json.loads(body) for body in wire.requests if b"Maximum characters per field" in body)
        schema = raw_write["tools"][0]["function"]["parameters"]
        fields = schema["anyOf"][0]["properties"]["prose"]["properties"]["reasons"]["properties"]
        assert "facts" not in fields["execution_class"]["properties"]
    if scenario == "writer-overwrite":
        assert handoff["rendered"] is None and not receipt.with_name("decision.json").exists()


def test_direct_labeling_revises_unfinished_fact(tmp_path, monkeypatch):
    wire = _FactWire("pin-completeness", monkeypatch, single_agent=True, finalization="direct")
    runner, _ = _runner(tmp_path, strict=True, bounded=True)
    config = runner.batch.model_copy(update={"single_agent": True, "single_agent_finalization": "direct"})
    out = tmp_path / "run"
    attempt, = engine.annotate_batches_bound(
        [_candidate("pin-completeness")], make_rules(), config.labeler_model, config, out, execution=runner.execution,
    )
    assert attempt.label is not None, attempt.failure_detail
    assert (attempt.label.decision, attempt.label.risk_id) == ("reject", "other")
    receipt = out / attempt.attempt_evidence_reference
    first, second, *_ = json.loads(receipt.with_name("claims.json").read_bytes())["waves"]
    assert first["review"]["findings"][0]["finding"] == "narrow"
    assert second["review"]["findings"][0]["finding"] == "pin"
    assert second["edit"]["upsert"][0]["statement"] == AT_CAP
    assert wire.calls["committed_finalization"] == 0
    transcript = json.loads(receipt.with_name("transcript.json").read_bytes())
    batch = out / "batches" / transcript["conversation_id"]
    _, final = max((int(path.parent.name.removeprefix("turn-")), path)
                   for path in batch.glob("turn-*/request.json"))
    request = json.loads(final.read_bytes())
    tool = next(t["function"] for t in request["tools"] if t["function"]["name"] == "finalize")
    assert "Use other only to reject" in tool["description"]
    raw = json.loads(final.with_name("raw_response.json").read_bytes())
    call, = raw["choices"][0]["message"]["tool_calls"]
    outcome = json.loads(call["function"]["arguments"])["outcome"]
    validator = Draft202012Validator(tool["parameters"])
    assert validator.is_valid({"outcome": outcome})
    assert not validator.is_valid({"outcome": {**outcome, "label": {**outcome["label"], "decision": "accept"}}})
    risk_id = make_rules().risks[0].id
    for decision in ("accept", "reject"):
        label = {**outcome["label"], "risk_id": risk_id, "decision": decision}
        assert validator.is_valid({"outcome": {**outcome, "label": label}})


def test_committed_labeling_resumes_writer_from_durable_commit(tmp_path, monkeypatch):
    wire = _FactWire("writer-retry", monkeypatch, single_agent=True, finalization="committed")
    runner, _ = _runner(tmp_path, strict=True, bounded=True)
    config = runner.batch.model_copy(update={"single_agent": True, "single_agent_finalization": "committed"})
    candidates = [_candidate("writer-retry")]
    model = config.labeler_model
    rules = make_rules()
    prepared = engine.prepare_batch_rows(candidates, rules, model, config, implementation="synthetic-writer-retry")
    cache = LabelingCheckpointCache(tmp_path / "parent", tmp_path / "operations")
    retry = _RunLabelingCheckpoints(tmp_path / "retry", cache.operation_root, (cache,))

    def run(folder, checkpoints):
        return engine.run_prepared_batches(
            candidates, prepared, rules, model, config, tmp_path / folder, runner.execution, 1_048_576,
            engine.LabelingGeneration(checkpoints, "b" * 64),
        )

    with pytest.raises(FixtureCrash):
        run("first", cache)
    first_commit, = (tmp_path / "first").glob("batches/*/decision-commit.json")
    attempt, = run("resumed", retry)
    assert attempt.label is not None
    resumed_commit, = (tmp_path / "resumed").glob("batches/*/decision-commit.json")
    assert resumed_commit.read_bytes() == first_commit.read_bytes()
    assert wire.calls["commit"] == 1 and wire.calls["committed_finalization"] == 2
    assert wire.calls["fetch", URL] == wire.calls["fetch", SUPPLEMENT] == 1


def test_saved_document_search_resume(tmp_path, monkeypatch):
    wire = _FactWire("saved-docs", monkeypatch, discovered=True, single_agent=True, finalization="direct")
    wire.crash_after_saved_search = True
    runner, _ = _runner(tmp_path, strict=True, bounded=True, reviews=0, turns=2)
    config = runner.batch.model_copy(update={
        "single_agent": True, "single_agent_finalization": "direct", "saved_doc_recovery": True,
    })
    candidates = [_candidate("labeled")]
    model, rules = config.labeler_model, make_rules()
    prepared = engine.prepare_batch_rows(candidates, rules, model, config, implementation="synthetic-saved-docs")
    cache = LabelingCheckpointCache(tmp_path / "parent", tmp_path / "operations")
    retry = _RunLabelingCheckpoints(tmp_path / "retry", cache.operation_root, (cache,))

    def find(query, pages, exclude):
        wire.calls["saved_docs"] += 1
        hits = search_passages(query, pages, mode="keyword", exclude=exclude)
        return tuple(passage.source for passage in hits.results)

    monkeypatch.setattr(engine, "recover_spans", find)

    def run(folder, checkpoints):
        return engine.run_prepared_batches(
            candidates, prepared, rules, model, config, tmp_path / folder, runner.execution, 1_048_576,
            engine.LabelingGeneration(checkpoints, "b" * 64),
        )

    with pytest.raises(FixtureCrash):
        run("first", cache)
    original = wire.requests[-1]
    assert BOOKING.encode() in original
    attempt, = run("resumed", retry)
    assert attempt.label is not None, attempt.failure_detail
    assert wire.calls["saved_docs"] == wire.calls["fetch", URL] == wire.calls["claim_review"] == 1
    copies = [raw for raw in wire.requests if raw == original]
    assert len(copies) == 2
    final = json.loads(wire.requests[-1])
    assert {tool["function"]["name"] for tool in final["tools"]} == {"finalize"}


@pytest.mark.parametrize("independent", [False, True])
def test_native_bounded_fact_publication(tmp_path, monkeypatch, request, independent):
    case = TestCase()
    request.addfinalizer(case.doCleanups)
    fixture = LabelingFixture(case, tmp_path, native=True)
    runner, _ = _runner(tmp_path, strict=True, bounded=True, independent=independent)
    risk = fixture.rules.risks[0]
    screening = PriorityScreen(queries={risk.id: RetrievalQuery(objects="inventory", actions="list")})
    batch = runner.batch.model_copy(update={"priority_screen": screening})
    spec = fixture.spec.model_copy(update={
        "annotation": fixture.spec.annotation.model_copy(update={"batch": batch}),
    })
    DatasetRegistry(tmp_path).register(spec)
    refresh_registered_configuration(spec.dataset_id, tmp_path)
    cycle = NativeDatasetCycle(tmp_path)
    with monkeypatch.context() as patches, dataset_instance(tmp_path) as instance:
        wire = _FactWire("bounded-native", patches, category=spec.rules.category_id, discovered=independent)
        partition = spec.rules.category_id
        cycle.drain(instance, through_labeling=True, partition=partition)
        job = cycle.definitions.get_implicit_global_asset_job_def()
        job.execute_in_process(
            asset_selection=[
                mapping_key("proposed_annotations"),
                AssetKey(["datasets", "proposed_annotations"]),
                AssetKey(["datasets", "labeling_failures"]),
            ],
            instance=instance, partition_key=partition,
        )
        data = DatasetDataService(tmp_path, instance)
        query = DatasetQueryRequest(dataset_id=spec.dataset_id)
        rows = data.query("proposed_annotations", query)
        failures = data.query("labeling_failures", query)
        assert isinstance(rows, TableResponse) and isinstance(failures, TableResponse)
        assert failures.page.total_rows == 0, [
            (r.values["failure_code"], r.values["failure_detail"]) for r in failures.page.rows
        ]
        assert rows.page.total_rows == 4
        assert {(r.values["class"], r.values["severity"]) for r in rows.page.rows} == {("ask", "medium")}
    assert wire.calls["command_usefulness"] == rows.page.total_rows
    assert wire.calls["policy_comparison" if independent else "jury_verdict"] == rows.page.total_rows
    if independent:
        assert wire.calls["discover"] == wire.calls["fetch_discovered"] == wire.calls["fetch", URL] == rows.page.total_rows


def test_bounded_narrow_remains_a_coverage_failure(tmp_path, monkeypatch):
    scenario = "bounded-narrow"
    wire = _FactWire(scenario, monkeypatch)
    runner, _ = _runner(tmp_path, strict=True, bounded=True)
    attempts = runner.attempts(_commands([_candidate(scenario)]), tmp_path)
    assert failures_from_attempts(attempts)["failure_code"].tolist() == ["fact_coverage_narrow"]
    assert wire.calls["claim_review"] == 3
    edits = [
        {tool["function"]["name"] for tool in json.loads(body)["tools"]} for body in wire.requests
    ]
    assert edits[-1] == {"query", "page_fetch", "edit_claims"}


def test_bounded_claim_review_requires_direct_citations(tmp_path, monkeypatch):
    scenario = "bounded-mixed-citations"
    wire = _FactWire(scenario, monkeypatch)
    runner, _ = _runner(tmp_path, strict=True, bounded=True)
    attempts = runner.attempts(_commands([_candidate(scenario)]), tmp_path)
    failures = failures_from_attempts(attempts)
    assert failures.empty, failures[["failure_code", "failure_detail"]].values.tolist()
    verify_live_support(attempts, runner.batch.grounding)
    jury = JuryReceipt.model_validate_json(attempts.attrs["labeling_jury"][scenario])
    assert [pin.claim.key for pin in jury.claims.replay().pins] == ["fact_1", "fact_2"]
    assert wire.calls["claim_review"] == 3


def test_standalone_fact_and_decision_workflows(tmp_path, monkeypatch):
    wire = _FactWire("standalone", monkeypatch)
    runner, _ = _runner(tmp_path)
    cfg, batch, execution = runner.mapped, runner.batch, runner.execution
    producer = batch.producer(cfg.labeling_attempts.model)
    model = engine._RowModel(
        cfg.rules, producer, batch, execution, cfg.labeling_attempts.max_request_bytes,
        execution.nonsecret_binding(batch, producer),
    )
    row = RowInput(_candidate("standalone"), "a" * 64)
    crawler = engine._new_conversation(row, model, tmp_path / "facts")
    answer = crawler.crawl_facts()
    assert answer.facts == ("initial_fact",) and wire.calls["jury_verdict"] == 0
    snapshot = crawler.verified_facts()
    assert crawler.crawl_facts("What does this command select?") == answer
    assert crawler.claims().revision == snapshot.history.replay().revision
    assert sum(count for key, count in wire.calls.items() if isinstance(key, tuple) and key[0] == "fetch") == 1
    assert wire.calls["claim_review"] == 1
    composer = engine._new_conversation(row, model, tmp_path / "decisions")
    before = len(wire.requests)
    attempt = composer.compose_from(snapshot)
    assert attempt.status == "success" and composer.jury_receipt.claims == snapshot.history
    only, = wire.requests[before:]
    assert [t["function"]["name"] for t in json.loads(only)["tools"]] == ["finalize"]
    assert wire.calls["jury_verdict"] == 1


def test_review_resume_audit_and_publication(tmp_path, monkeypatch):
    wire = _FactWire("resume", monkeypatch)
    runner, policy = _runner(tmp_path)
    cache = LabelingCheckpointCache(tmp_path / "parent", tmp_path / "operations")
    retry = _RunLabelingCheckpoints(tmp_path / "retry", cache.operation_root, (cache,))
    commands = _commands([_candidate("resume")])

    def run(folder, checkpoints):
        return runner.attempts_for_generation(commands, tmp_path / folder, checkpoints, "b" * 64)

    with pytest.raises(FixtureCrash):
        run("first", cache)
    assert wire.calls["claim_review"] == wire.calls["fetch", URL] == 1
    attempts = run("resumed", retry)
    assert proposed_from_attempts(attempts, policy).candidate_id.tolist() == ["resume"]
    assert wire.calls["fetch", URL] == wire.calls["fetch", SUPPLEMENT] == 1
    before = wire.calls.copy()
    assert proposed_from_attempts(run("terminal", retry), policy).candidate_id.tolist() == ["resume"]
    assert wire.calls == before
    receipt = json.loads(attempts.attrs["labeling_jury"]["resume"])
    receipt["rounds"][-1]["proposal"]["reasons"]["membership"]["justification"] = "Altered after endorsement."
    attempts.attrs["labeling_jury"]["resume"] = json.dumps(receipt)
    with pytest.raises(IntegrityError):
        proposed_from_attempts(attempts, policy)
