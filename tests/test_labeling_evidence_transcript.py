import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import JsonValue, TypeAdapter
from test_batch_labeling import (
    QUOTE,
    URL,
    batch_config,
    inspection_packet,
    live_mcp_fixture,
    make_candidate,
    remote_model,
    scoring_rules,
    submitted,
)

from codebench_pipeline.batch_labeling import prepare_batch_rows, run_prepared_batches
from codebench_pipeline.batch_labeling_config import JuryConfig
from codebench_pipeline.dataframe_schemas import LabelingAttemptsTable, validated_frame
from codebench_pipeline.grounding_tables import verify_jury_support
from codebench_pipeline.grounding_tools import GroundingCredentials
from codebench_pipeline.labeling_completion import BatchExecution
from codebench_pipeline.labeling_evidence_transcript import EvidenceDelivery, ProducerEvidence
from codebench_pipeline.labeling_jury_protocol import JuryReceipt
from codebench_pipeline.model_config import ModelConfig
from codebench_pipeline.openai_transport import HTTPResponse
from codebench_pipeline.storage import IntegrityError

_OBJECT = TypeAdapter(dict[str, JsonValue])
_OBJECTS = TypeAdapter(list[dict[str, JsonValue]])
_TEXT = TypeAdapter(str)
_TEXTS = TypeAdapter(list[str])
_UNFETCHED = "https://example.org/never-fetched"
_ADDITIONAL = "https://example.org/additional"
_HIDDEN = "Raw-only text outside the offered window."
_RETRIEVALS: Callable[
    [dict[str, str]], AbstractContextManager[Sequence[tuple[str, Mapping[str, JsonValue]]]]
] = live_mcp_fixture


def _get(record: JsonValue, *keys: str) -> dict[str, JsonValue]:
    for key in keys:
        record = _OBJECT.validate_python(record)[key]
    return _OBJECT.validate_python(record)


def _intent(name: str, **arguments: JsonValue) -> JsonValue:
    return {"name": name, "arguments": arguments}


class _StrictWire:
    def __init__(self) -> None:
        self.producer_requests: dict[str, list[bytes]] = {}
        self.judgments: dict[str, list[dict[str, JsonValue]]] = {}
        self.revisions: dict[str, list[dict[str, JsonValue]]] = {}
        self.initial: dict[str, dict[str, JsonValue]] = {}

    def complete(self, _url: str, body: bytes, _key: str | None, _timeout: float) -> HTTPResponse:
        request = _OBJECT.validate_json(body)
        messages = _OBJECTS.validate_python(request["messages"])
        payload = _OBJECT.validate_json(_TEXT.validate_python(messages[1]["content"]))
        row = _TEXT.validate_python(_get(payload, "candidate")["candidate_id"])
        if request["model"] == "fixture/jury":
            judgments = self.judgments.setdefault(row, [])
            judgments.append(payload)
            identity = next(iter(_get(payload, "proposal", "grounding_quotes")))
            result: dict[str, JsonValue] = {
                "draft_sha256": payload["draft_sha256"],
                "verdict": "disagree" if len(judgments) < 3 else "agree",
                "disagreements": [{
                    "field": "description", "detail": "Clarify the described operation.",
                    "evidence_id": identity, "quote": QUOTE,
                }] if len(judgments) < 3 else [],
            }
            message: dict[str, JsonValue] = {"content": _OBJECT.dump_json(result).decode()}
            finish = "stop"
        else:
            if "review" not in payload:
                self.producer_requests.setdefault(row, []).append(body)
            assert request["parallel_tool_calls"] is False
            assert all(_get(tool, "function")["strict"] is True for tool in _OBJECTS.validate_python(request["tools"]))
            intent = _OBJECT.validate_python(self.produce(messages, payload))
            message = {"tool_calls": [{
                "id": f"fixture-tool-{len(messages)}", "type": "function",
                "function": {
                    "name": intent["name"],
                    "arguments": _OBJECT.dump_json(_get(intent, "arguments")).decode(),
                },
            }]}
            finish = "tool_calls"
        event: dict[str, JsonValue] = {
            "id": "fixture-response", "model": request["model"],
            "choices": [{"index": 0, "finish_reason": finish, "message": {"role": "assistant", **message}}],
        }
        return HTTPResponse(_OBJECT.dump_json(event), None)

    def produce(self, history: list[dict[str, JsonValue]], payload: dict[str, JsonValue]) -> JsonValue:
        row = _TEXT.validate_python(_get(payload, "candidate")["candidate_id"])
        if "review" in payload:
            revisions = self.revisions.setdefault(row, [])
            revisions.append(payload)
            initial = self.initial[row]
            return _intent("finalize", outcome={
                **initial, "label": {**_get(initial, "label"), "description": f"Documented revision {len(revisions)}."},
            })

        results = [
            _OBJECT.validate_json(_TEXT.validate_python(message["content"]))
            for message in history if message["role"] == "tool"
        ]
        match len(results):
            case 0 | 1:
                return _intent("query", query="Original snippet: café\nsecond line", candidate_ids=[row])
            case 2:
                return _intent("query", query="failed", candidate_ids=[row])
            case 3:
                return _intent("page_fetch", url=URL, candidate_ids=[row])
            case 4:
                return _intent("page_fetch", url="https://untrusted.invalid/manual", candidate_ids=[row])
            case 5:
                page = _get(results[3], "page")
                passages = _TEXTS.validate_python(page["verbatim_passages"])
                refs = _TEXTS.validate_python(page["score_passage_refs"])
                return _intent("score_tree", **inspection_packet(refs[passages.index(QUOTE)]))
            case 6:
                return _intent("page_fetch", url=_ADDITIONAL, candidate_ids=[row])
            case 7:
                identity = _TEXT.validate_python(_get(results[3], "page", "evidence_ids")[row])
                self.initial[row] = submitted(payload, [identity])
                other = _TEXT.validate_python(_get(results[6], "page", "evidence_ids")[row])
                self.initial[row]["grounding_quotes"] = {identity: QUOTE, other: None}
                return _intent("finalize", outcome=self.initial[row])
            case count:
                raise AssertionError(f"Unexpected result count {count}")


def _wire_observations(
    requests: list[bytes],
) -> Iterator[tuple[int, int, JsonValue, JsonValue, JsonValue, bytes]]:
    last: dict[int, JsonValue] = {}
    for turn, request in enumerate(requests):
        messages = _OBJECTS.validate_python(_OBJECT.validate_json(request)["messages"])
        functions: dict[str, dict[str, JsonValue]] = {}
        for index, message in enumerate(messages):
            match message["role"]:
                case "assistant":
                    functions = {
                        _TEXT.validate_python(call["id"]): _get(call, "function")
                        for call in _OBJECTS.validate_python(message["tool_calls"])
                    }
                case "tool" if message["content"] != last.get(index):
                    call_id, content = message["tool_call_id"], message["content"]
                    function = functions[_TEXT.validate_python(call_id)]
                    last[index] = content
                    yield turn, index, call_id, function["name"], function["arguments"], _TEXT.validate_python(content).encode()
                case "system" | "user" | "tool":
                    pass
                case role:
                    raise AssertionError(f"Unexpected producer history role: {role}")


def test_strict_jury_and_revisions_get_exact_row_wire_evidence(tmp_path: Path) -> None:
    wire = _StrictWire()
    candidates = [make_candidate("parity-a"), make_candidate("parity-b")]
    rules, model = scoring_rules(), remote_model()
    config = batch_config(tmp_path).model_copy(update={
        "maximum_grounding_turns": 7, "row_concurrency": 1, "inference_mode": "plain",
        "labeler_model": ModelConfig(provider="openai_compatible", model="fixture/producer", base_url="http://fixture/v1"),
        "jury": JuryConfig(model=ModelConfig(provider="openai_compatible", model="fixture/jury", base_url="http://fixture/v1")),
    })
    execution = BatchExecution.bind(None, GroundingCredentials(keenable="fixture-key"), config, credential=lambda _: None)
    binding = execution.nonsecret_binding(config, model)
    prepared = prepare_batch_rows(
        candidates, rules, model, config, implementation="synthetic", execution_binding=binding,
    )
    pages = {
        URL: QUOTE + "\n" + "\n".join(f"Additional segment {index}." for index in range(60)) + "\n" + _HIDDEN,
        _UNFETCHED: "Never fetch this.",
        _ADDITIONAL: "A second page with no selected citation.",
    }
    with _RETRIEVALS(pages) as lookups, patch("codebench_pipeline.labeling_provider.complete", side_effect=wire.complete):
        attempts = run_prepared_batches(candidates, prepared, rules, model, config, tmp_path, execution, 1_048_576)

    assert all(arguments.get("url") != _UNFETCHED for _, arguments in lookups)
    frame = validated_frame([item.model_dump(mode="json") for item in attempts], LabelingAttemptsTable)
    receipts: dict[str, str] = {}
    supports: dict[str, str] = {}
    for attempt in attempts:
        row = attempt.candidate_id
        directory = (tmp_path / attempt.attempt_evidence_reference).parent
        receipts[row] = (directory / "jury.json").read_text()
        supports[row] = (directory / "verified.json").read_text()
        receipt = JuryReceipt.model_validate_json(receipts[row])
        requests = wire.producer_requests[row]
        assert len(requests) == 8
        assert receipt.original_evidence.strict_request_sha256 == tuple(sha256(body).hexdigest() for body in requests)
        expected = list(_wire_observations(requests))
        assert [item[3] for item in expected] == [
            "query", "query", "query", "page_fetch", "page_fetch", "score_tree", "score_tree", "page_fetch",
        ]
        repeated = [_OBJECT.validate_json(item[-1]) for item in expected[:2]]
        assert repeated[0].pop("remaining_grounding_calls") != repeated[1].pop("remaining_grounding_calls")
        assert repeated[0] == repeated[1]
        assert _UNFETCHED.encode() in expected[0][-1]
        assert "café\\nsecond line".encode() in expected[0][-1]
        assert b"provider_search_failed" in expected[2][-1]
        assert b"untrusted_fetch_request_url" in expected[4][-1]
        assert b'"kind": "scored"' in expected[5][-1]
        assert b'"kind": "stale_evidence"' in expected[6][-1]
        assert len(wire.judgments[row]) == 3 and len(wire.revisions[row]) == 2
        for payload in [*wire.judgments[row], *wire.revisions[row]]:
            packet = ProducerEvidence.model_validate_json(json.dumps(payload["original_evidence"]))
            assert [
                (delivery.producer_turn, item.message_index, item.tool_call_id, item.tool, item.arguments, item.content.encode())
                for delivery in packet.deliveries for item in delivery.observations
            ] == expected
            assert packet == receipt.original_evidence
            assert _HIDDEN not in packet.model_dump_json()
            assert payload["producer_evidence_sha256"] == receipt.producer_evidence_sha256
        assert _get(wire.judgments[row][0], "proposal", "label")["description"] == _get(wire.initial[row], "label")["description"]
        assert _get(wire.judgments[row][-1], "proposal", "label")["description"] == "Documented revision 2."
        assert attempt.label == receipt.rounds[-1].proposal.label
        assert all(
            {"original_evidence", "proposal", "review"}.isdisjoint(
                _OBJECT.validate_json(_TEXT.validate_python(
                    _OBJECTS.validate_python(_OBJECT.validate_json(request)["messages"])[1]["content"]
                ))
            )
            for request in wire.producer_requests[row]
        )

        archive = EvidenceDelivery(row, attempt.row_input_fingerprint)
        conversation_id = _TEXT.validate_python(_OBJECT.validate_json((directory / "receipt.json").read_bytes())[
            "conversation_id"
        ])
        request_paths = sorted((tmp_path / "batches" / conversation_id).glob("turn-*/request.json"))
        assert [path.read_bytes() for path in request_paths] == requests
        for request_path in request_paths:
            archive.record(request_path.read_bytes(), strict_wire=True)
        archive.freeze().verify(row, attempt.row_input_fingerprint, receipt.producer_evidence_sha256)
        reformatted = EvidenceDelivery(row, attempt.row_input_fingerprint)
        for body in requests:
            reformatted.record(b" " + body, strict_wire=True)
        with pytest.raises(IntegrityError, match="Producer evidence transcript"):
            reformatted.freeze().verify(row, attempt.row_input_fingerprint, receipt.producer_evidence_sha256)

    frame.attrs.update(labeling_jury_binding=binding, labeling_jury=receipts, labeling_support=supports)
    verify_jury_support(frame, expected_binding=binding)
    first, other = (candidate.candidate_id for candidate in candidates)
    receipt = JuryReceipt.model_validate_json(receipts[first])
    packet = receipt.original_evidence
    delivery, duplicate, failure, *rest = packet.deliveries
    (original,) = delivery.observations
    snippet = f'"url": "{_UNFETCHED}", "snippet": "Original snippet'
    assert original.content.count(snippet) == 1
    edited = original.content.replace(snippet, snippet.replace("Original", "original"))
    for changed in (
        packet.model_copy(update={"deliveries": (
            delivery.model_copy(update={"observations": (original.model_copy(update={"content": edited}),)}),
            duplicate, failure, *rest,
        )}),
        packet.model_copy(update={"deliveries": (delivery, failure, *rest)}),
        packet.model_copy(update={"deliveries": (failure, duplicate, delivery, *rest)}),
        packet.model_copy(update={"strict_request_sha256": ("f" * 64, *packet.strict_request_sha256[1:])}),
    ):
        forged = receipt.model_copy(update={"original_evidence": changed, "producer_evidence_sha256": changed.sha256})
        frame.attrs["labeling_jury"] = {**receipts, first: forged.model_dump_json()}
        with pytest.raises(IntegrityError, match="Producer evidence transcript"):
            verify_jury_support(frame, expected_binding=binding)
    swapped = JuryReceipt.model_validate_json(receipts[other]).original_evidence
    frame.attrs["labeling_jury"] = {**receipts, first: receipt.model_copy(update={
        "original_evidence": swapped, "producer_evidence_sha256": swapped.sha256,
    }).model_dump_json()}
    with pytest.raises(IntegrityError, match="Producer evidence transcript"):
        verify_jury_support(frame, expected_binding=binding)
