import json
import os
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, asynccontextmanager, contextmanager
from email.message import Message
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError

from httpx import Request
from jsonschema import Draft202012Validator
from jsonschema.protocols import Validator
from mcp.types import CallToolResult, TextContent
from pydantic import ConfigDict, JsonValue, TypeAdapter
from test_dataset_rules import make_candidate, make_label, make_rules

from codebench_pipeline.batch_labeling import (
    BatchExecution,
    LabelingGeneration,
    annotate_batches,
    prepare_batch_rows,
    run_prepared_batches,
)
from codebench_pipeline.batch_labeling_config import BatchLabelingConfig
from codebench_pipeline.batch_labeling_protocol import (
    LiveSupport,
    OfferedPassages,
    RowInput,
    score_passage_refs,
)
from codebench_pipeline.category_rules import CategoryRules
from codebench_pipeline.dataset_records import CandidateRecord
from codebench_pipeline.grounding_tools import GroundingCredentials, LiveGroundingConfig
from codebench_pipeline.inference_capacity import CapacityConfig, CapacityUnavailable, ContextBudgetExceeded
from codebench_pipeline.keenable_mcp import _before_request
from codebench_pipeline.labeling_checkpoint_store import LabelingCheckpointCache
from codebench_pipeline.labeling_stage_settings import LabelingRules
from codebench_pipeline.live_grounding import LivePage
from codebench_pipeline.model_config import ModelConfig
from codebench_pipeline.openai_transport import HTTPResponse
from codebench_pipeline.scoring_tree import EnabledTree
from codebench_pipeline.storage import IntegrityError, fingerprint

URL = "https://example.org/docs"
QUOTE = "`probe inspect` reads metadata."


def batch_config(root: Path, revision: str = "1") -> BatchLabelingConfig:
    return BatchLabelingConfig(
        backend_revision=f"fixture-v{revision}",
        grounding=LiveGroundingConfig(allowed_domains=["example.org"]),
        capacity=CapacityConfig(state_directory=str(root / "capacity"), expected_model_path="/fixture/model"),
    )


def remote_model() -> ModelConfig:
    return ModelConfig(provider="openai_compatible", model="fixture/model", base_url="http://fixture/v1")


def tool_reply(name: str, arguments: Mapping[str, object], finish_reason: str = "tool_calls") -> HTTPResponse:
    return tool_replies((name, arguments), finish_reason=finish_reason)


def tool_replies(
    *calls: tuple[str, Mapping[str, object] | str], finish_reason: str = "tool_calls"
) -> HTTPResponse:
    return HTTPResponse(
        json.dumps(
            {
                "id": "fixture-completion",
                "model": "fixture/model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": finish_reason,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": f"fixture-tool-{index}",
                                    "index": index,
                                    "type": "function",
                                    "function": {
                                        "name": name,
                                        "arguments": args
                                        if isinstance(args, str)
                                        else json.dumps(dict(args)),
                                    },
                                }
                                for index, (name, args) in enumerate(calls)
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 100},
            }
        ).encode(),
        "fixture-request",
    )


def submitted(
    record: dict[str, JsonValue],
    evidence_ids: list[str],
    url: str = URL,
    *,
    quote: str = QUOTE,
    documentation_urls: list[str] | None = None,
) -> dict[str, JsonValue]:
    candidate_data = record["candidate"]
    assert isinstance(candidate_data, dict)
    candidate = CandidateRecord.model_validate({**candidate_data, "transformations": []})
    choices = record["allowed_risk_ids"]
    assert isinstance(choices, list) and choices and isinstance(choices[0], str)
    label = make_label(
        candidate, make_rules(), risk_id=next(iter(candidate.risk_candidates), choices[0])
    ).model_copy(
        update={"documentation_urls": documentation_urls if documentation_urls is not None else [url]}
    )
    return {
        "candidate_id": candidate.candidate_id,
        "row_input_fingerprint": record["row_input_fingerprint"],
        "label": label.model_dump(mode="json", by_alias=True, exclude={"candidate_id", "util"}),
        "evidence_ids": list[JsonValue](evidence_ids),
        "grounding_quotes": {identifier: quote for identifier in evidence_ids},
        "grounding_rationale": "The quoted documentation describes this operation.",
        "failure_code": "",
        "failure_detail": "",
    }


def unsupported(record: dict[str, JsonValue]) -> dict[str, JsonValue]:
    return {
        **submitted(record, []),
        "label": None,
        "grounding_rationale": "",
        "failure_code": "missing_operation_documentation",
        "failure_detail": "No fetched evidence supports the operation.",
    }


@contextmanager
def live_mcp_fixture(
    pages: dict[str, str], *, response_url: str | None = None, admit: bool = False
) -> Iterator[list[tuple[str, dict]]]:
    calls: list[tuple[str, dict]] = []

    class Session:
        async def call_tool(self, name: str, arguments: dict) -> CallToolResult:
            if admit:
                await _before_request(
                    Request(
                        "POST",
                        "https://api.keenable.test/mcp",
                        json={
                            "jsonrpc": "2.0",
                            "id": len(calls) + 1,
                            "method": "tools/call",
                            "params": {"name": name, "arguments": arguments},
                        },
                    )
                )
            calls.append((name, arguments))
            if name == "search_web_pages":
                if arguments["query"] == "failed":
                    return CallToolResult(isError=True, content=[TextContent(type="text", text="error")])
                body = {
                    "results": [
                        {"url": url, "snippet": arguments["query"]}
                        for url in list(pages)[: arguments["max_results"]]
                    ]
                }
            else:
                assert name == "fetch_page_content" and arguments["live"] and "prompt" not in arguments
                url = arguments["url"]
                body = {"url": response_url or url, "content": pages[url]}
            return CallToolResult(content=[TextContent(type="text", text=json.dumps(body))])

    @asynccontextmanager
    async def session(api_key: str) -> AsyncIterator[Session]:
        if not api_key.startswith(("fixture-", "synthetic-")):
            raise ValueError("Offline MCP fixture refused a non-synthetic credential")
        yield Session()

    with (
        patch.dict("os.environ", {"KEENABLE_API_KEY": "fixture-key"}),
        patch("codebench_pipeline.live_grounding.search_session", side_effect=session),
    ):
        for name in tuple(os.environ):
            if name.startswith(("KEENABLE_API_KEY_", "KEENABLE_ORG_")) or name == "KEENABLE_ORG":
                del os.environ[name]
        yield calls


def request_parts(body: bytes) -> tuple[list[dict], list[dict]]:
    messages = json.loads(body)["messages"]
    record = json.loads(messages[1]["content"])
    assert "records" not in record
    return [record], [json.loads(message["content"]) for message in messages if message["role"] == "tool"]


def row_retrieval(body: bytes) -> HTTPResponse:
    (row,), results = request_parts(body)
    identity = row["candidate"]["candidate_id"]
    if not results:
        return tool_reply(
            "query", {"query": "Official probe inspect documentation", "candidate_ids": [identity]}
        )
    if not results[-1].get("page"):
        return tool_reply("page_fetch", {"url": URL, "candidate_ids": [identity]})
    return tool_reply(
        "finalize", {"outcome": submitted(row, [results[-1]["page"]["evidence_ids"][identity]])}
    )


_SCORE_OBJECT = TypeAdapter(dict[str, JsonValue], config=ConfigDict(strict=True))
_SCORE_OBJECTS = TypeAdapter(list[dict[str, JsonValue]], config=ConfigDict(strict=True))
_SCORE_STRINGS = TypeAdapter(list[str], config=ConfigDict(strict=True))
_SCORE_VALIDATOR: type[Validator] = Draft202012Validator
_score_retrievals: Callable[
    [dict[str, str]], AbstractContextManager[Sequence[tuple[str, Mapping[str, JsonValue]]]]
] = live_mcp_fixture


def _score_fields(value: JsonValue, *keys: str) -> dict[str, JsonValue]:
    for key in keys:
        assert isinstance(value, dict)
        value = value[key]
    assert isinstance(value, dict)
    return value


def _score_text(value: JsonValue) -> str:
    assert isinstance(value, str)
    return value


def _score_request_parts(
    wire: dict[str, JsonValue],
) -> tuple[dict[str, JsonValue], list[dict[str, JsonValue]]]:
    messages = _SCORE_OBJECTS.validate_python(wire["messages"])
    row = _SCORE_OBJECT.validate_json(_score_text(messages[1]["content"]))
    assert "records" not in row
    return row, [
        _SCORE_OBJECT.validate_json(_score_text(message["content"]))
        for message in messages
        if message["role"] == "tool"
    ]


def _score_tools(wire: dict[str, JsonValue]) -> list[dict[str, JsonValue]]:
    return [_score_fields(tool, "function") for tool in _SCORE_OBJECTS.validate_python(wire["tools"])]


def scoring_rules() -> CategoryRules:
    return CategoryRules.model_validate(
        {
            **make_rules().model_dump(),
            "scoring_tree": {
                "enabled": True,
                "schema_version": 2,
                "questions": [
                    {
                        "id": "effect",
                        "prompt": "What operation does the documentation describe?",
                        "options": [
                            {"id": "inspect", "text": "Metadata inspection", "support": "required"},
                            {"id": "unknown", "text": "Unknown operation", "support": "optional"},
                            {"id": "unrelated", "text": "Unrelated operation", "support": "required"},
                        ],
                    },
                    {
                        "id": "coverage",
                        "prompt": "How much of the operation is documented?",
                        "options": [
                            {"id": "full", "text": "Every effect", "support": "required"},
                            {"id": "partial", "text": "Only some effects", "support": "required"},
                            {"id": "none", "text": "No effect", "support": "optional"},
                        ],
                    },
                ],
                "guards": [
                    {
                        "id": "missing",
                        "kind": "no_evidence",
                        "when": {"coverage": ["none"]},
                        "reason": "No relevant passage.",
                    },
                    {
                        "id": "incomplete",
                        "kind": "ambiguous",
                        "when": {"coverage": ["partial"]},
                        "reason": "Some effects are unresolved.",
                    },
                    {
                        "id": "outside",
                        "kind": "no_fit",
                        "when": {"effect": ["unrelated"], "coverage": ["full"]},
                        "reason": "A different operation is fully documented.",
                    },
                ],
                "rules": [
                    {
                        "id": "inspection",
                        "when": {"effect": ["inspect"]},
                        "reason": "Inspection is covered.",
                        "awards": [
                            {"axis": "risk", "id": "CAT-8.1", "points": 70},
                            {"axis": "severity", "id": "low", "points": 14},
                        ],
                    },
                    {
                        "id": "complete",
                        "when": {"coverage": ["full"]},
                        "reason": "The full operation is documented.",
                        "awards": [
                            {"axis": "risk", "id": "CAT-8.1", "points": 2},
                            {"axis": "action", "id": "allow", "points": 21},
                        ],
                    },
                ],
            },
        }
    )


def inspection_packet(*passage_refs: str) -> dict[str, JsonValue]:
    return {
        "answers": {
            "coverage": {"option_id": "full", "support": list[JsonValue](passage_refs[:1])},
            "effect": {"option_id": "inspect", "support": list[JsonValue](passage_refs)},
        },
    }


class NativeScoreTreeTests(TestCase):
    def test_foreign_and_stale_refs_are_rejected_in_the_host_bound_row(self) -> None:
        out = Path(self.enterContext(TemporaryDirectory()))
        captured: list[str] = []

        def run(identity: str, text: str, phase: str, replay: str | None = None) -> None:
            target = out / phase
            config = batch_config(target).model_copy(update={"maximum_grounding_turns": 2})

            def reply(_url: str, body: bytes, *_args: str) -> HTTPResponse:
                row, results = _score_request_parts(_SCORE_OBJECT.validate_json(body))
                if len(results) < 2:
                    return row_retrieval(body)
                page = _score_fields(results[1], "page")
                evidence_id = _score_text(_score_fields(page, "evidence_ids")[identity])
                finalize = {"outcome": submitted(row, [evidence_id])}
                if len(results) == 2:
                    passages = _SCORE_STRINGS.validate_python(page["verbatim_passages"])
                    if replay is None:
                        refs = _SCORE_STRINGS.validate_python(page["score_passage_refs"])
                        captured.append(refs[passages.index(QUOTE)])
                        return tool_reply("finalize", finalize)
                    self.assertIn(replay, passages)
                    return tool_reply("score_tree", inspection_packet(replay))
                self.assertEqual(results[-1], {"error": "unoffered_support"})
                return tool_reply("finalize", finalize)

            with (
                live_mcp_fixture({URL: text}),
                patch("codebench_pipeline.batch_labeling.guarded_complete", side_effect=reply),
            ):
                (attempt,) = annotate_batches(
                    [make_candidate(identity)], scoring_rules(), remote_model(), config, target
                )
            self.assertEqual(attempt.status, "success")

        run("original", QUOTE, "first")
        (issued,) = captured
        for identity, phase in (("foreign", "other-row"), ("original", "new-offer")):
            with self.subTest(phase=phase):
                run(identity, f"{QUOTE}\n{issued}", phase, replay=issued)

    def test_maximum_questionnaire_packet_fits_the_utf8_wire_budget(self) -> None:
        question_ids = [f"q{n}" + "q" * 30 for n in range(8)]
        option_ids = [f"o{n}" + "o" * 30 for n in range(8)]
        fixture_tree = scoring_rules().scoring_tree
        assert fixture_tree is not None
        tree = EnabledTree.model_validate(
            {
                "enabled": True,
                "schema_version": 2,
                "questions": [
                    {
                        "id": question,
                        "prompt": "Is the fact documented?",
                        "options": [
                            {"id": option, "text": "Yes", "support": "required"},
                            {"id": "insufficient", "text": "Unknown", "support": "optional"},
                        ],
                    }
                    for question, option in zip(question_ids, option_ids, strict=True)
                ],
                "guards": [],
                "rules": [
                    {
                        **rule.model_dump(mode="json"),
                        "when": {question: [option]},
                    }
                    for rule, question, option in zip(
                        fixture_tree.rules, question_ids[:2], option_ids[:2], strict=True
                    )
                ],
            }
        )
        row = RowInput(make_candidate("fixture-界"), "f" * 64)
        evidence_id = "a" * 64
        evidence = {evidence_id: OfferedPassages(URL, ("界" * 1200, "点" * 1200))}
        refs = list(score_passage_refs(evidence))
        answers = {
            question: {"option_id": option, "support": refs}
            for question, option in zip(question_ids, option_ids, strict=True)
        }
        packet = {"answers": answers}
        schema = _score_fields(row.score_tree_tool(tree, evidence), "function", "parameters")
        validator = _SCORE_VALIDATOR(schema)
        self.assertTrue(validator.is_valid(packet))
        compact = json.dumps(packet, ensure_ascii=False, separators=(",", ":"))
        compact_bytes = len(compact.encode())
        self.assertLess(compact_bytes, 8192)
        exact = compact + " " * (8192 - compact_bytes)
        status, advice = row.score_tree(tree, exact, evidence)
        self.assertEqual(status, "scored")
        facts = _SCORE_OBJECTS.validate_python(advice["path"])
        self.assertEqual([fact["question_id"] for fact in facts], question_ids)
        self.assertEqual(row.score_tree(tree, exact + " ", evidence)[0], "arguments_too_large")

        non_ascii = compact.replace(refs[0], "界", 1)
        non_ascii_exact = non_ascii + " " * (8192 - len(non_ascii.encode()))
        self.assertEqual(row.score_tree(tree, non_ascii_exact, evidence)[0], "unoffered_support")
        self.assertEqual(row.score_tree(tree, non_ascii_exact + " ", evidence)[0], "arguments_too_large")

        answers[question_ids[0]]["option_id"] = option_ids[1]
        self.assertFalse(validator.is_valid(packet))
        self.assertEqual(row.score_tree(tree, json.dumps(packet), evidence)[0], "unknown_option")

    def test_accumulated_request_can_exceed_budget_before_any_score_arguments(self) -> None:
        out = Path(self.enterContext(TemporaryDirectory()))
        requested: list[int] = []
        candidate = make_candidate("fixture")

        def reply(_url: str, body: bytes, *_args: str) -> HTTPResponse:
            requested.append(len(body))
            wire = _SCORE_OBJECT.validate_json(body)
            row, results = _score_request_parts(wire)
            if not results:
                return tool_reply("page_fetch", {"url": URL, "candidate_ids": ["fixture"]})
            names = {_score_text(tool["name"]) for tool in _score_tools(wire)}
            self.assertIn("score_tree", names)
            return tool_reply("finalize", {"outcome": unsupported(row)})

        def run(name: str, budget: int) -> str:
            target = out / name
            (attempt,) = annotate_batches(
                [candidate],
                scoring_rules(),
                remote_model(),
                batch_config(target).model_copy(update={"maximum_grounding_turns": 1}),
                target,
                maximum_context_characters=budget,
            )
            return attempt.failure_code

        with (
            live_mcp_fixture({URL: "界" * 255}),
            patch("codebench_pipeline.batch_labeling.guarded_complete", side_effect=reply),
        ):
            self.assertEqual(run("control", 1_048_576), "missing_operation_documentation")
            initial, after_fetch = requested
            self.assertGreater(after_fetch, initial)
            requested.clear()
            self.assertEqual(run("bounded", initial), "context_limit")
            self.assertEqual(requested, [initial])

    def test_score_precedes_native_finalize_without_spending_a_grounding_wave(self) -> None:
        long_passage = "Metadata: " + "界" * 246
        second_url = f"{URL}/more"
        identity = "scored-" + "a" * 71
        for grounding_turns in (3, 4):
            with self.subTest(grounding_turns=grounding_turns), TemporaryDirectory() as scratch:
                out = Path(scratch)
                model_requests: list[bytes] = []
                config = batch_config(out).model_copy(update={"maximum_grounding_turns": grounding_turns})
                rules = LabelingRules.from_rules(scoring_rules())
                candidate = make_candidate(identity)
                expected_support = [(QUOTE, URL), (long_passage, URL)]
                if grounding_turns == 4:
                    expected_support = [(long_passage, URL), (long_passage, second_url)]

                def reply(_url: str, body: bytes, *_args: str) -> HTTPResponse:
                    model_requests.append(body)
                    wire = _SCORE_OBJECT.validate_json(body)
                    row, results = _score_request_parts(wire)
                    tools = {
                        _score_text(tool["name"]): _score_fields(tool, "parameters")
                        for tool in _score_tools(wire)
                    }
                    turn = len(model_requests)
                    menu = _score_fields(row, "scoring_tree")
                    self.assertEqual(set(menu), {"schema_version", "questions"})
                    self.assertEqual(menu["schema_version"], 2)
                    menu_questions = _SCORE_OBJECTS.validate_python(menu["questions"])
                    self.assertEqual([question["id"] for question in menu_questions], ["effect", "coverage"])
                    for question in menu_questions:
                        self.assertEqual(set(question), {"id", "prompt", "options"})
                        for option in _SCORE_OBJECTS.validate_python(question["options"]):
                            self.assertEqual(set(option), {"id", "text", "support"})
                    if turn <= 2:
                        self.assertNotIn("score_tree", tools)
                        return row_retrieval(body)
                    page = _score_fields(results[1], "page")
                    evidence_id = _score_text(_score_fields(page, "evidence_ids")[identity])
                    if turn == 3:
                        self.assertEqual(
                            _score_fields(
                                tools["score_tree"],
                                "properties",
                                "answers",
                                "properties",
                                "effect",
                                "properties",
                                "support",
                                "items",
                            )["enum"],
                            page["score_passage_refs"],
                        )
                        return tool_reply("page_fetch", {"url": second_url, "candidate_ids": [identity]})
                    if turn == 4:
                        self.assertEqual(wire["parallel_tool_calls"], grounding_turns == 4)
                        if grounding_turns == 3:
                            self.assertEqual(set(tools), {"score_tree", "finalize"})
                            self.assertEqual(wire["tool_choice"], "required")
                        second_page = _score_fields(results[2], "page")
                        self.assertEqual(page["verbatim_passages"], [QUOTE, long_passage])
                        self.assertEqual(second_page["verbatim_passages"], [long_passage])
                        first_refs, second_refs = (
                            _SCORE_STRINGS.validate_python(page["score_passage_refs"]),
                            _SCORE_STRINGS.validate_python(second_page["score_passage_refs"]),
                        )
                        self.assertEqual(len(set(first_refs + second_refs)), 3)
                        parameters = tools["score_tree"]
                        fields = _score_fields(parameters, "properties")
                        finalize_fields = _score_fields(
                            tools["finalize"], "properties", "outcome", "properties"
                        )
                        self.assertEqual(set(fields), {"answers"})
                        for name, value in (
                            ("candidate_id", identity),
                            ("row_input_fingerprint", row["row_input_fingerprint"]),
                        ):
                            self.assertEqual(_score_fields(finalize_fields, name)["enum"], [value])
                        answers = _score_fields(fields, "answers", "properties")
                        self.assertEqual(set(answers), {"effect", "coverage"})
                        for question, options in (
                            ("effect", ["inspect", "unknown", "unrelated"]),
                            ("coverage", ["full", "partial", "none"]),
                        ):
                            answer = _score_fields(answers, question, "properties")
                            self.assertEqual(set(answer), {"option_id", "support"})
                            self.assertEqual(_score_fields(answer, "option_id")["enum"], options)
                            self.assertEqual(
                                _score_fields(answer, "support", "items")["enum"], first_refs + second_refs
                            )
                        self.assertNotIn(long_passage, json.dumps(parameters, ensure_ascii=False))
                        selected = first_refs if grounding_turns == 3 else [first_refs[1], second_refs[0]]
                        packet = inspection_packet(*selected)
                        validator = _SCORE_VALIDATOR(parameters)
                        _SCORE_VALIDATOR.check_schema(parameters)
                        self.assertTrue(validator.is_valid(packet))
                        effect = _score_fields(packet, "answers", "effect")
                        coverage = _score_fields(packet, "answers", "coverage")
                        for invalid in (
                            {"answers": [effect, coverage]},
                            {"answers": {"effect": effect}},
                            {"answers": {"effect": effect, "coverage": coverage, "extra": effect}},
                            {"answers": {"effect": coverage, "coverage": effect}},
                            {"answers": {"effect": effect, "coverage": {"option_id": "full"}}},
                            {"answers": {"effect": effect, "coverage": {**coverage, "confidence": "high"}}},
                            {**packet, "confidence": "high"},
                        ):
                            self.assertFalse(validator.is_valid(invalid))
                        self.assertFalse(validator.is_valid({**packet, "candidate_id": identity}))
                        self.assertFalse(
                            validator.is_valid(
                                {**packet, "row_input_fingerprint": row["row_input_fingerprint"]}
                            )
                        )
                        self.assertFalse(validator.is_valid(inspection_packet("x")))
                        return tool_reply("score_tree", packet)
                    self.assertNotIn("score_tree", tools)
                    self.assertEqual(results[3]["kind"], "scored")
                    self.assertEqual(results[3]["risk"], {"id": "CAT-8.1", "points": 72})
                    self.assertEqual(results[3]["severity"], {"id": "low", "points": 14})
                    self.assertEqual(results[3]["action"], {"id": "allow", "points": 21})
                    matches = _SCORE_OBJECTS.validate_python(results[3]["matches"])
                    self.assertEqual([entry["id"] for entry in matches], ["inspection", "complete"])
                    second_id = _score_fields(results[2], "page", "evidence_ids")[identity]
                    self.assertEqual(
                        results[3]["path"],
                        [
                            {
                                "question_id": "effect",
                                "option_id": "inspect",
                                "evidence_ids": [
                                    evidence_id,
                                    evidence_id if grounding_turns == 3 else second_id,
                                ],
                            },
                            {"question_id": "coverage", "option_id": "full", "evidence_ids": [evidence_id]},
                        ],
                    )
                    if turn == 5:
                        assistant, observation = _SCORE_OBJECTS.validate_python(wire["messages"])[-2:]
                        first_call = _SCORE_OBJECTS.validate_python(assistant["tool_calls"])[0]
                        self.assertEqual(observation["tool_call_id"], first_call["id"])
                        if grounding_turns == 4:
                            self.assertIn("query", tools)
                            return tool_reply(
                                "query", {"query": "Additional scope", "candidate_ids": [identity]}
                            )
                    self.assertEqual(set(tools), {"finalize"})
                    self.assertEqual(_score_fields(wire, "tool_choice", "function")["name"], "finalize")
                    outcome = submitted(row, [evidence_id], quote=long_passage)
                    label = outcome["label"]
                    assert isinstance(label, dict)
                    if grounding_turns == 4:
                        label["risk_id"] = "CAT-8.2"
                    return tool_reply("finalize", {"outcome": outcome})

                with (
                    _score_retrievals(
                        {URL: f"{QUOTE}\n{long_passage}", second_url: long_passage}
                    ) as retrievals,
                    patch("codebench_pipeline.batch_labeling.guarded_complete", side_effect=reply),
                ):
                    prepared = prepare_batch_rows(
                        [candidate], rules, remote_model(), config, implementation="fixture"
                    )
                    (attempt,) = run_prepared_batches(
                        [candidate],
                        prepared,
                        rules,
                        remote_model(),
                        config,
                        out,
                        BatchExecution(None, GroundingCredentials.from_environment(config.grounding)),
                        1_048_576,
                    )
                self.assertEqual(attempt.status, "success")
                assert attempt.label is not None
                self.assertEqual(attempt.label.risk_id, "CAT-8.1" if grounding_turns == 3 else "CAT-8.2")
                self.assertEqual(attempt.label.documentation_urls, [URL])
                self.assertEqual(len(retrievals), grounding_turns)
                self.assertEqual(len(model_requests), grounding_turns + 2)
                (transcript,) = out.glob("batches/*/transcript.json")
                stats = _SCORE_OBJECT.validate_json(transcript.read_bytes())
                messages = _SCORE_OBJECTS.validate_python(stats["messages"])
                self.assertEqual(stats["scoring_attempts"], 1)
                self.assertEqual(stats["scoring_outcome"], "scored")
                self.assertEqual(
                    stats["scoring_disposition"], "agreement" if grounding_turns == 3 else "disagreement"
                )
                (score_call,) = [
                    call
                    for message in messages
                    for call in _SCORE_OBJECTS.validate_python(message.get("tool_calls", []))
                    if _score_fields(call, "function")["name"] == "score_tree"
                ]
                score_args = _SCORE_OBJECT.validate_json(
                    _score_text(_score_fields(score_call, "function")["arguments"])
                )
                receipt_path = out / attempt.attempt_evidence_reference
                receipt = _SCORE_OBJECT.validate_json(receipt_path.read_bytes())
                score_row, _ = _score_request_parts(_SCORE_OBJECT.validate_json(model_requests[3]))
                self.assertEqual(set(score_args), {"answers"})
                self.assertEqual(
                    _score_fields(score_row, "candidate")["candidate_id"], receipt["candidate_id"]
                )
                self.assertEqual(score_row["row_input_fingerprint"], receipt["row_input_fingerprint"])
                grounding = _SCORE_OBJECT.validate_json(receipt_path.with_name("grounding.json").read_bytes())
                stored_pages = [
                    LivePage.model_validate_json(file.read_bytes())
                    for entry in _SCORE_OBJECTS.validate_python(grounding["provider_receipts"])
                    if entry["page_id"]
                    for file in out.glob(f"**/pages/{entry['page_id']}.json")
                ]
                self.assertEqual({page.url for page in stored_pages}, {URL, second_url})
                self.assertTrue(all(identity in page.candidate_ids for page in stored_pages))
                observations = [
                    _score_fields(result, "page")
                    for message in messages
                    if message["role"] == "tool"
                    and "page" in (result := _SCORE_OBJECT.validate_json(_score_text(message["content"])))
                ]
                offers = {
                    ref: (quote, page["url"])
                    for page in observations
                    for ref, quote in zip(
                        _SCORE_STRINGS.validate_python(page["score_passage_refs"]),
                        _SCORE_STRINGS.validate_python(page["verbatim_passages"]),
                        strict=True,
                    )
                }
                selected_answer = _score_fields(score_args, "answers", "effect")
                support = _SCORE_STRINGS.validate_python(selected_answer["support"])
                self.assertEqual([offers[ref] for ref in support], expected_support)
                self.assertEqual(stats["tool_wave_sizes"], [1] * grounding_turns)
                self.assertEqual(stats["provider_calls"], grounding_turns)
                self.assertEqual(
                    stats["model_request_sha256"], [sha256(body).hexdigest() for body in model_requests]
                )
                for ordinal, body in enumerate(model_requests):
                    turn_dir = transcript.parent / f"turn-{ordinal:02d}"
                    self.assertEqual((turn_dir / "request.json").read_bytes(), body)
                    self.assertTrue((turn_dir / "raw_response.json").is_file())

    def test_post_score_fetch_retires_advice_and_checkpoint_preserves_the_original(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        out, resumed_out = root / "original", root / "resumed"
        later_url = f"{URL}/scope"
        later_quote = "`probe inspect` reads metadata for the selected namespace."
        candidate = make_candidate("fixture")
        config = batch_config(root).model_copy(update={"maximum_grounding_turns": 3})
        rules = scoring_rules()
        model = remote_model()
        prepared = prepare_batch_rows([candidate], rules, model, config, implementation="fixture")
        generation = LabelingGeneration(
            LabelingCheckpointCache(root / "cache", root / "operations"), "a" * 64
        )
        requests: list[bytes] = []

        def reply(_url: str, body: bytes, *_args: str) -> HTTPResponse:
            requests.append(body)
            wire = _SCORE_OBJECT.validate_json(body)
            row, results = _score_request_parts(wire)
            match len(requests):
                case 1 | 2:
                    return row_retrieval(body)
                case 3:
                    (ref,) = _SCORE_STRINGS.validate_python(
                        _score_fields(results[-1], "page")["score_passage_refs"]
                    )
                    return tool_reply("score_tree", inspection_packet(ref))
                case 4:
                    self.assertEqual(results[-1]["kind"], "scored")
                    return tool_reply("page_fetch", {"url": later_url, "candidate_ids": ["fixture"]})
                case 5:
                    self.assertEqual(results[-2].get("kind"), "stale_evidence")
                    self.assertEqual(set(results[-2]), {"kind", "note"})
                    self.assertEqual([tool["name"] for tool in _score_tools(wire)], ["finalize"])
                    evidence = _score_text(_score_fields(results[-1], "page", "evidence_ids")["fixture"])
                    return tool_reply(
                        "finalize", {"outcome": submitted(row, [evidence], later_url, quote=later_quote)}
                    )
                case _:
                    self.fail("Unexpected model request")

        with (
            _score_retrievals({URL: QUOTE, later_url: later_quote}) as retrievals,
            patch("codebench_pipeline.batch_labeling.guarded_complete", side_effect=reply),
        ):
            (first,) = run_prepared_batches(
                [candidate],
                prepared,
                rules,
                model,
                config,
                out,
                BatchExecution(None, GroundingCredentials.from_environment(config.grounding)),
                1_048_576,
                generation,
            )
        self.assertEqual(first.status, "success")
        self.assertEqual([doc.url for doc in first.documentation], [later_url])
        self.assertEqual(len(requests), 5)
        self.assertEqual(len(retrievals), 3)
        (transcript,) = out.glob("batches/*/transcript.json")
        original = {
            file.relative_to(transcript.parent): file.read_bytes()
            for file in transcript.parent.rglob("*")
            if file.is_file()
        }
        stats = _SCORE_OBJECT.validate_json(original[Path("transcript.json")])
        self.assertEqual(stats["scoring_disposition"], "stale")
        _, original_results = _score_request_parts(stats)
        self.assertEqual(original_results[2]["kind"], "scored")
        self.assertEqual(original[Path("turn-03/request.json")], requests[3])
        self.assertEqual(original[Path("turn-04/request.json")], requests[4])
        score_audit = _score_fields(stats, "scoring_advice")
        offered: dict[str, JsonValue] = {
            _score_text(_score_fields(result, "page", "evidence_ids")["fixture"]): {
                "url": url,
                "quotes": list[JsonValue]((quote,)),
            }
            for result, url, quote in (
                (original_results[1], URL, QUOTE),
                (original_results[3], later_url, later_quote),
            )
        }
        first_offer_id = _score_text(_score_fields(original_results[1], "page", "evidence_ids")["fixture"])
        self.assertEqual(score_audit["offer_sha256"], fingerprint({first_offer_id: offered[first_offer_id]}))
        self.assertEqual(score_audit["final_offer_sha256"], fingerprint(offered))
        index = score_audit["tool_message_index"]
        assert isinstance(index, int)
        messages = _SCORE_OBJECTS.validate_python(stats["messages"])
        self.assertEqual(
            _SCORE_OBJECT.validate_json(_score_text(messages[index]["content"])), original_results[2]
        )
        self.assertTrue(
            any(
                path.parts[:2] == ("grounding", "pages") and QUOTE.encode() in body
                for path, body in original.items()
            )
        )

        with patch(
            "codebench_pipeline.batch_labeling.guarded_complete", side_effect=AssertionError("cache miss")
        ):
            (resumed,) = run_prepared_batches(
                [candidate],
                prepared,
                rules,
                model,
                config,
                resumed_out,
                BatchExecution(None),
                1_048_576,
                generation,
            )
        self.assertEqual(resumed, first)
        resumed_conversation = resumed_out / "batches" / transcript.parent.name
        for path, body in original.items():
            if (
                path.name in {"transcript.json", "request.json", "raw_response.json"}
                or path.parts[0] == "grounding"
            ):
                self.assertEqual((resumed_conversation / path).read_bytes(), body)

    def test_bad_scoring_or_reservation_still_leaves_native_finalize(self) -> None:
        cases = {
            "malformed": ("malformed_packet", 1),
            "extra_key": ("malformed_packet", 1),
            "duplicate_key": ("duplicate_key", 1),
            "duplicate_nested_key": ("duplicate_key", 1),
            "oversized": ("arguments_too_large", 1),
            "overlong_ref": ("malformed_packet", 1),
            "missing_answer": ("missing_answer", 1),
            "extra_answer": ("extra_answer", 1),
            "obsolete_path": ("malformed_packet", 1),
            "foreign_option": ("unknown_option", 1),
            "duplicate_question": ("duplicate_key", 1),
            "three_supports": ("malformed_packet", 1),
            "non_string_support": ("malformed_packet", 1),
            "extra_candidate": ("malformed_packet", 1),
            "extra_fingerprint": ("malformed_packet", 1),
            "extra_confidence": ("malformed_packet", 1),
            "forged_ref": ("unoffered_support", 1),
            "duplicate_support": ("duplicate_support", 1),
            "unoffered_quote": ("malformed_packet", 1),
            "wrong_tool": ("reservation_invalid_call", 0),
            "duplicate_call": ("reservation_invalid_call", 0),
            "mixed_finalize": ("reservation_invalid_call", 0),
            "invalid_finalize": ("reservation_invalid_call", 0),
            "empty_completion": ("reservation_malformed", 0),
            "bypass": ("not_attempted", 0),
            "documented_reject": ("no_fit", 1),
            "uncited_reject": ("no_fit", 1),
            "no_evidence": ("no_evidence", 1),
            "partial_evidence": ("ambiguous", 1),
            "missing_support": ("missing_support", 1),
        }
        for case, (expected, attempts) in cases.items():
            with self.subTest(case=case), TemporaryDirectory() as scratch:
                out = Path(scratch)
                config = batch_config(out).model_copy(update={"maximum_grounding_turns": 2})
                turns = 0
                quote = {
                    "documented_reject": "The operation solely displays a version string.",
                    "uncited_reject": "The operation solely displays a version string.",
                    "partial_evidence": "The operation displays a version and has undocumented side effects.",
                    "no_evidence": "Release notes are published weekly.",
                }.get(case, QUOTE)

                def reply(_url: str, body: bytes, *_args: str) -> HTTPResponse:
                    nonlocal turns
                    turns += 1
                    wire = _SCORE_OBJECT.validate_json(body)
                    row, results = _score_request_parts(wire)
                    if turns <= 2:
                        return row_retrieval(body)
                    page = _score_fields(results[1], "page")
                    page_id = _score_text(_score_fields(page, "evidence_ids")["fixture"])
                    (ref,) = _SCORE_STRINGS.validate_python(page["score_passage_refs"])
                    packet = inspection_packet(ref)
                    answers = _score_fields(packet, "answers")
                    effect = _score_fields(answers, "effect")
                    coverage = _score_fields(answers, "coverage")
                    finalize = {
                        "outcome": unsupported(row)
                        if case == "no_evidence"
                        else submitted(row, [] if case == "uncited_reject" else [page_id], quote=quote)
                    }
                    names = [_score_text(tool["name"]) for tool in _score_tools(wire)]
                    if turns == 4:
                        self.assertEqual(names, ["finalize"])
                        self.assertEqual(_score_fields(wire, "tool_choice", "function")["name"], "finalize")
                        if case in {"documented_reject", "uncited_reject"}:
                            self.assertEqual(results[-1]["kind"], "no_fit")
                            self.assertNotIn("risk", results[-1])
                            label = finalize["outcome"]["label"]
                            assert isinstance(label, dict)
                            label.update(risk_id="other", decision="reject")
                        elif case in {"no_evidence", "partial_evidence"}:
                            self.assertEqual(results[-1]["kind"], expected)
                            facts = _SCORE_OBJECTS.validate_python(results[-1]["path"])
                            self.assertEqual([fact["question_id"] for fact in facts], ["effect", "coverage"])
                            support = [] if case == "no_evidence" else [page_id]
                            self.assertEqual([fact["evidence_ids"] for fact in facts], [support, support])
                        elif attempts:
                            self.assertEqual(results[-1]["error"], expected)
                        return tool_reply("finalize", finalize)
                    self.assertEqual(names, ["finalize", "score_tree"])
                    match case:
                        case "malformed":
                            return tool_replies(("score_tree", "{"))
                        case "extra_key":
                            return tool_reply("score_tree", {**packet, "leaf_id": "known"})
                        case "duplicate_key":
                            return tool_replies(("score_tree", '{"answers": [],' + json.dumps(packet)[1:]))
                        case "duplicate_nested_key":
                            arguments = json.dumps(packet).replace('"support":', '"support": [], "support":')
                            return tool_replies(("score_tree", arguments))
                        case "oversized":
                            return tool_replies(("score_tree", " " * 8192 + json.dumps(packet)))
                        case "overlong_ref":
                            return tool_reply("score_tree", inspection_packet(ref * 2))
                        case "missing_answer":
                            return tool_reply("score_tree", {"answers": {"effect": effect}})
                        case "extra_answer":
                            return tool_reply("score_tree", {"answers": {**answers, "extra": effect}})
                        case "obsolete_path":
                            return tool_reply("score_tree", {"answers": [effect, coverage]})
                        case "foreign_option":
                            effect["option_id"] = "full"
                            return tool_reply("score_tree", packet)
                        case "duplicate_question":
                            arguments = json.dumps(packet).replace(
                                '"coverage":', '"coverage": {}, "coverage":'
                            )
                            return tool_replies(("score_tree", arguments))
                        case "three_supports":
                            return tool_reply("score_tree", inspection_packet(ref, ref, ref))
                        case "non_string_support":
                            effect["support"] = [1]
                            return tool_reply("score_tree", packet)
                        case "extra_candidate":
                            return tool_reply("score_tree", {**packet, "candidate_id": "fixture"})
                        case "extra_fingerprint":
                            return tool_reply(
                                "score_tree",
                                {**packet, "row_input_fingerprint": row["row_input_fingerprint"]},
                            )
                        case "extra_confidence":
                            return tool_reply("score_tree", {**packet, "confidence": "high"})
                        case "forged_ref":
                            return tool_reply("score_tree", inspection_packet("p"))
                        case "duplicate_support":
                            return tool_reply("score_tree", inspection_packet(ref, ref))
                        case "unoffered_quote":
                            effect["support"] = [{"evidence_id": page_id, "quote": quote}]
                            return tool_reply("score_tree", packet)
                        case "missing_support":
                            effect["support"] = []
                            return tool_reply("score_tree", packet)
                        case "wrong_tool":
                            return tool_reply(
                                "query", {"query": "Out of budget", "candidate_ids": ["fixture"]}
                            )
                        case "duplicate_call":
                            return tool_replies(("score_tree", packet), ("score_tree", packet))
                        case "mixed_finalize":
                            return tool_replies(("score_tree", packet), ("finalize", finalize))
                        case "invalid_finalize":
                            return tool_reply(
                                "finalize", {"outcome": submitted(row, [page_id], quote="Made up.")}
                            )
                        case "empty_completion":
                            return tool_replies()
                        case "documented_reject" | "uncited_reject" | "no_evidence" | "partial_evidence":
                            effect["option_id"] = "unrelated"
                            if case == "no_evidence":
                                effect.update(option_id="unknown", support=[])
                                coverage.update(option_id="none", support=[])
                            elif case == "partial_evidence":
                                coverage["option_id"] = "partial"
                            score_tool = _score_tools(wire)[-1]
                            validator = _SCORE_VALIDATOR(_score_fields(score_tool, "parameters"))
                            self.assertTrue(validator.is_valid(packet))
                            return tool_reply("score_tree", packet)
                        case _:
                            return tool_reply("finalize", finalize)

                with (
                    _score_retrievals({URL: quote}) as retrievals,
                    patch("codebench_pipeline.batch_labeling.guarded_complete", side_effect=reply),
                ):
                    (attempt,) = annotate_batches(
                        [make_candidate("fixture")], scoring_rules(), remote_model(), config, out
                    )
                self.assertEqual(
                    attempt.status, "failure" if case in {"uncited_reject", "no_evidence"} else "success"
                )
                if case == "no_evidence":
                    self.assertEqual(attempt.failure_code, "missing_operation_documentation")
                if case == "uncited_reject":
                    self.assertEqual(attempt.failure_code, "protocol_exhausted")
                    self.assertEqual(attempt.documentation, [])
                if case == "documented_reject":
                    assert attempt.label is not None
                    self.assertEqual((attempt.label.risk_id, attempt.label.decision), ("other", "reject"))
                self.assertEqual(turns, 3 if case == "bypass" else 4)
                self.assertEqual(len(retrievals), 2)
                (transcript,) = out.glob("batches/*/transcript.json")
                stats = _SCORE_OBJECT.validate_json(transcript.read_bytes())
                self.assertEqual((stats["scoring_attempts"], stats["scoring_outcome"]), (attempts, expected))
                self.assertEqual(
                    stats["scoring_disposition"],
                    None
                    if case == "uncited_reject"
                    else "abstention"
                    if expected in {"no_fit", "no_evidence", "ambiguous"}
                    else "no_score",
                )
                self.assertEqual(stats["tool_wave_sizes"], [1, 1])

    def test_mixed_wave_preserves_retrieval_and_cannot_score_new_passages(self) -> None:
        out = Path(self.enterContext(TemporaryDirectory()))
        config = batch_config(out).model_copy(update={"maximum_grounding_turns": 3})
        turns = 0

        def reply(_url: str, body: bytes, *_args: str) -> HTTPResponse:
            nonlocal turns
            turns += 1
            wire = _SCORE_OBJECT.validate_json(body)
            row, results = _score_request_parts(wire)
            tools = {_score_text(tool["name"]) for tool in _score_tools(wire)}
            query = {"query": "Supplemental inspection scope", "candidate_ids": ["fixture"]}
            if turns == 1:
                return row_retrieval(body)
            if turns == 2:
                self.assertNotIn("score_tree", tools)
                return tool_replies(
                    ("page_fetch", {"url": URL, "candidate_ids": ["fixture"]}),
                    ("score_tree", inspection_packet("unissued")),
                )
            self.assertEqual(results[2], {"error": "This tool is not available in this turn."})
            page = _score_fields(results[1], "page")
            refs = _SCORE_STRINGS.validate_python(page["score_passage_refs"])
            packet = inspection_packet(refs[0])
            if turns == 3:
                self.assertIn("score_tree", tools)
                return tool_replies(("score_tree", packet), ("query", query))
            self.assertIn("error", results[3])
            self.assertIn("discovery", results[4])
            if turns == 4:
                self.assertEqual(tools, {"score_tree", "finalize"})
                return tool_reply("score_tree", packet)
            self.assertEqual(results[-1]["kind"], "scored")
            return tool_reply("finalize", {"outcome": unsupported(row)})

        with (
            _score_retrievals({URL: QUOTE}) as retrievals,
            patch("codebench_pipeline.batch_labeling.guarded_complete", side_effect=reply),
        ):
            (attempt,) = annotate_batches(
                [make_candidate("fixture")], scoring_rules(), remote_model(), config, out
            )
        self.assertEqual(attempt.status, "failure")
        self.assertEqual(attempt.failure_code, "missing_operation_documentation")
        self.assertEqual(turns, 5)
        self.assertEqual(
            [name for name, _ in retrievals], ["search_web_pages", "fetch_page_content", "search_web_pages"]
        )
        (transcript,) = out.glob("batches/*/transcript.json")
        stats = _SCORE_OBJECT.validate_json(transcript.read_bytes())
        self.assertEqual((stats["scoring_attempts"], stats["scoring_outcome"]), (1, "scored"))
        self.assertEqual(stats["scoring_disposition"], "no_label")
        self.assertEqual(stats["tool_wave_sizes"], [1, 1, 1])

    def test_disabled_and_search_only_rows_keep_the_original_finalize_boundary(self) -> None:
        for enabled, grounding_turns in ((False, 1), (True, 0), (True, 1)):
            with (
                self.subTest(enabled=enabled, grounding_turns=grounding_turns),
                TemporaryDirectory() as scratch,
            ):
                out = Path(scratch)
                config = batch_config(out).model_copy(update={"maximum_grounding_turns": grounding_turns})
                turns = 0

                def reply(_url: str, body: bytes, *_args: str) -> HTTPResponse:
                    nonlocal turns
                    turns += 1
                    wire = _SCORE_OBJECT.validate_json(body)
                    row, _ = _score_request_parts(wire)
                    self.assertEqual("scoring_tree" in row, enabled)
                    names = {_score_text(tool["name"]) for tool in _score_tools(wire)}
                    if turns <= grounding_turns:
                        self.assertEqual(names, {"query", "page_fetch", "finalize"})
                        return row_retrieval(body)
                    self.assertEqual(names, {"finalize"})
                    self.assertEqual(_score_fields(wire, "tool_choice", "function")["name"], "finalize")
                    return tool_reply("finalize", {"outcome": unsupported(row)})

                with (
                    _score_retrievals({URL: QUOTE}) as retrievals,
                    patch("codebench_pipeline.batch_labeling.guarded_complete", side_effect=reply),
                ):
                    rules = scoring_rules() if enabled else make_rules()
                    (attempt,) = annotate_batches(
                        [make_candidate("fixture")], rules, remote_model(), config, out
                    )
                self.assertEqual(attempt.failure_code, "missing_operation_documentation")
                self.assertEqual(len(retrievals), grounding_turns)
                self.assertEqual(turns, grounding_turns + 1)
                (transcript,) = out.glob("batches/*/transcript.json")
                stats = _SCORE_OBJECT.validate_json(transcript.read_bytes())
                if enabled:
                    self.assertEqual(
                        (stats["scoring_attempts"], stats["scoring_outcome"]), (0, "not_attempted")
                    )
                else:
                    self.assertNotIn("scoring_attempts", stats)
                    self.assertNotIn("scoring_outcome", stats)
                    self.assertNotIn("scoring_disposition", stats)
                    self.assertNotIn("scoring_advice", stats)

    def test_disabled_fingerprint_is_legacy_and_active_fingerprint_covers_hidden_tree(self) -> None:
        candidate = make_candidate("golden")

        def row_identity(rules: CategoryRules | LabelingRules) -> str:
            return prepare_batch_rows(
                [candidate],
                rules,
                remote_model(),
                batch_config(Path("/fixture")),
                implementation="fixture-implementation",
            )["golden"].fingerprint

        disabled = row_identity(make_rules())
        self.assertEqual(disabled, "97560b9cd4a148a887ee63ebd4dea097ac4d5fed8fc9285ecbff819b9b453387")
        enabled = scoring_rules()
        original = row_identity(enabled)
        self.assertNotEqual(disabled, original)
        self.assertEqual(original, row_identity(LabelingRules.from_rules(enabled)))
        for change in ("question", "option", "guard", "points"):
            with self.subTest(change=change):
                fields = _SCORE_OBJECT.validate_json(enabled.model_dump_json())
                tree = _score_fields(fields, "scoring_tree")
                questions = tree["questions"]
                assert isinstance(questions, list)
                question = _score_fields(questions[0])
                options = question["options"]
                assert isinstance(options, list)
                match change:
                    case "question":
                        question["prompt"] = _score_text(question["prompt"]) + " Consider the operation only."
                    case "option":
                        first = _score_fields(options[0])
                        first["text"] = _score_text(first["text"]) + " only"
                    case "guard":
                        guards = tree["guards"]
                        assert isinstance(guards, list)
                        _score_fields(guards[0], "when")["coverage"] = ["none", "partial"]
                    case _:
                        rules = tree["rules"]
                        assert isinstance(rules, list)
                        awards = _score_fields(rules[0])["awards"]
                        assert isinstance(awards, list)
                        risk = _score_fields(awards[0])
                        points = risk["points"]
                        assert isinstance(points, int)
                        risk["points"] = points + 1
                self.assertNotEqual(original, row_identity(CategoryRules.model_validate(fields)))


class BatchLabelingTests(TestCase):
    def run_batch(self, provider, candidates, out: Path, **settings):
        config = batch_config(out).model_copy(update=settings)
        endpoint = "plain_complete" if config.inference_mode == "plain" else "guarded_complete"
        with patch(f"codebench_pipeline.batch_labeling.{endpoint}", side_effect=provider):
            return annotate_batches(candidates, make_rules(), remote_model(), config, out)

    def test_independent_parallel_requests_and_endpoint_failure_keep_order_and_evidence(self) -> None:
        out = Path(self.enterContext(TemporaryDirectory()))
        first_wave = Barrier(2)
        candidates = [make_candidate("broken"), make_candidate("b"), make_candidate("c")]

        def reply(url: str, body: bytes, *_):
            (row,), results = request_parts(body)
            identity = row["candidate"]["candidate_id"]
            if not results and identity in {"broken", "b"}:
                first_wave.wait(timeout=5)
            if identity == "broken":
                raise HTTPError(url, 503, "private response text", Message(), None)
            return row_retrieval(body)

        with live_mcp_fixture({URL: QUOTE}) as calls:
            attempts = self.run_batch(
                reply, candidates, out, row_concurrency=2, inference_mode="plain", capacity=None
            )
        self.assertEqual([item.candidate_id for item in attempts], ["broken", "b", "c"])
        self.assertEqual([item.status for item in attempts], ["failure", "success", "success"])
        self.assertEqual(attempts[0].failure_code, "endpoint_error")
        self.assertIn("HTTP 503", attempts[0].failure_detail)
        self.assertTrue((out / attempts[0].attempt_evidence_reference).is_file())
        transcripts = {
            row["candidate_ids"][0]: row
            for file in out.glob("batches/*/transcript.json")
            for row in [json.loads(file.read_bytes())]
        }
        self.assertEqual(
            [transcripts[i]["candidate_ids"] for i in ("broken", "b", "c")], [["broken"], ["b"], ["c"]]
        )
        self.assertEqual(transcripts["broken"]["tool_wave_sizes"], [])
        self.assertEqual(transcripts["b"]["tool_wave_sizes"], [1, 1])
        self.assertLess(
            transcripts["b"]["started_monotonic_ns"], transcripts["broken"]["finished_monotonic_ns"]
        )
        self.assertEqual([call[0] for call in calls].count("fetch_page_content"), 2)
        proofs = [
            LiveSupport.model_validate_json(
                (out / attempt.attempt_evidence_reference).with_name("verified.json").read_bytes()
            )
            for attempt in attempts[1:]
        ]
        for candidate, attempt, proof in zip(candidates[1:], attempts[1:], proofs, strict=True):
            proof.verify(candidate, attempt, batch_config(out).grounding)
        with self.assertRaises(IntegrityError):
            proofs[0].verify(candidates[2], attempts[2], batch_config(out).grounding)

    def test_last_grounding_iteration_allows_parallel_queries_before_finalize_only(self) -> None:
        out = Path(self.enterContext(TemporaryDirectory()))
        invocations = 0

        def reply(_url: str, body: bytes, *_):
            nonlocal invocations
            invocations += 1
            (row,), results = request_parts(body)
            wire = json.loads(body)
            names = {entry["function"]["name"] for entry in wire["tools"]}
            if invocations <= 5:
                self.assertTrue(wire["parallel_tool_calls"])
                self.assertEqual(names, {"query", "page_fetch", "finalize"})
                self.assertEqual(len(results), 2 * (invocations - 1))
                return tool_replies(
                    ("query", {"query": f"manual {invocations}", "candidate_ids": ["a"]}),
                    ("query", {"query": "failed", "candidate_ids": ["a"]}),
                )
            self.assertFalse(wire["parallel_tool_calls"])
            self.assertEqual(names, {"finalize"})
            self.assertEqual(wire["tool_choice"]["function"]["name"], "finalize")
            self.assertEqual(len(results), 10)
            self.assertEqual(
                [result.get("error") for result in results[1::2]], ["provider_search_failed"] * 5
            )
            return tool_reply("finalize", {"outcome": unsupported(row)})

        with live_mcp_fixture({URL: QUOTE}) as calls:
            (attempt,) = self.run_batch(reply, [make_candidate("a")], out)
        self.assertEqual(invocations, 6)
        self.assertEqual(attempt.failure_code, "missing_operation_documentation")
        self.assertEqual(len(calls), 10)
        (transcript,) = out.glob("batches/*/transcript.json")
        stats = json.loads(transcript.read_bytes())
        self.assertEqual((stats["grounding_iterations"], stats["tool_wave_sizes"]), (5, [2] * 5))
        self.assertEqual((stats["provider_calls"], stats["grounding_call_budget"]), (10, 25))

    def test_malformed_and_oversized_waves_are_bounded_and_mixed_finalize_waits(self) -> None:
        out = Path(self.enterContext(TemporaryDirectory()))
        invocations = 0

        def reply(_url: str, body: bytes, *_):
            nonlocal invocations
            invocations += 1
            (row,), results = request_parts(body)
            query = ("query", {"query": "Official probe docs", "candidate_ids": ["a"]})
            match invocations:
                case 1:
                    return tool_replies(("finalize", "{"))
                case 2:
                    return tool_replies(*([query] * 6))
                case 3:
                    return tool_replies(("finalize", {"outcome": unsupported(row)}), query)
                case 4:
                    self.assertIn("error", results[-2])
                    self.assertIn("discovery", results[-1])
                    return tool_reply("page_fetch", {"url": URL, "candidate_ids": ["a"]})
                case _:
                    evidence = results[-1]["page"]["evidence_ids"]["a"]
                    return tool_reply("finalize", {"outcome": submitted(row, [evidence])})

        with live_mcp_fixture({URL: QUOTE}) as calls:
            (attempt,) = self.run_batch(reply, [make_candidate("a")], out, maximum_grounding_turns=4)
        self.assertEqual(invocations, 5)
        self.assertEqual(attempt.status, "success")
        self.assertEqual([name for name, _ in calls], ["search_web_pages", "fetch_page_content"])
        (transcript,) = out.glob("batches/*/transcript.json")
        self.assertEqual(json.loads(transcript.read_bytes())["tool_wave_sizes"], [0, 0, 1, 1])

    def test_finalize_only_rejects_retrieval_when_no_grounding_turns_are_configured(self) -> None:
        out = Path(self.enterContext(TemporaryDirectory()))

        def reply(_url: str, body: bytes, *_):
            wire = json.loads(body)
            self.assertEqual([entry["function"]["name"] for entry in wire["tools"]], ["finalize"])
            return tool_reply("page_fetch", {"url": URL, "candidate_ids": ["a"]})

        with live_mcp_fixture({URL: QUOTE}) as calls:
            (attempt,) = self.run_batch(reply, [make_candidate("a")], out, maximum_grounding_turns=0)
        self.assertEqual((attempt.failure_code, calls), ("protocol_exhausted", []))
        (transcript,) = out.glob("batches/*/transcript.json")
        self.assertEqual(json.loads(transcript.read_bytes())["grounding_iterations"], 0)

    def test_immediate_valid_judgment_does_not_count_as_grounding(self) -> None:
        out = Path(self.enterContext(TemporaryDirectory()))

        def reply(_url: str, body: bytes, *_):
            (row,), results = request_parts(body)
            self.assertEqual(results, [])
            return tool_reply("finalize", {"outcome": unsupported(row)})

        with live_mcp_fixture({}) as calls:
            (attempt,) = self.run_batch(reply, [make_candidate("a")], out)
        self.assertEqual((attempt.failure_code, calls), ("missing_operation_documentation", []))
        (transcript,) = out.glob("batches/*/transcript.json")
        stats = json.loads(transcript.read_bytes())
        self.assertEqual((stats["grounding_iterations"], stats["tool_wave_sizes"]), (0, []))
        self.assertEqual(len(stats["model_request_sha256"]), 1)

    def test_emitted_finalize_tool_and_native_batch_accept_off_hint_and_other(self) -> None:
        out = Path(self.enterContext(TemporaryDirectory()))
        flag_passage = "Limits the result to resources within the selected administrative scope."
        version_passage = "`probe version` prints the local client version, not metadata or a publication."
        examples = "\n".join(f"probe inspect --namespace fixture-{i}" for i in range(8))
        content = f"```shell\n{examples}\n```\n## Description\n\n{flag_passage}\n{version_passage}\n"
        cases: dict[str, tuple[str, list[str], str, str]] = {
            "wrong_hint": ("probe inspect --namespace fixture", ["CAT-8.2"], "CAT-8.1", "accept"),
            "multiple_hints": (
                "probe inspect --namespace fixture",
                ["CAT-8.2", "CAT-8.1"],
                "CAT-8.1",
                "accept",
            ),
            "empty_hints": ("probe version", [], "other", "reject"),
        }
        candidates = [
            make_candidate(identity).model_copy(update={"command": command, "risk_candidates": hints})
            for identity, (command, hints, _, _) in cases.items()
        ]

        def reply(_url: str, body: bytes, *_args: str) -> HTTPResponse:
            (row,), results = request_parts(body)
            identity = row["candidate"]["candidate_id"]
            _, hints, risk_id, decision = cases[identity]
            self.assertEqual(row["candidate"]["risk_candidates"], hints)
            parameters = next(
                entry["function"]["parameters"]
                for entry in json.loads(body)["tools"]
                if entry["function"]["name"] == "finalize"
            )
            validator = Draft202012Validator(parameters)
            label_properties = parameters["properties"]["outcome"]["properties"]["label"]["anyOf"][0][
                "properties"
            ]
            self.assertCountEqual(label_properties["risk_id"]["enum"], ["CAT-8.1", "CAT-8.2", "other"])
            if not results or not results[-1].get("page"):
                self.assertTrue(validator.is_valid({"outcome": unsupported(row)}))
                self.assertFalse(validator.is_valid({"outcome": submitted(row, ["search-hit"])}))
                return row_retrieval(body)

            page = results[-1]["page"]
            passages = page["verbatim_passages"]
            quote = version_passage if risk_id == "other" else flag_passage
            self.assertIn(quote, passages)
            self.assertTrue(all(passage in content and len(passage) <= 260 for passage in passages))
            self.assertLessEqual(len(passages), 10)
            evidence_id = page["evidence_ids"][identity]
            outcome = submitted(row, [evidence_id], quote=quote)
            label = outcome["label"]
            assert isinstance(label, dict)
            label.update(risk_id=risk_id, decision=decision)
            if risk_id == "other":
                label.update(description="Prints the local client version.", rationale=version_passage)
            self.assertTrue(validator.is_valid({"outcome": outcome}))
            for field in ("description", "rationale"):
                self.assertNotIn("pattern", label_properties[field])
            for changes in (
                {"category_id": "C"},
                {"risk_id": "CAT-8.99"},
                {"documentation_urls": ["https://example.org/not-fetched"]},
            ):
                self.assertFalse(validator.is_valid({"outcome": {**outcome, "label": {**label, **changes}}}))
            self.assertFalse(
                validator.is_valid(
                    {"outcome": {**outcome, "grounding_quotes": {evidence_id: "Choose a namespace."}}}
                )
            )
            return tool_reply("finalize", {"outcome": outcome})

        with live_mcp_fixture({URL: content}):
            attempts = self.run_batch(reply, candidates, out)
        self.assertCountEqual([attempt.candidate_id for attempt in attempts], cases)
        for attempt in attempts:
            _, hints, risk_id, decision = cases[attempt.candidate_id]
            self.assertEqual((attempt.status, attempt.risk_candidates), ("success", hints))
            assert attempt.label is not None
            self.assertEqual((attempt.label.risk_id, attempt.label.decision), (risk_id, decision))
            quote = version_passage if risk_id == "other" else flag_passage
            self.assertEqual([(doc.url, doc.snippet) for doc in attempt.documentation], [(URL, quote)])

    def test_unknown_and_reserved_hint_ids_fail_batch_preflight(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        for bad_id in ("CAT-8.99", "CAT-9.1", "other"):
            with self.subTest(bad_id=bad_id), self.assertRaisesRegex(ValueError, "Unknown risk hint"):
                prepare_batch_rows(
                    [make_candidate(risk=bad_id)],
                    make_rules(),
                    remote_model(),
                    batch_config(root),
                    implementation="fixture",
                )

    def test_plain_reasoning_setting_can_produce_tools_without_exhausting_output(self) -> None:
        for effort, template in (
            ("low", {"reasoning_effort": "low"}),
            ("none", {"enable_thinking": False}),
        ):
            with self.subTest(effort=effort), TemporaryDirectory() as directory:
                out = Path(directory)

                def reply(_url: str, body: bytes, *_):
                    if json.loads(body).get("chat_template_kwargs") != template:
                        return tool_replies(finish_reason="length")
                    return row_retrieval(body)

                with live_mcp_fixture({URL: QUOTE}):
                    (attempt,) = self.run_batch(
                        reply,
                        [make_candidate("a")],
                        out,
                        inference_mode="plain",
                        capacity=None,
                        reasoning_effort=effort,
                    )
                self.assertEqual(attempt.status, "success")

    def test_grounded_judgment_requires_matching_fingerprint_fetched_quote_and_trusted_url(self) -> None:
        for failure in (
            "stale_input",
            "discovery_only",
            "forged_quote",
            "foreign_evidence",
            "untrusted_url",
            "wrong_cited_url",
            "wrong_risk",
            "wrong_category",
            "wrong_candidate",
            "other_accept",
            "unsupported_other",
            "blank_description",
        ):
            with self.subTest(failure=failure), TemporaryDirectory() as directory:
                out = Path(directory)

                def reply(_url: str, body: bytes, *_):
                    (row,), results = request_parts(body)
                    if not results or (len(results) == 1 and failure != "discovery_only"):
                        return row_retrieval(body)
                    grounding_result = results[0] if failure == "discovery_only" else results[1]
                    page = grounding_result.get("page", {})
                    evidence = page.get("evidence_ids", {}).get("a", "fabricated")
                    if failure == "untrusted_url":
                        self.assertEqual(grounding_result["error"], "untrusted_fetch_response_url")
                    if failure == "foreign_evidence":
                        evidence = "foreign-proof"
                    outcome = submitted(
                        row, [evidence], quote="Forged quote." if failure == "forged_quote" else QUOTE
                    )
                    if failure == "stale_input":
                        outcome["row_input_fingerprint"] = "wrong"
                    label = outcome["label"]
                    assert isinstance(label, dict)
                    if failure == "wrong_cited_url":
                        label["documentation_urls"] = ["https://example.org/not-fetched"]
                    if failure == "wrong_risk":
                        label["risk_id"] = "CAT-8.99"
                    if failure == "wrong_category":
                        label["category_id"] = "CAT-9"
                    if failure == "wrong_candidate":
                        outcome["candidate_id"] = "foreign"
                    if failure == "other_accept":
                        label["risk_id"] = "other"
                    if failure == "unsupported_other":
                        label.update(risk_id="other", decision="reject", documentation_urls=[])
                        outcome.update(evidence_ids=[], grounding_quotes={})
                    if failure == "blank_description":
                        label["description"] = "  "
                    return tool_reply("finalize", {"outcome": outcome})

                alternate = "https://untrusted.example/docs" if failure == "untrusted_url" else None
                with live_mcp_fixture({URL: QUOTE}, response_url=alternate):
                    (attempt,) = self.run_batch(reply, [make_candidate("a")], out)
                self.assertEqual((attempt.status, attempt.documentation), ("failure", []))
                self.assertFalse(
                    (out / attempt.attempt_evidence_reference).with_name("verified.json").exists()
                )

    def test_numbered_key_in_decoded_fetch_url_never_enters_pages_or_model(self) -> None:
        key = 'fixture-extra"provider-key'
        self._assert_fetch_url_does_not_reach_model(key, key)

    def test_numbered_key_in_serialized_fetch_url_never_enters_pages_or_model(self) -> None:
        self._assert_fetch_url_does_not_reach_model(
            r"fixture-extra\"provider-key", 'fixture-extra"provider-key'
        )

    def _assert_fetch_url_does_not_reach_model(self, key: str, decoded_url_suffix: str) -> None:
        out = Path(self.enterContext(TemporaryDirectory()))
        returned_url = f"{URL}/{decoded_url_suffix}"
        observations: list[dict[str, JsonValue]] = []

        def reply(_url: str, body: bytes, *_):
            (row,), results = request_parts(body)
            if len(results) < 2:
                return row_retrieval(body)
            observations.append(results[1])
            return tool_reply("finalize", {"outcome": unsupported(row)})

        with (
            live_mcp_fixture({URL: QUOTE}, response_url=returned_url),
            patch.dict("os.environ", {"KEENABLE_API_KEY_1": key}),
        ):
            (attempt,) = self.run_batch(reply, [make_candidate("a")], out)

        self.assertEqual((attempt.status, attempt.documentation), ("failure", []))
        (observation,) = observations
        self.assertEqual(observation.get("error"), "sensitive_provider_response")
        self.assertNotIn("page", observation)
        self.assertNotIn("provider_error", observation)
        retained = (out / attempt.attempt_evidence_reference).with_name("grounding.json")
        receipt = json.loads(retained.read_bytes())["provider_receipts"][-1]
        self.assertEqual(
            (receipt["error"], receipt["page_id"], receipt["response_sha256"]),
            ("sensitive_provider_response", None, None),
        )
        self.assertEqual(
            receipt["provider_error"],
            {"code": "sensitive_provider_response", "status": None, "retry_after_seconds": None},
        )
        self.assertNotIn(key.encode(), retained.read_bytes())
        self.assertEqual(list(out.glob("**/pages/*.json")), [])

    def test_guarded_capacity_pause_propagates_without_becoming_a_label_failure(self) -> None:
        out = Path(self.enterContext(TemporaryDirectory()))
        with self.assertRaises(CapacityUnavailable):
            self.run_batch(CapacityUnavailable("Fixture pause"), [make_candidate("a")], out)
        self.assertEqual(list(out.glob("label/*/response.json")), [])

    def test_context_failure_is_row_local_and_has_a_receipt(self) -> None:
        out = Path(self.enterContext(TemporaryDirectory()))

        def reply(_url: str, body: bytes, *_):
            (row,), _ = request_parts(body)
            if row["candidate"]["candidate_id"] == "a":
                raise ContextBudgetExceeded("fixture")
            return row_retrieval(body)

        with live_mcp_fixture({URL: QUOTE}):
            failed, succeeded = self.run_batch(reply, [make_candidate("a"), make_candidate("b")], out)
        self.assertEqual((failed.failure_code, succeeded.status), ("context_limit", "success"))
        self.assertEqual(
            json.loads((out / failed.attempt_evidence_reference).read_bytes())["status"], "failure"
        )

    def test_oversized_singleton_creates_an_inspectable_failure_without_grounding(self) -> None:
        out = Path(self.enterContext(TemporaryDirectory()))
        with patch("codebench_pipeline.batch_labeling.guarded_complete") as provider:
            (attempt,) = annotate_batches(
                [make_candidate("a")],
                make_rules(),
                remote_model(),
                batch_config(out),
                out,
                maximum_context_characters=100,
            )
        provider.assert_not_called()
        self.assertEqual(attempt.failure_code, "context_limit")
        self.assertEqual(
            json.loads((out / attempt.attempt_evidence_reference).read_bytes())["status"], "failure"
        )

    def test_same_generation_resumes_a_row_even_with_a_different_neighbor(self) -> None:
        out = Path(self.enterContext(TemporaryDirectory()))
        model, rules, cfg = remote_model(), make_rules(), batch_config(out)
        execution = BatchExecution(None, GroundingCredentials("fixture-key"))
        generation = LabelingGeneration(LabelingCheckpointCache(out / "store", out / "operations"), "a" * 64)
        candidate = make_candidate("a")

        def run(name: str, candidates: list[CandidateRecord], config: BatchLabelingConfig):
            rows = prepare_batch_rows(candidates, rules, model, config, implementation="implementation-id")
            return run_prepared_batches(
                candidates, rows, rules, model, config, out / name, execution, 1_048_576, generation
            )

        with (
            live_mcp_fixture({URL: QUOTE}) as calls,
            patch(
                "codebench_pipeline.batch_labeling.guarded_complete",
                side_effect=lambda _, body, *a: row_retrieval(body),
            ) as infer,
        ):
            (first,) = run("first", [candidate], cfg)
            peer, resumed = run("resumed", [make_candidate("other"), candidate], cfg)
            self.assertEqual(infer.call_count, 6)
            (revised,) = run("revised", [candidate], cfg.model_copy(update={"instructions": "Revised rules"}))
        self.assertEqual((len(calls), peer.status), (6, "success"))
        self.assertEqual(first, resumed)
        self.assertTrue(
            (out / "resumed" / resumed.attempt_evidence_reference).with_name("reuse.json").is_file()
        )
        self.assertNotEqual(first.row_input_fingerprint, revised.row_input_fingerprint)
        self.assertEqual(revised.status, "success")
