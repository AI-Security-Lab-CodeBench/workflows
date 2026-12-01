from collections.abc import Generator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from unittest import TestCase

from jsonschema import Draft202012Validator
from jsonschema.protocols import Validator
from pydantic import JsonValue, TypeAdapter
from test_batch_labeling import QUOTE, URL, make_candidate, make_rules, submitted

from codebench_pipeline.agent_events import InferenceError
from codebench_pipeline.batch_labeling_protocol import OfferedPassages, RowInput, submitted_value
from codebench_pipeline.labeling_jury_protocol import JuryVerdict
from codebench_pipeline.labeling_provider import StrictHTTP, StrictSolo, TypedJury
from codebench_pipeline.model_config import ModelConfig

_OBJECT = TypeAdapter(dict[str, JsonValue])
_TOOLS = TypeAdapter(list[dict[str, JsonValue]])
_VALIDATOR: type[Validator] = Draft202012Validator
_KEY = "synthetic-strict-role-key"
_MODEL = "fixture/exact"
_FORCED: dict[str, JsonValue] = {"type": "function", "function": {"name": "finalize"}}


@contextmanager
def _endpoint(
    response: bytes, status: int = 200
) -> Generator[tuple[ModelConfig, list[tuple[str, str | None, bytes]]]]:
    captured: list[tuple[str, str | None, bytes]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            captured.append((self.path, self.headers.get("Authorization"), body))
            self.send_response_only(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            _ = self.wfile.write(response)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield ModelConfig(
                provider="openai_compatible", base_url=f"http://127.0.0.1:{server.server_port}/v1",
                model=_MODEL, api_key_env="TEST_LABELING_PROVIDER_KEY", timeout_seconds=2,
            ), captured
        finally:
            server.shutdown()
            thread.join()


def _completion(
    message: dict[str, JsonValue], finish: str = "stop", model: str = _MODEL
) -> bytes:
    return _OBJECT.dump_json({
        "id": "synthetic-response", "model": model,
        "choices": [{"index": 0, "finish_reason": finish, "message": {"role": "assistant", **message}}],
    })


def _finalize(arguments: dict[str, JsonValue]) -> dict[str, JsonValue]:
    return {"tool_calls": [{
        "id": "synthetic-tool-id", "type": "function",
        "function": {"name": "finalize", "arguments": _OBJECT.dump_json(arguments).decode()},
    }]}


class StrictLabelingProviderTests(TestCase):
    def test_jury_sends_strict_closed_nested_schema_and_parses_exact_model(self) -> None:
        verdict: dict[str, JsonValue] = {
            "draft_sha256": "a" * 64, "verdict": "disagree",
            "disagreements": [{"field": "decision", "detail": "Not supported", "evidence_id": "b" * 64, "quote": QUOTE}],
        }
        with _endpoint(_completion({"content": _OBJECT.dump_json(verdict).decode()})) as (model, captured):
            actual = TypedJury(StrictHTTP(model, _KEY)).judge("fixture policy", "fixture proposal")
        self.assertEqual(JuryVerdict.model_validate_json(actual).model_dump(mode="json"), verdict)
        (path, credential, raw) = captured[0]
        self.assertEqual((path, credential), ("/v1/chat/completions", f"Bearer {_KEY}"))
        wire = _OBJECT.validate_json(raw)
        self.assertEqual(wire["model"], _MODEL)
        self.assertNotIn("tools", wire)
        output = _OBJECT.validate_python(wire["response_format"])
        self.assertEqual(output["type"], "json_schema")
        definition = _OBJECT.validate_python(output["json_schema"])
        self.assertIs(definition["strict"], True)
        schema = _OBJECT.validate_python(definition["schema"])
        defs = _OBJECT.validate_python(schema["$defs"])
        for node in (schema, _OBJECT.validate_python(defs["GroundedDisagreement"])):
            self.assertIs(node["additionalProperties"], False)
            self.assertEqual(node["required"], list(_OBJECT.validate_python(node["properties"])))
        self.assertTrue(_VALIDATOR(schema).is_valid(verdict))

    def test_jury_fails_closed_without_retry_or_model_substitution(self) -> None:
        text = '{"draft_sha256":"' + "a" * 64 + '","verdict":"agree","disagreements":[]}'
        for name, raw, status in (
            ("refusal", _completion({"content": text, "refusal": "refused"}), 200),
            ("truncation", _completion({"content": text}, "length"), 200),
            ("wrong model", _completion({"content": text}, model="fixture/fallback"), 200),
            ("wrong schema", _completion({"content": text.replace('"agree"', '"maybe"')}), 200),
            ("unsupported", _OBJECT.dump_json({"error": _KEY}), 400),
        ):
            with self.subTest(name=name), _endpoint(raw, status) as (model, captured):
                with self.assertRaises(InferenceError) as error:
                    _ = TypedJury(StrictHTTP(model, _KEY)).judge("rule", "draft")
                self.assertNotIn(_KEY, str(error.exception))
                self.assertEqual(len(captured), 1)
                self.assertEqual(_OBJECT.validate_json(captured[0][2])["model"], _MODEL)

    def test_forced_finalize_preserves_wire_envelope_and_normalizes_unselected_quotes(self) -> None:
        candidate, rules = make_candidate(), make_rules()
        row = RowInput(candidate, "c" * 64)
        evidence = {"offered": OfferedPassages(URL, (QUOTE,)), "unused": OfferedPassages(URL, ("Other quote.",))}
        outcome = submitted({
            "candidate": candidate.model_dump(mode="json"),
            "row_input_fingerprint": row.fingerprint, "allowed_risk_ids": [rules.risks[0].id],
        }, ["offered"])
        outcome["grounding_quotes"] = {"offered": QUOTE, "unused": None}
        body = _OBJECT.dump_json({
            "model": _MODEL, "tools": [row.finalize_tool(rules, evidence)],
            "messages": [{"role": "user", "content": "fixture"}], "stream": False, "tool_choice": _FORCED,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        raw = _completion(_finalize({"outcome": outcome}), "tool_calls")
        with _endpoint(raw) as (model, captured):
            turn = StrictSolo(model).prepare(body)
            actual = StrictHTTP(model, _KEY).send(turn.body)
            turn.validate(actual)
        for name, invalid in (
            ("missing nullable property", _completion(_finalize({
                "outcome": {**outcome, "grounding_quotes": {"offered": QUOTE}},
            }), "tool_calls")),
            ("extra property", _completion(_finalize({
                "outcome": {**outcome, "grounding_quotes": {"offered": QUOTE, "unused": None, "foreign": QUOTE}},
            }), "tool_calls")),
            ("unoffered quote", _completion(_finalize({
                "outcome": {**outcome, "grounding_quotes": {"offered": "invented quote", "unused": None}},
            }), "tool_calls")),
            ("local string limit", _completion(_finalize({
                "outcome": {**outcome, "failure_detail": "x" * 1201},
            }), "tool_calls")),
            ("wrong model", _completion(_finalize({"outcome": outcome}), "tool_calls", "fixture/fallback")),
            ("wrong tool", raw.replace(b'"finalize"', b'"page_fetch"')),
            ("multiple calls", _completion({
                "tool_calls": _TOOLS.validate_python(_finalize({"outcome": outcome})["tool_calls"]) * 2,
            }, "tool_calls")),
            ("truncation", _completion(_finalize({"outcome": outcome}), "length")),
            ("refusal", _completion({**_finalize({"outcome": outcome}), "refusal": "refused"}, "tool_calls")),
            ("textual simulation", _completion({"content": str(_finalize({"outcome": outcome}))})),
        ):
            with self.subTest(name=name), _endpoint(invalid) as (model, rejected_requests):
                with self.assertRaises(InferenceError):
                    turn.validate(StrictHTTP(model, _KEY).send(turn.body))
                self.assertEqual(len(rejected_requests), 1)
        self.assertEqual(actual, raw)
        self.assertEqual(captured, [("/v1/chat/completions", f"Bearer {_KEY}", turn.body)])
        wire = _OBJECT.validate_json(captured[0][2])
        self.assertEqual(wire["tool_choice"], _FORCED)
        self.assertIs(wire["parallel_tool_calls"], False)
        self.assertNotIn("chat_template_kwargs", wire)
        (tool,) = _TOOLS.validate_python(wire["tools"])
        function = _OBJECT.validate_python(tool["function"])
        self.assertIs(function["strict"], True)
        schema = _OBJECT.validate_python(function["parameters"])
        self.assertTrue(_VALIDATOR(schema).is_valid({"outcome": outcome}))
        parsed = row.parse(submitted_value(_OBJECT.dump_json({"outcome": outcome}).decode(), strict_quotes=True))
        self.assertEqual(parsed.grounding_quotes, {"offered": QUOTE})

    def test_unsupported_auth_relaxed_mode_and_missing_credential_never_send(self) -> None:
        with _endpoint(b"{}") as (compatible, captured):
            native = ModelConfig(provider="native", model="chatgpt-subscription/gpt-6-luna")
            relaxed = compatible.model_copy(update={"structured_output": "json_object"})
            for model, expected in (
                (native, "Native authentication"),
                (relaxed, "strict JSON Schema endpoint"),
                (compatible, "credential is missing"),
            ):
                with self.subTest(model=model.model, error=expected), self.assertRaisesRegex(InferenceError, expected):
                    _ = TypedJury(StrictHTTP(model)).judge("rule", "draft")
            for model in (native, relaxed):
                with self.subTest(model=model.model), self.assertRaises(InferenceError):
                    _ = StrictSolo(model).prepare(b"{}")
        self.assertEqual(captured, [])
