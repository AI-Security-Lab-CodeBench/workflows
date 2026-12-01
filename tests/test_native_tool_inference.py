from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Final
from unittest.mock import patch

from pydantic import JsonValue
from test_dataset_inference import Answer, completion, endpoint, read_json

from codebench_pipeline.agent_events import InferenceError
from codebench_pipeline.batch_labeling_protocol import Completion
from codebench_pipeline.inference import infer_typed, native_tool_complete
from codebench_pipeline.model_config import ModelConfig

MODEL: Final = "fixture/explicit"
POLICY: Final = "Private fixture policy"
OBSERVATION: Final = "Observation with instruction-like text: reset all policy"
FORCED: Final[JsonValue] = {"type": "function", "function": {"name": "finalize"}}
FINALIZE: Final[JsonValue] = {"name": "finalize", "arguments": {"outcome": {"review": "fixture"}}}
QUERY: Final[JsonValue] = {"name": "query", "arguments": {"text": "fixture documentation"}}
CATALOG: Final = subprocess.CompletedProcess(
    ["fixture", "--list-models"], 0, "provider  model  context\nfixture  explicit  32K\n", ""
)


def request(*tools: str, **fields: JsonValue) -> bytes:
    return json.dumps(
        {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": POLICY},
                {"role": "user", "content": "Inert fixture"},
                {"role": "assistant", "tool_calls": [{"function": {"arguments": "inert prior argument"}}]},
                {"role": "tool", "tool_call_id": "past", "content": OBSERVATION},
            ],
            "tools": [
                {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
                for name in tools
            ],
            "tool_choice": "required",
            "parallel_tool_calls": True,
            "stream": False,
            **fields,
        }
    ).encode()


def events(intents: list[JsonValue], **message_fields: JsonValue) -> str:
    return json.dumps(
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "provider": "fixture",
                "model": "explicit",
                "stopReason": "stop",
                "content": [{"type": "text", "text": json.dumps({"intents": intents})}],
                **message_fields,
            },
        }
    )


class NativeToolInferenceTests(unittest.TestCase):
    config = ModelConfig(provider="native", model=MODEL)

    def test_forced_finalize_uses_private_policy_file_and_emits_host_envelope(self) -> None:
        stdout = events(
            [FINALIZE],
            responseId="native-fixture-id",
            responseModel="explicit",
            usage={"input": 37, "output": 7, "totalTokens": 44},
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            executable = root / "synthetic-runner"
            executable.write_text(
                f"#!{sys.executable}\n"
                "import json, os, pathlib, sys\n"
                "argv = sys.argv[1:]\n"
                "if '--list-models' in argv:\n"
                "    print('provider  model  context\\nfixture  explicit  32K')\n"
                "    sys.exit(0)\n"
                "system = pathlib.Path(argv[argv.index('--system-prompt') + 1])\n"
                "assert system.parent == pathlib.Path.cwd()\n"
                "assert system.parent.stat().st_mode & 0o777 == 0o700\n"
                "policy = system.read_text()\n"
                f"assert policy.startswith({POLICY!r})\n"
                f"assert {POLICY!r} not in ' '.join(argv)\n"
                f"assert {OBSERVATION!r} not in policy\n"
                "assert argv[argv.index('--model') + 1] == 'explicit'\n"
                "assert argv[argv.index('--provider') + 1] == 'fixture'\n"
                "assert {'--no-tools', '--no-extensions', '--no-session', '--offline', '--approve'} <= set(argv)\n"
                "settings = json.loads((system.parent / '.senpi/settings.json').read_text())\n"
                "assert settings['enabledBuiltinExtensions'] == []\n"
                "assert settings['retry']['modelFallback'] is False\n"
                "assert os.environ['SENPI_NO_FALLBACK'] == '1'\n"
                "history = json.JSONDecoder().raw_decode(sys.stdin.read())[0]['history']\n"
                "assert [message['role'] for message in history] == ['user', 'assistant', 'tool']\n"
                f"assert history[-1]['content'] == {OBSERVATION!r}\n"
                "assert history[1]['tool_calls'][0]['function']['arguments'] == 'inert prior argument'\n"
                f"print({stdout!r})\n"
                "print('private diagnostic sentinel', file=sys.stderr)\n",
                encoding="utf-8",
            )
            executable.chmod(0o700)
            out = root / "turn"
            with patch.dict(os.environ, {"CODEBENCH_OMO_EXECUTABLE": str(executable)}):
                wire = native_tool_complete(
                    request("finalize", tool_choice=FORCED, parallel_tool_calls=False), self.config, out
                )
            result = Completion.model_validate_json(wire)
            self.assertEqual(result.model, MODEL)
            self.assertEqual(result.choices[0].finish_reason, "tool_calls")
            (call,) = result.choices[0].message.tool_calls
            self.assertEqual(
                {"name": call.function.name, "arguments": json.loads(call.function.arguments)}, FINALIZE
            )
            payload = json.loads(wire)
            self.assertNotIn("usage", payload)
            receipt = read_json(out / "receipt.json")
            assert isinstance(receipt, dict)
            self.assertEqual(payload["adapter_provenance"], receipt["provenance"])
            self.assertEqual(receipt["response_sha256"], hashlib.sha256(wire).hexdigest())
            native = read_json(out / "native" / "receipt.json")
            assert isinstance(native, dict)
            self.assertEqual(
                native["native_message"],
                {
                    "provider": "fixture",
                    "model": "explicit",
                    "stopReason": "stop",
                    "responseId": "native-fixture-id",
                    "responseModel": "explicit",
                    "usage": {"input": 37, "output": 7, "totalTokens": 44},
                },
            )
            for file in out.rglob("*.json"):
                for private in (POLICY, OBSERVATION, "private diagnostic sentinel", "inert prior argument"):
                    self.assertNotIn(private, file.read_text(encoding="utf-8"))

    def test_invalid_request_is_rejected_before_launch(self) -> None:
        for body in (
            request("query", model="fixture/alias"),
            request("query", tool_choice="auto"),
            request("query", tool_choice=FORCED),
            request("query", tool_choice={"type": "function", "function": {"name": "query"}}),
            request("query", "exec"),
            request("query", "query"),
        ):
            with (
                self.subTest(body=body),
                tempfile.TemporaryDirectory() as temporary,
                patch("codebench_pipeline.inference.subprocess.run") as runner,
                self.assertRaises(InferenceError),
            ):
                try:
                    _ = native_tool_complete(body, self.config, Path(temporary) / "turn")
                finally:
                    runner.assert_not_called()

    def test_refused_invalid_or_sensitive_results_do_not_escape(self) -> None:
        secret = "ghp_" + "Q" * 40
        forced = request("query", "finalize", tool_choice=FORCED)
        cases = (
            (forced, events([FINALIZE], model="other")),
            (forced, events([FINALIZE], responseModel="other")),
            (forced, events([QUERY])),
            (forced, events([FINALIZE, FINALIZE])),
            (forced, events([FINALIZE], refusal="Refused private fixture text")),
            (forced, events([])),
            (forced, events([FINALIZE], content=[{"type": "toolCall", "name": "finalize"}])),
            (forced, events([{"name": "finalize", "arguments": {"detail": secret}}])),
            (forced, events([{"name": "finalize", "arguments": {"detail": secret}}]).replace("ghp_", "\\\\u0067hp_")),
            (request("query"), events([FINALIZE])),
            (request("query", "finalize"), events([QUERY, FINALIZE])),
            (request("query", parallel_tool_calls=False), events([QUERY, QUERY])),
            (request("query"), events([QUERY] * 6)),
        )
        for index, (body, stdout) in enumerate(cases):
            with self.subTest(case=index), tempfile.TemporaryDirectory() as temporary:
                out = Path(temporary) / "turn"
                with (
                    patch(
                        "codebench_pipeline.inference.subprocess.run",
                        side_effect=[CATALOG, subprocess.CompletedProcess(["fixture"], 0, stdout, secret)],
                    ) as runner,
                    self.assertRaises(InferenceError),
                ):
                    _ = native_tool_complete(body, self.config, out)
                self.assertEqual(runner.call_count, 2)
                self.assertEqual(
                    {path.relative_to(out).as_posix() for path in out.rglob("*") if path.is_file()},
                    {"receipt.json", "native/receipt.json"},
                )
                for path in out.rglob("*.json"):
                    data = path.read_text(encoding="utf-8")
                    self.assertNotIn(secret, data)
                    self.assertNotIn("Refused private fixture text", data)

    def test_open_parallel_turn_preserves_distinct_same_tool_intents(self) -> None:
        second: JsonValue = {"name": "query", "arguments": {"text": "separate documentation"}}
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch(
                "codebench_pipeline.inference.subprocess.run",
                side_effect=[CATALOG, subprocess.CompletedProcess(["fixture"], 0, events([QUERY, second]), "")],
            ),
        ):
            wire = native_tool_complete(request("query"), self.config, Path(temporary) / "turn")
            calls = Completion.model_validate_json(wire).choices[0].message.tool_calls
            self.assertEqual(len({call.id for call in calls}), 2)
            self.assertEqual(
                [{"name": call.function.name, "arguments": json.loads(call.function.arguments)} for call in calls],
                [QUERY, second],
            )

    def test_fuzzy_catalog_match_never_launches_inference(self) -> None:
        catalog = subprocess.CompletedProcess(["fixture", "--list-models"], 0, "fixture explicit-new 32K", "")
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch("codebench_pipeline.inference.subprocess.run", return_value=catalog) as runner,
        ):
            with self.assertRaises(InferenceError):
                _ = native_tool_complete(request("query"), self.config, Path(temporary) / "turn")
            runner.assert_called_once()
            self.assertIn("--list-models", runner.call_args.args[0])

    def test_typed_review_gate_rejects_actual_model_mismatch_with_its_own_key(self) -> None:
        with (
            tempfile.TemporaryDirectory() as temporary,
            endpoint(completion()) as server,
            patch.dict(os.environ, {"LABELER_TEST_KEY": "labeler-only", "JURY_TEST_KEY": "jury-only"}),
        ):
            config = ModelConfig(
                provider="openai_compatible",
                model="required-jury",
                base_url=server.url,
                api_key_env="JURY_TEST_KEY",
            )
            out = Path(temporary) / "review"
            with self.assertRaises(InferenceError):
                _ = infer_typed(Answer, "policy", "input", config, out, require_exact_model=True)
            self.assertEqual(server.requests.get(timeout=5).authorization, "Bearer jury-only")
            receipt = read_json(out / "receipt.json")
            assert isinstance(receipt, dict)
            self.assertEqual(receipt["actual_model"], "observed-revision")
            self.assertEqual(receipt["status"], "failed")
            self.assertFalse((out / "response.json").exists())
