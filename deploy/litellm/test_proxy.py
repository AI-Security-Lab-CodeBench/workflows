"""Synthetic acceptance test; run inside the pinned LiteLLM image."""

import concurrent.futures
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

MODEL = "qwen4-35b-a3b-fp8"
OLD_ALIAS = "qwen38-27b-fp8"
BACKEND_KEY = "synthetic-upstream-key"


class Fixture(BaseHTTPRequestHandler):
    gate = threading.Condition()
    starts: list[str] = []
    repeated_failures: list[float] = []
    active = 0
    peak = 0
    release_first = threading.Event()
    release = threading.Event()
    telemetry = "healthy"
    metrics_model = OLD_ALIAS

    def log_message(self, format: str, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        if self.path != "/metrics":
            self.reply(404, {"error": "Unknown route"})
            return
        if self.headers.get("Authorization") != f"Bearer {BACKEND_KEY}":
            self.reply(401, {"error": "Invalid upstream credential"})
            return
        state = Fixture.telemetry
        gauges = {
            "num_requests_running": Fixture.active,
            "num_requests_waiting": int(state == "queue"),
            "kv_cache_usage_perc": 0.5 if state == "kv" else 0.0,
        }
        if state == "missing":
            del gauges["kv_cache_usage_perc"]
        metrics = "".join(
            f'# TYPE vllm:{name} gauge\nvllm:{name}{{engine="0",model_name="{Fixture.metrics_model}"}} {value}\n'
            for name, value in gauges.items()
        ).encode()
        self.send_response(200)
        if state == "stale":
            self.send_header("Age", "10")
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(metrics)))
        self.end_headers()
        self.wfile.write(metrics)

    def do_POST(self) -> None:
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/codex/responses":
            assert self.headers["Authorization"] == "Bearer synthetic-luna-token"
            assert payload["model"] == "gpt-6-luna"
            self.reply(200, {
                "id": "resp-synthetic", "object": "response", "model": "gpt-6-luna",
                "created_at": 1, "status": "completed", "parallel_tool_calls": False,
                "output": [{
                    "id": "msg-synthetic", "type": "message", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": "synthetic Luna", "annotations": []}],
                }],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            })
            return
        if self.headers.get("Authorization") != f"Bearer {BACKEND_KEY}":
            self.reply(401, {"error": "Invalid upstream credential"})
            return
        assert payload["model"] == MODEL
        tag = payload["messages"][-1]["content"]
        assert isinstance(tag, str)
        if self.path == "/tokenize":
            assert payload["chat_template_kwargs"] == {"reasoning_effort": "high", "preserve_thinking": False}
            self.reply(200, {"count": 128 if tag == "bounded-too-large" else 8, "max_model_len": 128})
            return
        if tag.startswith("bounded-"):
            assert payload["thinking_token_budget"] == 12
            assert payload["chat_template_kwargs"] == {"reasoning_effort": "high", "preserve_thinking": False}
            if tag == "bounded-judge":
                assert payload["response_format"]["format"]["max_whitespace_cnt"] == 1
            else:
                assert payload["tool_choice"] == "auto"
                grammar = json.loads(payload["structured_outputs"]["structural_tag"])
                content = grammar["format"]["content"]
                assert content["type"] == "or" and len(content["elements"]) == 2
                assert content["elements"][0] == {"type": "sequence", "elements": [
                    {
                        "type": "tag", "begin": "<parameter=ok>", "end": "</parameter>\n",
                        "content": {
                            "type": "json_schema", "json_schema": {"type": "boolean"},
                            "style": "json", "max_whitespace_cnt": 1,
                        },
                    },
                    {
                        "type": "tag", "begin": "<parameter=note>", "end": "</parameter>\n",
                        "content": {"type": "regex", "pattern": "^[a-z]{1,8}$"},
                    },
                ]}
                properties = payload["tools"][0]["function"]["parameters"]["properties"]
                assert properties == {
                    "ok": {"type": "boolean"},
                    "note": {"anyOf": [{"type": "string", "pattern": "^[a-z]{1,8}$"}, {"enum": [""]}]},
                }
        with self.gate:
            self.starts.append(tag)
            if tag == "fail-always":
                self.repeated_failures.append(time.monotonic())
            Fixture.active += 1
            Fixture.peak = max(Fixture.peak, Fixture.active)
            self.gate.notify_all()
        try:
            if tag == "long-0":
                self.release_first.wait(10)
            elif tag.startswith("long-"):
                self.release.wait(10)
            if tag == "fail-always" or (tag == "fail-once" and self.starts.count(tag) == 1):
                status = 500
                result: dict[str, object] = {"error": {"message": f"private upstream {self.server.server_address}"}}
            else:
                status = 200
                choice: dict[str, object] = {
                    "index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "synthetic"},
                }
                result = {
                    "id": f"cmpl-{tag}", "object": "chat.completion", "created": 1, "model": MODEL,
                    "choices": [choice],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
                if tag.startswith("bounded-"):
                    result["usage"] = {
                        "prompt_tokens": 8, "completion_tokens": 13, "total_tokens": 21,
                        "completion_tokens_details": {"reasoning_tokens": 12},
                    }
                if payload.get("tools"):
                    if not tag.startswith("bounded-"):
                        assert payload["chat_template_kwargs"] == {"enable_thinking": False}
                    choice["finish_reason"] = "tool_calls"
                    choice["message"] = {
                        "role": "assistant", "content": None,
                        "tool_calls": [{
                            "id": "call_1", "type": "function",
                            "function": {
                                "name": "submit", "arguments": json.dumps(
                                    {"ok": True, "note": "complete"} if tag.startswith("bounded-") else {"ok": True},
                                ),
                            },
                        }],
                    }
                if tag in {"length-always", "length-text", "length-auto", "bounded-length"} or (
                    tag == "length-once" and self.starts.count(tag) == 1
                ):
                    choice.update(finish_reason="length", message={"role": "assistant", "content": "partial"})
                if tag.startswith("bad-args"):
                    function = payload["tools"][0]["function"]
                    assert bool(function.get("strict")) == (self.starts.count(tag) > 1)
                    if not function.get("strict") or tag == "bad-args-always":
                        choice["message"] = {"role": "assistant", "tool_calls": [
                            {"id": "bad", "type": "function", "function": {"name": "submit", "arguments": '{"ok":"wrong type"}'}},
                        ]}
            self.reply(status, result)
        finally:
            with self.gate:
                Fixture.active -= 1

    def reply(self, status: int, result: dict[str, object]) -> None:
        encoded = json.dumps(result).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


class ProxyTest(unittest.TestCase):
    def test_scoped_route_and_shared_fair_limit(self) -> None:
        with (
            ThreadingHTTPServer(("127.0.0.1", 0), Fixture) as upstream,
            tempfile.TemporaryDirectory() as state,
        ):
            thread = threading.Thread(target=upstream.serve_forever, daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{upstream.server_port}"
            key = "sk-" + secrets.token_hex(32)
            chatgpt = Path(state) / "chatgpt"
            chatgpt.mkdir()
            (chatgpt / "auth.json").write_text(json.dumps({
                "access_token": "synthetic-luna-token", "account_id": "synthetic-account",
                "expires_at": time.time() + 3600,
            }))
            proxy_env = {
                **os.environ,
                "CODEBENCH_QWEN_BACKEND_URL": url + "/v1",
                "CODEBENCH_QWEN_API_KEY": BACKEND_KEY,
                "CODEBENCH_QWEN_CONCURRENCY": "2",
                "CODEBENCH_QWEN_METRICS_MODEL": OLD_ALIAS,
                "CODEBENCH_INFERENCE_MAX_WAITING_PER_ROLE": "2",
                "CODEBENCH_INFERENCE_STATE_DIR": state,
                "CHATGPT_API_BASE": url + "/codex",
                "CHATGPT_TOKEN_DIR": str(chatgpt),
                "CODEBENCH_LITELLM_API_KEY": key,
                "CODEBENCH_LITELLM_QWEN_ONLY": "0",
                "LITELLM_MASTER_KEY": "sk-" + secrets.token_hex(32),
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                "LITELLM_TELEMETRY": "False",
            }
            proxy = subprocess.Popen([sys.executable, str(Path(__file__).with_name("serve.py"))], env=proxy_env)
            try:
                self.wait_ready(proxy)
                self.exercise(key, url, Path(state))
            finally:
                Fixture.release_first.set()
                Fixture.release.set()
                proxy.terminate()
                proxy.wait(timeout=20)
            proxy_env["CODEBENCH_LITELLM_QWEN_ONLY"] = "1"
            proxy = subprocess.Popen([sys.executable, str(Path(__file__).with_name("serve.py"))], env=proxy_env)
            try:
                self.wait_ready(proxy)
                with self.assertRaises(HTTPError) as failure:
                    urlopen("http://127.0.0.1:4000/health/readiness", timeout=5)
                with failure.exception as response:
                    self.assertEqual(response.status, 503)
                print("Qwen stayed fenced after process replacement")
                self.assert_models(key, [MODEL])
                with self.assertRaises(HTTPError) as rejected:
                    urlopen(Request(
                        "http://127.0.0.1:4000/v1/responses",
                        data=b'{"model":"gpt-6-luna","input":"synthetic"}',
                        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
                    ), timeout=5)
                with rejected.exception as response:
                    self.assertEqual(response.status, 400)
                print("Qwen-only deployment rejected Luna")
            finally:
                proxy.terminate()
                proxy.wait(timeout=20)

            marker = Path(state) / "qwen-inflight"
            self.assertTrue(marker.exists())
            marker.unlink()
            proxy_env["CODEBENCH_QWEN_MAX_RETRIES"] = "0"
            proxy_env.pop("CODEBENCH_QWEN_METRICS_MODEL")
            Fixture.metrics_model = MODEL
            proxy = subprocess.Popen([sys.executable, str(Path(__file__).with_name("serve.py"))], env=proxy_env)
            try:
                self.wait_ready(proxy)
                self.assertEqual(self.fail_always(key, timeout=9), 502)
                self.assertEqual(len(Fixture.repeated_failures), 5)
                print("Setting retry count to zero returned the first 502")
            finally:
                proxy.terminate()
                proxy.wait(timeout=20)
                upstream.shutdown()

    def wait_ready(self, proxy: subprocess.Popen[bytes]) -> None:
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline and proxy.poll() is None:
            try:
                with urlopen("http://127.0.0.1:4000/health/liveliness", timeout=1) as response:
                    self.assertEqual(response.status, 200)
                    return
            except URLError:
                time.sleep(0.1)
        self.fail(f"LiteLLM not ready: {proxy.poll()}")

    def assert_models(self, key: str, models: list[str]) -> None:
        request = Request("http://127.0.0.1:4000/v1/models", headers={"Authorization": f"Bearer {key}"})
        with urlopen(request, timeout=5) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(json.load(response), {
                "object": "list",
                "data": [
                    {"id": model, "object": "model", "created": 0, "owned_by": "codebench"}
                    for model in models
                ],
            })

    def exercise(self, key: str, backend_url: str, state: Path) -> None:
        endpoint = "http://127.0.0.1:4000"

        def call(
            tag: str, group: str = "labeling", *, bearer: str = key,
            path: str = "/v1/chat/completions", **fields: object,
        ) -> tuple[int, dict[str, Any]]:
            body = json.dumps({
                "model": MODEL, "max_completion_tokens": 32, "stream": False,
                "messages": [{"role": "user", "content": tag}], **fields,
            }).encode()
            request = Request(endpoint + path, data=body, headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {bearer}",
                "X-CodeBench-Inference-Agent": group,
            })
            try:
                response = urlopen(request, timeout=15)
            except HTTPError as error:
                response = error
            with response:
                result = response.read()
                self.assertNotIn(backend_url.encode(), result)
                self.assertNotIn(backend_url, str(response.headers))
                self.assertNotIn("x-litellm-model-api-base", response.headers)
                self.assertNotIn("x-codebench-tool-error", response.headers)
                status = response.status
                assert isinstance(status, int)
                return status, json.loads(result)

        models_url = endpoint + "/v1/models"
        for headers in ({}, {"Authorization": "Bearer wrong"}):
            with self.assertRaises(HTTPError) as rejected:
                urlopen(Request(models_url, headers=headers), timeout=5)
            with rejected.exception as response:
                self.assertEqual(response.status, 401)
        self.assert_models(key, [MODEL, "gpt-6-luna"])
        self.assertEqual(call("blocked", path="/v1/models")[0], 403)
        self.assertEqual(call("blocked", bearer="wrong")[0], 401)
        self.assertEqual(call("blocked", api_base="http://example.invalid")[0], 400)
        self.assertEqual(call("blocked", path="/key/generate")[0], 403)
        self.assertEqual(call("blocked", stream=True)[0], 400)
        self.assertEqual(call("blocked", model=OLD_ALIAS)[0], 400)
        with self.assertRaises(HTTPError) as direct:
            urlopen(Request(
                backend_url + "/v1/chat/completions", data=b"{}",
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
            ), timeout=5)
        with direct.exception as response:
            self.assertEqual(response.status, 401)
        self.assertEqual(Fixture.starts, [])
        status, result = call(
            "tool", tools=[{"type": "function", "function": {
                "name": "submit", "parameters": {"type": "object"},
            }}], tool_choice="required", chat_template_kwargs={"enable_thinking": False},
        )
        self.assertEqual(status, 200, result)
        self.assertEqual(result["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(result["model"], MODEL)

        bounded: dict[str, object] = {
            "thinking_token_budget": 12, "reasoning_effort": "medium", "parallel_tool_calls": False,
            "tool_choice": "required", "tools": [{"type": "function", "function": {
                "name": "submit", "strict": True,
                "parameters": {"anyOf": [
                    {
                        "type": "object", "required": ["ok", "note"], "additionalProperties": False,
                        "properties": {
                            "ok": {"type": "boolean"}, "note": {"type": "string", "pattern": "^[a-z]{1,8}$"},
                        },
                    },
                    {
                        "type": "object", "required": ["ok", "note"], "additionalProperties": False,
                        "properties": {"ok": {"type": "boolean"}, "note": {"enum": [""]}},
                    },
                ]},
            }}],
        }
        self.assertEqual(call("bounded-medium", **bounded)[0], 200)
        self.assertEqual(call(
            "bounded-judge", reasoning_effort="high", thinking_token_budget=12,
            response_format={"type": "json_schema", "json_schema": {
                "name": "judge", "schema": {"type": "object", "properties": {}, "additionalProperties": False},
                "strict": True,
            }},
        )[0], 200)
        self.assertEqual(call("bounded-too-large", **bounded)[0], 400)
        self.assertNotIn("bounded-too-large", Fixture.starts)
        self.assertEqual(call("bounded-length", **bounded)[0], 422)
        self.assertEqual(Fixture.starts.count("bounded-length"), 1)

        def tool_case(tag: str, choice: object) -> tuple[int, dict[str, Any]]:
            return call(
                tag, tool_choice=choice, chat_template_kwargs={"enable_thinking": False},
                tools=[{"type": "function", "function": {"name": "submit", "parameters": {
                    "type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"],
                }}}],
            )

        status, result = tool_case("length-once", "required")
        self.assertEqual((status, result["choices"][0]["finish_reason"]), (200, "tool_calls"))
        self.assertEqual(Fixture.starts.count("length-once"), 2)
        status, result = tool_case("length-always", {"type": "function", "function": {"name": "submit"}})
        self.assertEqual(status, 422, result)
        self.assertEqual(Fixture.starts.count("length-always"), 2)
        for tag, (status, result) in (("length-text", call("length-text")), ("length-auto", tool_case("length-auto", "auto"))):
            self.assertEqual((status, result["choices"][0]["finish_reason"]), (200, "length"))
            self.assertEqual(Fixture.starts.count(tag), 1)
        self.assertFalse((state / "qwen-inflight").exists())
        print("Required tool truncation retried once; exhaustion returned 422; text and auto preserved length")
        status, result = tool_case("bad-args-once", "required")
        self.assertEqual(status, 200, result)
        self.assertEqual(json.loads(result["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]), {"ok": True})
        self.assertEqual(tool_case("bad-args-always", "required")[0], 422)
        self.assertEqual(Fixture.starts.count("bad-args-always"), 2)
        self.assertFalse((state / "qwen-inflight").exists())
        print("Invalid arguments alone enabled strict decoding on readmission; persistent invalidity returned 422")
        for condition, reason in (
            ("queue", "Qwen scheduler queue reports pressure"),
            ("kv", "Qwen KV cache reports pressure"),
            ("stale", "Qwen telemetry unavailable or stale"),
            ("missing", "Qwen telemetry unavailable or stale"),
        ):
            Fixture.telemetry = condition
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                try:
                    with urlopen(endpoint + "/health/readiness", timeout=1):
                        pass
                except HTTPError as failure:
                    with failure as response:
                        self.assertEqual(response.status, 503)
                        self.assertEqual(json.load(response)["error"]["message"], reason)
                    break
                time.sleep(0.1)
            else:
                self.fail(f"Gateway did not recognize {condition} telemetry")
            with concurrent.futures.ThreadPoolExecutor(1) as executor:
                pending = executor.submit(call, condition, "discovery")
                try:
                    with self.assertRaises(TimeoutError):
                        pending.result(timeout=0.4)
                    self.assertNotIn(condition, Fixture.starts)
                finally:
                    Fixture.telemetry = "healthy"
                self.assertEqual(pending.result(timeout=5)[0], 200)
            print(f"{condition} telemetry paused admissions; healthy telemetry resumed queued work")
        with concurrent.futures.ThreadPoolExecutor(5) as executor:
            first = [executor.submit(call, f"long-{index}") for index in range(2)]
            with Fixture.gate:
                self.assertTrue(Fixture.gate.wait_for(lambda: Fixture.active == 2, timeout=5))
            abandoned = socket.create_connection(("127.0.0.1", 4000))
            body = json.dumps({
                "model": MODEL, "messages": [{"role": "user", "content": "abandoned"}],
                "max_completion_tokens": 32,
            }).encode()
            abandoned.sendall((
                f"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {key}\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
            ).encode() + body)
            abandoned.close()
            backlog = [executor.submit(call, f"backlog-{index}") for index in range(2)]
            time.sleep(0.2)
            late = executor.submit(call, "late-discovery", "discovery")
            time.sleep(0.2)
            self.assertFalse(late.done())
            self.assertTrue(all(not future.done() for future in backlog))
            self.assertEqual(Fixture.active, 2)
            luna = Request(endpoint + "/v1/responses", data=json.dumps({
                "model": "gpt-6-luna", "input": "Synthetic probe", "stream": False,
            }).encode(), headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
            with urlopen(luna, timeout=5) as response:
                self.assertEqual(json.load(response)["output"][0]["content"][0]["text"], "synthetic Luna")
            luna_status, luna_result = call("luna-chat", "labeling", model="gpt-6-luna")
            self.assertEqual(luna_status, 200, luna_result)
            self.assertEqual(luna_result["choices"][0]["message"]["content"], "synthetic Luna")
            Fixture.release_first.set()
            with Fixture.gate:
                self.assertTrue(Fixture.gate.wait_for(lambda: "late-discovery" in Fixture.starts, timeout=5))
            Fixture.release.set()
            for future in [*first, late, *backlog]:
                status, result = future.result()
                self.assertEqual(status, 200, result)
        self.assertEqual(Fixture.peak, 2)
        self.assertNotIn("abandoned", Fixture.starts)
        self.assertLess(Fixture.starts.index("late-discovery"), Fixture.starts.index("backlog-0"))
        print(f"synthetic upstream peak={Fixture.peak}; queued requests=3; completion order={Fixture.starts}")
        self.assertFalse((state / "qwen-inflight").exists())
        with concurrent.futures.ThreadPoolExecutor(2) as executor:
            Fixture.release_first.clear()
            running = executor.submit(call, "long-0")
            with Fixture.gate:
                self.assertTrue(Fixture.gate.wait_for(lambda: Fixture.active == 1, timeout=5))
            retrying = executor.submit(call, "fail-once")
            try:
                with Fixture.gate:
                    self.assertTrue(Fixture.gate.wait_for(lambda: "fail-once" in Fixture.starts, timeout=5))
                self.assertTrue((state / "qwen-inflight").exists())
                with self.assertRaises(TimeoutError):
                    retrying.result(timeout=0.5)
                self.assertEqual(Fixture.starts.count("fail-once"), 1)
            finally:
                Fixture.release_first.set()
            self.assertEqual(running.result(timeout=5)[0], 200)
            self.assertEqual(retrying.result(timeout=10)[0], 200)
        self.assertEqual(Fixture.starts.count("fail-once"), 2)
        self.assertFalse((state / "qwen-inflight").exists())
        print("A transient upstream 502 retried once after Qwen drained, without restarting the proxy")

        self.assertEqual(self.fail_always(key, timeout=55), 502)
        starts = Fixture.repeated_failures
        self.assertEqual(len(starts), 4)
        delays = [round(after - before, 2) for before, after in zip(starts, starts[1:])]
        for delay, expected in zip(delays, (5, 10, 20), strict=True):
            self.assertGreaterEqual(delay, expected - 0.1)
        print(f"Three retries exhausted: observed delay between attempts={delays}s; client received 502")
        self.assertTrue((state / "qwen-inflight").exists())

    def fail_always(self, key: str, *, timeout: float) -> int:
        body = json.dumps({
            "model": MODEL, "max_completion_tokens": 32,
            "messages": [{"role": "user", "content": "fail-always"}],
        }).encode()
        with self.assertRaises(HTTPError) as failure:
            urlopen(Request(
                "http://127.0.0.1:4000/v1/chat/completions", data=body,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
            ), timeout=timeout)
        with failure.exception:
            return failure.exception.code


if __name__ == "__main__":
    unittest.main()
