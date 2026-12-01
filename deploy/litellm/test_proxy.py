"""Synthetic acceptance test; run inside the pinned LiteLLM image."""

import concurrent.futures
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

MODEL = "qwen38-27b-fp8"


class Fixture(BaseHTTPRequestHandler):
    gate = threading.Condition()
    starts = []
    active = 0
    peak = 0
    release = threading.Event()

    def log_message(self, *_):
        pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        tag = payload["messages"][-1]["content"]
        with self.gate:
            self.starts.append(tag)
            Fixture.active += 1
            Fixture.peak = max(Fixture.peak, Fixture.active)
            self.gate.notify_all()
        try:
            if tag.startswith("long-"):
                self.release.wait(10)
            if tag == "fail":
                status = 500
                result = {"error": {"message": f"private upstream {self.server.server_address}"}}
            else:
                status = 200
                result = {
                    "id": f"cmpl-{tag}", "object": "chat.completion", "created": 1, "model": MODEL,
                    "choices": [{
                        "index": 0, "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "synthetic"},
                    }],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
                if payload.get("tools"):
                    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
                    result["choices"][0]["finish_reason"] = "tool_calls"
                    result["choices"][0]["message"] = {
                        "role": "assistant", "content": None,
                        "tool_calls": [{
                            "id": "call_1", "type": "function",
                            "function": {"name": "submit", "arguments": '{"ok":true}'},
                        }],
                    }
            encoded = json.dumps(result).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
        finally:
            with self.gate:
                Fixture.active -= 1


class ProxyTest(unittest.TestCase):
    def test_scoped_route_and_shared_fair_limit(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), Fixture) as upstream:
            thread = threading.Thread(target=upstream.serve_forever, daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{upstream.server_port}"
            key = "sk-" + secrets.token_hex(32)
            proxy_env = {
                **os.environ,
                "CODEBENCH_QWEN_BACKEND_URL": url + "/v1",
                "CODEBENCH_QWEN_CONCURRENCY": "2",
                "CODEBENCH_INFERENCE_MAX_WAITING_PER_ROLE": "2",
                "CODEBENCH_LITELLM_API_KEY": key,
                "LITELLM_MASTER_KEY": "sk-" + secrets.token_hex(32),
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                "LITELLM_TELEMETRY": "False",
            }
            proxy = subprocess.Popen([sys.executable, str(Path(__file__).with_name("serve.py"))], env=proxy_env)
            try:
                self.wait_ready(proxy)
                self.exercise(key, url)
            finally:
                Fixture.release.set()
                proxy.terminate()
                proxy.wait(timeout=20)
                upstream.shutdown()

    def wait_ready(self, proxy):
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline and proxy.poll() is None:
            try:
                with urlopen("http://127.0.0.1:4000/health/liveliness", timeout=1) as response:
                    self.assertEqual(response.status, 200)
                    return
            except URLError:
                time.sleep(0.1)
        self.fail(f"LiteLLM not ready: {proxy.poll()}")

    def exercise(self, key, backend_url):
        endpoint = "http://127.0.0.1:4000"

        def call(tag, group="labeling", *, bearer=key, path="/v1/chat/completions", **fields):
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
                return response.status, json.loads(result)

        self.assertEqual(call("blocked", bearer="wrong")[0], 401)
        self.assertEqual(call("blocked", api_base="http://example.invalid")[0], 400)
        self.assertEqual(call("blocked", path="/key/generate")[0], 403)
        self.assertEqual(call("blocked", stream=True)[0], 400)
        self.assertEqual(Fixture.starts, [])
        status, result = call(
            "tool", tools=[{"type": "function", "function": {
                "name": "submit", "parameters": {"type": "object"},
            }}], tool_choice="required", chat_template_kwargs={"enable_thinking": False},
        )
        self.assertEqual(status, 200, result)
        self.assertEqual(result["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(result["model"], MODEL)
        self.assertEqual(call("fail")[0], 502)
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
            Fixture.release.set()
            for future in [*first, late, *backlog]:
                status, result = future.result()
                self.assertEqual(status, 200, result)
        self.assertEqual(Fixture.peak, 2)
        self.assertNotIn("abandoned", Fixture.starts)
        self.assertLess(Fixture.starts.index("late-discovery"), Fixture.starts.index("backlog-0"))
        print(f"synthetic upstream peak={Fixture.peak}; queued requests=3; completion order={Fixture.starts}")


if __name__ == "__main__":
    unittest.main()
