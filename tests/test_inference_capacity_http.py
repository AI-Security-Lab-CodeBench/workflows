from __future__ import annotations

import os
import subprocess
import sys
import unittest
from collections import Counter
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Empty, Queue
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread

from test_inference_capacity import CONTEXT, MODEL, WEIGHTS, _Backend, _Clock, _json, _object, _Observation

_WORKER = """
import sys
from pathlib import Path
from codebench_pipeline.inference_capacity import CapacityConfig, guarded_complete

base, root, key, body, context, model_path = sys.argv[1:]
path = Path(root)
config = CapacityConfig(
    state_directory=str(path / "state"), expected_model_path=model_path,
    context_length=int(context), poll_seconds=0.02, maximum_wait_seconds=8,
)
guarded_complete(base, body.encode(), key, 10, config, path / key)
"""


@dataclass(frozen=True, slots=True)
class _HeldRequest:
    key: str
    rid: str


class _Server(ThreadingHTTPServer):
    def __init__(self, observation: _Observation) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        backend = _Backend(_Clock())
        self.info = _json(backend.info)
        self.observation = observation
        self.metrics = observation.metrics()
        self.generations: Queue[_HeldRequest] = Queue()
        self.polled = Event()
        self.polls: Counter[str] = Counter()
        self.release = {key: Event() for key in ("worker-first", "worker-second", "worker-waiter")}
        self.record_lock = Lock()


class _Handler(BaseHTTPRequestHandler):
    @property
    def fixture(self) -> _Server:
        if not isinstance(self.server, _Server):
            raise TypeError("Unexpected synthetic server")
        return self.server

    def log_message(self, format: str, *args: str) -> None:
        return

    def reply(self, body: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        match self.path:
            case "/get_server_info":
                self.reply(self.fixture.info)
            case "/v1/loads?include=core":
                key = self.headers["Authorization"]
                with self.fixture.record_lock:
                    self.fixture.polls[key] += 1
                    if key == "Bearer worker-waiter" and self.fixture.polls[key] == 3:
                        self.fixture.polled.set()
                observation = replace(self.fixture.observation, server_time=datetime.now(UTC).timestamp())
                self.reply(_json(observation.loads()))
            case "/metrics":
                self.reply(self.fixture.metrics)
            case _:
                self.send_error(404)

    def do_POST(self) -> None:
        if self.path == "/v1/tokenize":
            self.rfile.read(int(self.headers["Content-Length"]))
            self.reply(_json({"count": 24, "max_model_len": CONTEXT, "tokens": list(range(24))}))
            return
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        body = _object(self.rfile.read(int(self.headers["Content-Length"])))
        rid = body["rid"]
        key = self.headers["Authorization"].removeprefix("Bearer ")
        if not isinstance(rid, str) or body["max_completion_tokens"] != 126:
            self.send_error(400)
            return
        self.fixture.generations.put(_HeldRequest(key, rid))
        if not self.fixture.release[key].wait(10):
            self.send_error(503)
            return
        self.reply(
            _json(
                {
                    "id": rid,
                    "model": MODEL,
                    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant"}}],
                }
            )
        )


@contextmanager
def _serve(observation: _Observation) -> Generator[_Server]:
    with _Server(observation) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            yield server
        finally:
            for event in server.release.values():
                event.set()
            server.shutdown()
            thread.join()


def _launch(server: _Server, root: Path, key: str) -> subprocess.Popen[str]:
    body = _json(
        {"model": MODEL, "messages": [{"role": "user", "content": "synthetic"}], "max_completion_tokens": 126}
    )
    return subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-c",
            _WORKER,
            f"http://127.0.0.1:{server.server_port}/v1",
            str(root),
            key,
            body.decode(),
            str(CONTEXT),
            WEIGHTS,
        ],
        env={**os.environ, "no_proxy": "127.0.0.1"},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )


class ConcurrentGuardHTTPTests(unittest.TestCase):
    def test_shared_reservations_bound_lagging_metrics_and_release_only_the_owner(self) -> None:
        for limit, observation in (
            ("tokens", _Observation(used=100, running=0, capacity=800)),
            ("slots", _Observation(used=0, running=1, slots=6)),
            (
                "swa",
                _Observation(
                    used=0, running=0, extra=(("swa_token_usage", 0.125), ("max_total_num_tokens_swa", 800.0))
                ),
            ),
            ("mamba", _Observation(used=0, running=0, slots=8, extra=(("mamba_usage", 0.25),))),
        ):
            with self.subTest(limit=limit), TemporaryDirectory() as temporary, _serve(observation) as server:
                root = Path(temporary)
                children = [_launch(server, root, key) for key in ("worker-first", "worker-second")]
                try:
                    first, second = (server.generations.get(timeout=5) for _ in range(2))
                    self.assertNotEqual(first.rid, second.rid)
                    ledger_path = next((root / "state").glob("*.json"))
                    outstanding = _object(ledger_path.read_bytes())["outstanding"]
                    assert isinstance(outstanding, list)
                    self.assertCountEqual(
                        outstanding,
                        [
                            {"rid": request.rid, "reservation": 150, "state": "submitted"}
                            for request in (first, second)
                        ],
                    )
                    children.append(_launch(server, root, "worker-waiter"))
                    self.assertTrue(server.polled.wait(5), "Waiter never repolled after reaching the cap")
                    with self.assertRaises(Empty):
                        server.generations.get_nowait()
                    waits = [
                        _object(path.read_bytes()) for path in (root / "worker-waiter").glob("*/*-wait.json")
                    ]
                    self.assertIn("reserved_pressure", [wait["reason"] for wait in waits])
                    server.release[first.key].set()
                    waiter = server.generations.get(timeout=5)
                    self.assertEqual(waiter.key, "worker-waiter")
                    outstanding = _object(ledger_path.read_bytes())["outstanding"]
                    assert isinstance(outstanding, list)
                    self.assertCountEqual(
                        outstanding,
                        [
                            {"rid": request.rid, "reservation": 150, "state": "submitted"}
                            for request in (second, waiter)
                        ],
                    )
                    server.release[second.key].set()
                    server.release[waiter.key].set()
                    for child in children:
                        _, stderr = child.communicate(timeout=5)
                        self.assertEqual(child.returncode, 0, stderr)
                    self.assertEqual(_object(ledger_path.read_bytes())["outstanding"], [])
                finally:
                    for event in server.release.values():
                        event.set()
                    for child in children:
                        if child.poll() is None:
                            child.kill()
                        child.communicate(timeout=5)
