"""Bounded async admission middleware for the single LiteLLM process."""

import asyncio
import hmac
import json
import logging
import os
import time
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Literal, cast

from gateway_auth import LUNA_MODEL, QWEN_MODEL, ROUTES, TOOL_LENGTH_HEADER, inference_model
from qwen_guard import QwenGuard
from qwen_telemetry import QwenTelemetry
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

_REQUEST_LIMIT = 2 * 1024 * 1024
_LENGTH_HEADER = TOOL_LENGTH_HEADER.encode()
_PRIVATE_HEADERS = {b"x-litellm-model-api-base", _LENGTH_HEADER}
_GROUPS = ("labeling", "discovery", "rules", "synthetic", "evaluation", "benchmark", "other")


class Pool:
    def __init__(self, limit: int, maximum_waiting: int, gate: Callable[[], bool] | None = None) -> None:
        self.free = limit
        self.maximum_waiting = maximum_waiting
        self.gate = gate
        self.rotation = deque(_GROUPS)
        self.pending = {group: deque[asyncio.Future[None]]() for group in _GROUPS}

    async def acquire(self, group: str, timeout: float) -> None:
        queue = self.pending.get(group, self.pending["other"])
        if len(queue) >= self.maximum_waiting:
            raise OverflowError
        ticket = asyncio.get_running_loop().create_future()
        queue.append(ticket)
        self.dispatch()
        try:
            async with asyncio.timeout(timeout):
                await ticket
        except (TimeoutError, asyncio.CancelledError):
            if ticket in queue:
                queue.remove(ticket)
            elif not ticket.cancelled():
                self.release()
            raise

    def release(self) -> None:
        self.free += 1
        self.dispatch()

    def permits(self) -> bool:
        return self.gate is None or self.gate()

    def dispatch(self) -> None:
        if not self.permits():
            return
        empty = 0
        while self.free and empty < len(self.rotation):
            group = self.rotation[0]
            self.rotation.rotate(-1)
            queue = self.pending[group]
            if not queue:
                empty += 1
                continue
            ticket = queue.popleft()
            if not ticket.done():
                self.free -= 1
                empty = 0
                ticket.set_result(None)


class Admission:
    def __init__(
        self, app: ASGIApp, qwen_limit: int, maximum_waiting: int, queue_timeout: int, state_dir: Path,
        telemetry: QwenTelemetry, qwen_max_retries: int, qwen_retry_base_seconds: int,
    ) -> None:
        self.app = app
        self.telemetry = telemetry
        self.qwen = QwenGuard(state_dir / "qwen-inflight")
        self.pools = {
            QWEN_MODEL: Pool(qwen_limit, maximum_waiting, self.qwen_available),
            LUNA_MODEL: Pool(2, maximum_waiting),
        }
        self.queue_timeout = queue_timeout
        self.qwen_max_retries = qwen_max_retries
        self.qwen_retry_base_seconds = qwen_retry_base_seconds
        self.worker_auth = f'Bearer {os.environ["CODEBENCH_LITELLM_API_KEY"]}'.encode()

    def qwen_available(self) -> bool:
        return not self.qwen.fenced and self.telemetry.allows_admission()

    def on_telemetry(self) -> None:
        load = self.telemetry.load
        self.qwen.observe(
            load is not None and not load.running and self.telemetry.allows_admission()
            and time.monotonic() - load.observed_at < 1.0,
        )
        self.pools[QWEN_MODEL].dispatch()

    async def wait_for_slot(self, pool: Pool, request: Request) -> bool:
        deadline = time.monotonic() + self.queue_timeout
        group = request.headers.get("x-codebench-inference-agent", "other")
        while (remaining := deadline - time.monotonic()) > 0:
            await pool.acquire(group, remaining)
            keep = False
            try:
                if await request.is_disconnected():
                    return False
                # The last sample may have expired or changed since dispatch.
                keep = pool.permits()
                if keep:
                    return True
            finally:
                if not keep:
                    pool.release()
        raise TimeoutError

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            monitor = asyncio.create_task(self.telemetry.monitor(self.on_telemetry))
            try:
                await self.app(scope, receive, send)
            finally:
                monitor.cancel()
                with suppress(asyncio.CancelledError):
                    await monitor
            return
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def public_send(message: Message) -> None:
            if message["type"] == "http.response.start":
                message["headers"] = [(k, v) for k, v in message["headers"] if k.lower() not in _PRIVATE_HEADERS]
            await send(message)

        if scope["method"] == "GET" and scope["path"] == "/health/readiness":
            problem = "Qwen capacity needs reconciliation" if self.qwen.fenced else self.telemetry.unavailable()
            if problem is not None:
                await error(503, problem)(scope, receive, public_send)
                return
        if scope["method"] == "GET" and scope["path"] in {"/health/liveliness", "/health/readiness"}:
            await self.app(scope, receive, public_send)
            return
        if scope["method"] != "POST" or scope["path"] not in ROUTES:
            await error(403, "Only inference routes are available")(scope, receive, public_send)
            return
        request = Request(scope, receive)
        if not hmac.compare_digest(request.headers.get("authorization", "").encode(), self.worker_auth):
            await error(401, "Invalid inference credential")(scope, receive, public_send)
            return
        body = bytearray()
        try:
            async for chunk in request.stream():
                if len(body) + len(chunk) > _REQUEST_LIMIT:
                    await error(413, "Inference request is too large")(scope, receive, public_send)
                    return
                body.extend(chunk)
        except ClientDisconnect:
            return
        try:
            payload = json.loads(body)
        except (ValueError, RecursionError):
            await error(400, "Invalid inference request")(scope, receive, public_send)
            return
        try:
            model = inference_model(payload, scope["path"])
        except ValueError as rejected:
            await error(400, str(rejected))(scope, receive, public_send)
            return
        pool = self.pools[model]
        guard = self.qwen if model == QWEN_MODEL else None
        if guard is not None and guard.fenced and not guard.draining:
            await error(503, "Qwen capacity needs reconciliation")(scope, receive, public_send)
            return
        retries = self.qwen_max_retries if guard is not None else 0
        fields = cast(dict[str, object], payload)
        choice = fields.get("tool_choice")
        forced_tool = guard is not None and bool(fields.get("tools")) and (
            choice == "required" or isinstance(choice, dict) and cast(dict[str, object], choice).get("type") == "function"
        )
        tool_retried = False
        for attempt in range(retries + 1):
            reason = await self.dispatch(scope, request, body, pool, guard, public_send, attempt < retries, forced_tool)
            if reason is None:
                return
            if reason == "tool_length":
                if tool_retried or attempt == retries:
                    await error(422, "Required tool call exceeded its output token budget")(scope, receive, public_send)
                    return
                tool_retried = True
                logging.getLogger("uvicorn.error").warning("Readmitting truncated required Qwen tool call once")
                continue
            # The failed attempt has released its slot. Readmission requires
            # both the backoff and the shared scheduler drain to have elapsed.
            await asyncio.sleep(self.qwen_retry_base_seconds * 2**attempt)

    async def dispatch(
        self, scope: Scope, request: Request, body: bytearray, pool: Pool,
        guard: QwenGuard | None, send: Send, retry: bool, forced_tool: bool,
    ) -> Literal["upstream", "tool_length"] | None:
        try:
            if not await self.wait_for_slot(pool, request):
                return None
        except OverflowError:
            await error(503, "Inference wait queue is full")(scope, request.receive, send)
            return None
        except TimeoutError:
            await error(504, "Inference wait deadline exceeded")(scope, request.receive, send)
            return None

        try:
            if guard is not None and not guard.begin():
                await error(503, "Qwen capacity needs reconciliation")(scope, request.receive, send)
                return None
            # Keep LiteLLM independent of the client's socket once admitted.
            # A disconnected client must not cancel an in-flight generation.
            incoming = iter(({"type": "http.request", "body": bytes(body), "more_body": False},))
            disconnected = asyncio.Event()

            async def replay() -> Message:
                message = next(incoming, None)
                if message is not None:
                    return message
                await disconnected.wait()
                return {"type": "http.disconnect"}

            status = 0
            terminal = False
            retrying: Literal["upstream", "tool_length"] | None = None

            async def track(message: Message) -> None:
                nonlocal status, terminal, retrying
                if message["type"] == "http.response.start":
                    status = message["status"]
                    if retry and status == 502:
                        retrying = "upstream"
                    elif forced_tool and status == 200 and (_LENGTH_HEADER, b"1") in message["headers"]:
                        retrying = "tool_length"
                if message["type"] == "http.response.body" and not message.get("more_body", False):
                    terminal = 200 <= status < 500 and status != 408
                if not retrying:
                    await send(message)

            try:
                await self.app(scope, replay, track)
            finally:
                if guard is not None:
                    guard.finish(terminal)
            return retrying
        finally:
            pool.release()


def error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": str(status), "message": message}}, status)
