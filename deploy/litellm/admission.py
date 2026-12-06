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

from bounded_output import bounded_output
from gateway_auth import LUNA_MODEL, QWEN_MODEL, ROUTES, available_models, bounded_qwen, inference_model
from litellm import ModelResponse
from qwen_guard import QwenGuard
from qwen_telemetry import QwenTelemetry
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from tool_output import TOOL_ERROR_HEADER, required_tool, strict_retry_body, tool_error

_REQUEST_LIMIT = 2 * 1024 * 1024
_TOOL_HEADER = TOOL_ERROR_HEADER.encode()
_PRIVATE_HEADERS = {b"x-litellm-model-api-base", _TOOL_HEADER}
_GROUPS = ("labeling", "discovery", "rules", "synthetic", "evaluation", "benchmark", "other")


def with_content_length(scope: Scope, body: bytearray) -> tuple[Scope, bytearray]:
    updated = dict(scope)
    updated["headers"] = [(k, v) for k, v in scope["headers"] if k.lower() != b"content-length"]
    updated["headers"].append((b"content-length", str(len(body)).encode()))
    return updated, body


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
        list_models = scope["method"] == "GET" and scope["path"] == "/v1/models"
        if not list_models and (scope["method"] != "POST" or scope["path"] not in ROUTES):
            await error(403, "Only inference and model discovery routes are available")(scope, receive, public_send)
            return
        request = Request(scope, receive)
        if not hmac.compare_digest(request.headers.get("authorization", "").encode(), self.worker_auth):
            await error(401, "Invalid inference credential")(scope, receive, public_send)
            return
        if list_models:
            response = JSONResponse({
                "object": "list",
                "data": [
                    {"id": model, "object": "model", "created": 0, "owned_by": "codebench"}
                    for model in available_models()
                ],
            })
            await response(scope, receive, public_send)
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
        bounded = "thinking_token_budget" in fields
        prompt_tokens = None
        if bounded:
            budget = bounded_qwen(fields)
            # The deployed Qwen4 renderer has no native medium setting. The two
            # application profiles differ by their enforced reasoning cap.
            template = {"reasoning_effort": "high", "preserve_thinking": False}
            total = cast(int, fields["max_completion_tokens"])
            try:
                forwarded, structured = bounded_output(fields)
                forwarded = {k: v for k, v in forwarded.items() if k not in {"reasoning_effort", "thinking_token_budget"}}
                forwarded["chat_template_kwargs"] = template
                prompt_tokens = await self.telemetry.check_context(forwarded, total)
            except TimeoutError:
                await error(504, "Qwen tokenization deadline exceeded")(scope, receive, public_send)
                return
            except ValueError:
                await error(400, "Bounded Qwen request failed context admission")(scope, receive, public_send)
                return
            except OSError:
                await error(502, "Qwen tokenization is unavailable")(scope, receive, public_send)
                return
            forwarded["extra_body"] = {"thinking_token_budget": budget, **structured}
            scope, body = with_content_length(scope, bytearray(json.dumps(forwarded).encode()))
            # A schema or length failure is a defect on the first attempt.
            # No hidden generation retry can turn it into a passing sample.
            retries = 0
        forced_tool = guard is not None and required_tool(fields)
        tool_retried = False
        for attempt in range(retries + 1):
            reason = await self.dispatch(
                scope, request, body, pool, guard, public_send, attempt < retries, forced_tool,
                (fields, prompt_tokens) if prompt_tokens is not None else None,
            )
            if reason is None:
                return
            if reason != "upstream":
                if tool_retried or attempt == retries:
                    detail = ("Required tool call exceeded its output token budget" if reason == "length"
                              else "Required tool call did not match the offered function schema")
                    await error(422, detail)(scope, receive, public_send)
                    return
                tool_retried = True
                if reason == "arguments":
                    scope, body = with_content_length(scope, strict_retry_body(fields))
                logging.getLogger("uvicorn.error").warning("Readmitting required Qwen tool call once: %s", reason)
                continue
            # The failed attempt has released its slot. Readmission requires
            # both the backoff and the shared scheduler drain to have elapsed.
            await asyncio.sleep(self.qwen_retry_base_seconds * 2**attempt)

    async def dispatch(
        self, scope: Scope, request: Request, body: bytearray, pool: Pool,
        guard: QwenGuard | None, send: Send, retry: bool, forced_tool: bool,
        bounded: tuple[dict[str, object], int] | None = None,
    ) -> Literal["upstream", "length", "arguments"] | None:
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
            retrying: Literal["upstream", "length", "arguments"] | None = None
            response_head: Message | None = None
            response_body = bytearray()

            async def track(message: Message) -> None:
                nonlocal status, terminal, retrying, response_head
                if message["type"] == "http.response.start":
                    status = message["status"]
                    if retry and status == 502:
                        retrying = "upstream"
                    elif forced_tool and status == 200:
                        reason = dict(message["headers"]).get(_TOOL_HEADER)
                        if reason == b"length":
                            retrying = "length"
                        elif reason == b"arguments":
                            retrying = "arguments"
                if message["type"] == "http.response.body" and not message.get("more_body", False):
                    terminal = 200 <= status < 500 and status != 408
                if bounded is not None and status == 200:
                    if message["type"] == "http.response.start":
                        response_head = message
                    elif message["type"] == "http.response.body":
                        response_body.extend(message.get("body", b""))
                    return
                if not retrying:
                    await send(message)

            try:
                # LiteLLM caches the parsed request in the ASGI scope. Give
                # each attempt its own scope so a strict retry reads its body.
                await self.app({**scope, "state": dict(scope.get("state", {}))}, replay, track)
                if bounded is not None and response_head is not None:
                    fields, prompt_tokens = bounded
                    try:
                        result = json.loads(response_body)
                        usage = result["usage"]
                        if usage["prompt_tokens"] != prompt_tokens:
                            raise ValueError("Unexpected prompt token count")
                        reason = tool_error(fields, ModelResponse(**result)) if forced_tool else None
                    except (ValueError, KeyError, TypeError):
                        await error(422, "Qwen inference did not match the preflight rendering")(scope, request.receive, send)
                        return None
                    if reason in ("length", "arguments"):
                        return cast(Literal["length", "arguments"], reason)
                    details = usage.get("completion_tokens_details")
                    thinking = details.get("reasoning_tokens") if isinstance(details, dict) else None
                    generated = usage.get("completion_tokens")
                    cap = cast(int, fields["thinking_token_budget"])
                    total = cast(int, fields["max_completion_tokens"])
                    if (
                        type(thinking) is not int or type(generated) is not int
                        or not 0 <= thinking <= min(generated, cap)
                        or not 0 <= generated - thinking <= total - cap
                    ):
                        await error(422, "Qwen inference exceeded or did not report separate token limits")(
                            scope, request.receive, send,
                        )
                        return None
                    await send(response_head)
                    await send({"type": "http.response.body", "body": bytes(response_body)})
            finally:
                if guard is not None:
                    guard.finish(terminal)
            return retrying
        finally:
            pool.release()


def error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": str(status), "message": message}}, status)
