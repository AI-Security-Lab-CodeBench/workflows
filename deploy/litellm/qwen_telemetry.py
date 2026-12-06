"""Fail-closed admission using recent vLLM scheduler gauges."""

import asyncio
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import httpx
from prometheus_client.parser import text_string_to_metric_families

_RUNNING: Final = "vllm:num_requests_running"
_WAITING: Final = "vllm:num_requests_waiting"
_KV: Final = "vllm:kv_cache_usage_perc"
_GAUGES: Final = {_RUNNING, _WAITING, _KV}
_SCRAPE_INTERVAL: Final = 0.25
_SCRAPE_TIMEOUT: Final = 1.0
_MAX_AGE: Final = 2.0
_MAX_BYTES: Final = 1024 * 1024


@dataclass(frozen=True)
class Load:
    running: int
    waiting: int
    kv: float
    expires: float
    observed_at: float


def parse_load(text: str, started: float, cache_age: int, model_name: str) -> Load:
    values: dict[str, dict[str, float]] = {}
    oldest_age = float(cache_age)
    now = time.time()
    for metric in text_string_to_metric_families(text):
        if metric.name not in _GAUGES:
            continue
        if metric.type != "gauge":
            raise ValueError("Invalid scheduler gauge type")
        for sample in metric.samples:
            if sample.labels.get("model_name") != model_name:
                continue
            engine = sample.labels.get("engine")
            value = sample.value
            if (
                not engine or sample.name != metric.name or not math.isfinite(value) or value < 0
                or (sample.name == _KV and value > 1)
                or (sample.name != _KV and not float(value).is_integer())
            ):
                raise ValueError("Invalid scheduler gauge")
            gauges = values.setdefault(engine, {})
            if sample.name in gauges:
                raise ValueError("Duplicate scheduler gauge")
            gauges[sample.name] = value
            if sample.timestamp is not None:
                age = now - float(sample.timestamp)
                if not math.isfinite(age) or age < -_MAX_AGE:
                    raise ValueError("Invalid scheduler gauge time")
                oldest_age = max(oldest_age, age)
    if not values or any(gauges.keys() != _GAUGES for gauges in values.values()):
        raise ValueError("Incomplete scheduler gauges")
    return Load(
        running=sum(int(g[_RUNNING]) for g in values.values()),
        waiting=sum(int(g[_WAITING]) for g in values.values()),
        kv=max(g[_KV] for g in values.values()),
        expires=started + _MAX_AGE - oldest_age,
        observed_at=started - oldest_age,
    )


class QwenTelemetry:
    def __init__(self, base: str, key: str | None, max_kv_percent: int, model_name: str) -> None:
        self.url = base.removesuffix("/v1") + "/metrics"
        self.tokenize_url = base.removesuffix("/v1") + "/tokenize"
        self.headers = {"Accept": "text/plain", "Cache-Control": "no-cache"}
        if key:
            self.headers["Authorization"] = f"Bearer {key}"
        self.max_kv = max_kv_percent / 100
        self.model_name = model_name
        self.load: Load | None = None

    async def check_context(self, fields: dict[str, object], total: int) -> int:
        body = {
            key: fields[key] for key in ("model", "messages", "tools", "response_format", "chat_template_kwargs")
            if key in fields
        }
        try:
            async with httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=15) as client:
                response = await client.post(
                    self.tokenize_url, json=body, headers={**self.headers, "Accept": "application/json"},
                )
                response.raise_for_status()
            tokens: object = response.json()
        except httpx.TimeoutException as error:
            raise TimeoutError("Tokenization timed out") from error
        except httpx.RequestError as error:
            raise OSError("Tokenization transport failed") from error
        except httpx.HTTPStatusError as error:
            raise ValueError("The tokenization endpoint rejected the request") from error
        if not isinstance(tokens, dict):
            raise ValueError("Invalid tokenizer response")
        count, limit = tokens.get("count"), tokens.get("max_model_len")
        if type(count) is not int or type(limit) is not int or count < 0 or count + total > limit:
            raise ValueError("Rendered request plus completion reservation exceeds context")
        return count

    def unavailable(self) -> str | None:
        load = self.load
        if load is None or time.monotonic() >= load.expires:
            return "Qwen telemetry unavailable or stale"
        if load.waiting:
            return "Qwen scheduler queue reports pressure"
        if load.kv >= self.max_kv:
            return "Qwen KV cache reports pressure"
        return None

    def allows_admission(self) -> bool:
        # The local pool owns the slots. Counting sampled running requests
        # again would delay refills after already-confirmed completions.
        return self.unavailable() is None

    async def scrape(self, client: httpx.AsyncClient) -> Load:
        started = time.monotonic()
        async with asyncio.timeout(_SCRAPE_TIMEOUT):
            async with client.stream("GET", self.url, headers=self.headers) as response:
                response.raise_for_status()
                age = response.headers.get("Age", "0")
                if not age.isascii() or not age.isdecimal() or len(age) > 10:
                    raise ValueError("Invalid scheduler response age")
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(body) + len(chunk) > _MAX_BYTES:
                        raise ValueError("Scheduler metrics are too large")
                    body.extend(chunk)
        return parse_load(body.decode(), started, int(age), self.model_name)

    async def monitor(self, wake: Callable[[], None]) -> None:
        async with httpx.AsyncClient(trust_env=False, follow_redirects=False) as client:
            while True:
                try:
                    self.load = await self.scrape(client)
                except (httpx.HTTPError, TimeoutError, ValueError):
                    self.load = None
                wake()
                await asyncio.sleep(_SCRAPE_INTERVAL)
