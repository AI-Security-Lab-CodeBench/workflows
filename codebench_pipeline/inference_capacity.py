from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from http.client import HTTPException
from pathlib import Path
from typing import Final, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, build_opener

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from .agent_events import InferenceError, parse_json
from .inference_capacity_state import (
    CapacityQuarantined as CapacityQuarantined,
)
from .inference_capacity_state import (
    CapacityState,
    Ledger,
    Reservation,
    ServerIdentity,
    write_durable,
)
from .inference_capacity_state import (
    CapacityUnavailable as CapacityUnavailable,
)
from .models import Digest
from .openai_transport import HTTPResponse, NoRedirect, complete, inference_gateway
from .producer_trace import capture_completion, completion_span
from .storage import IntegrityError, fingerprint
from .typed_config import TypedConfig

_LOG: Final = logging.getLogger(__name__)
_CORE: Final = frozenset(
    {
        "num_running_reqs",
        "num_queue_reqs",
        "num_used_tokens",
        "max_total_num_tokens",
        "token_usage",
    }
)
_SAMPLE: Final = re.compile(
    r"(?P<name>sglang:[a-zA-Z_][a-zA-Z_0-9]*)(?:\{(?P<labels>.*)\})?"
    r"\s+(?P<value>\S+)(?:\s+(?P<timestamp>\S+))?"
)
_LABEL: Final = re.compile(r'([a-zA-Z_][a-zA-Z_0-9]*)="((?:[^"\\]|\\["\\n])*)"(?:,|$)')


class ContextBudgetExceeded(InferenceError):
    """Exact prompt plus output tokens exceed the effective conversation limit."""


class CapacityConfig(TypedConfig):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    state_directory: str = Field(min_length=1, pattern=r"\S")
    expected_model_path: str = Field(min_length=1, pattern=r"\S")
    context_length: int = Field(default=262144, gt=0)
    max_fraction: float = Field(default=0.5, gt=0, le=0.5, allow_inf_nan=False)
    max_snapshot_age_seconds: float = Field(default=10, gt=0, allow_inf_nan=False)
    poll_seconds: float = Field(default=5, gt=0, allow_inf_nan=False)
    maximum_wait_seconds: float = Field(default=900, gt=0, allow_inf_nan=False)


class CapacityPaths(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True)

    state_directory: str = Field(min_length=1, pattern=r"\S")
    expected_model_path: str = Field(min_length=1, pattern=r"\S")


class ScopedCapacityConfig(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    expected_model_binding: Digest
    context_length: int = Field(default=262144, gt=0)
    max_fraction: float = Field(default=0.5, gt=0, le=0.5, allow_inf_nan=False)
    max_snapshot_age_seconds: float = Field(default=10, gt=0, allow_inf_nan=False)
    poll_seconds: float = Field(default=5, gt=0, allow_inf_nan=False)
    maximum_wait_seconds: float = Field(default=900, gt=0, allow_inf_nan=False)

    @classmethod
    def from_capacity(cls, capacity: CapacityConfig) -> "ScopedCapacityConfig":
        return cls(
            expected_model_binding=fingerprint(capacity.expected_model_path),
            context_length=capacity.context_length,
            max_fraction=capacity.max_fraction,
            max_snapshot_age_seconds=capacity.max_snapshot_age_seconds,
            poll_seconds=capacity.poll_seconds,
            maximum_wait_seconds=capacity.maximum_wait_seconds,
        )

    def bind(self, state_directory: str, expected_model_path: str) -> CapacityConfig:
        if not Path(state_directory).is_absolute():
            raise IntegrityError("Guarded inference requires an absolute shared capacity state directory")
        if fingerprint(expected_model_path) != self.expected_model_binding:
            raise IntegrityError("Inference resource does not match the bound model identity")
        return CapacityConfig(
            state_directory=state_directory,
            expected_model_path=expected_model_path,
            context_length=self.context_length,
            max_fraction=self.max_fraction,
            max_snapshot_age_seconds=self.max_snapshot_age_seconds,
            poll_seconds=self.poll_seconds,
            maximum_wait_seconds=self.maximum_wait_seconds,
        )


class _Load(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="allow")

    timestamp: float = Field(gt=0, allow_inf_nan=False)
    dp_rank: int = Field(ge=0)
    num_running_reqs: int = Field(ge=0)
    num_waiting_reqs: int = Field(ge=0)
    num_used_tokens: int = Field(ge=0)
    num_total_tokens: int = Field(ge=0)
    max_total_num_tokens: int = Field(gt=0)
    max_running_requests: int = Field(gt=0)
    token_usage: float = Field(ge=0, le=1, allow_inf_nan=False)


class _Loads(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True)

    timestamp: str
    version: str
    loads: list[_Load] = Field(min_length=1)


class _Chat(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="allow")

    model: str = Field(min_length=1)
    messages: list[dict[str, JsonValue]] = Field(min_length=1)
    max_completion_tokens: int = Field(gt=0)
    max_tokens: None = None
    stream: Literal[False] = False
    n: Literal[1] = 1


class _Tokenization(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True)

    count: int = Field(ge=0)
    max_model_len: int = Field(gt=0)
    tokens: list[int]


class _Choice(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True)

    index: Literal[0]
    finish_reason: Literal["stop", "length", "tool_calls", "function_call", "content_filter"]
    message: dict[str, JsonValue]


class _Terminal(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True)

    id: str = Field(min_length=1)
    model: str = Field(min_length=1)
    choices: list[_Choice] = Field(min_length=1, max_length=1)
    error: None = None
    status: Literal["completed"] | None = None
    incomplete_details: None = None


@dataclass(frozen=True, slots=True)
class _Metric:
    name: str
    rank: tuple[int, int]
    value: float
    timestamp: float | None


@dataclass(frozen=True, slots=True)
class _Snapshot:
    identity: ServerIdentity
    tokens: float
    capacity: float
    running: float
    slots: int
    queued: bool
    auxiliary_blocked: bool
    swa_tokens: float
    swa_capacity: float
    mamba_usage: float
    age: float
    started: float

    def admits(self, fraction: float, tokens: int, slots: int) -> bool:
        return (
            not self.queued
            and not self.auxiliary_blocked
            and self.tokens + tokens <= fraction * self.capacity
            and self.running + slots <= math.floor(fraction * self.slots)
            and (not self.swa_capacity or self.swa_tokens + tokens <= fraction * self.swa_capacity)
            and self.mamba_usage * self.slots + slots <= fraction * self.slots
        )


def _decode(raw: bytes) -> JsonValue:
    try:
        return parse_json(raw.decode("utf-8"))
    except (UnicodeError, ValueError, InferenceError) as error:
        raise CapacityUnavailable("invalid_json") from error


def _redact(value: JsonValue, key: str | None) -> JsonValue:
    match value:
        case str():
            return value.replace(key, "[REDACTED]") if key else value
        case list():
            return [_redact(item, key) for item in value]
        case dict():
            return {name: _redact(item, key) for name, item in value.items()}
        case _:
            return value


def _receipt(directory: Path, event: str, values: dict[str, JsonValue], key: str | None) -> None:
    write_durable(
        directory / f"{time.monotonic_ns()}-{uuid.uuid4()}-{event}.json",
        _redact({"event": event, **values}, key),
    )


def _endpoint(base_url: str) -> tuple[str, str]:
    try:
        parts = urlsplit(base_url)
        port = parts.port
    except ValueError as error:
        raise CapacityUnavailable("invalid_base_url") from error
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
        or parts.path.rstrip("/") != "/v1"
    ):
        raise CapacityUnavailable("invalid_base_url")
    host = parts.hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    root = f"{parts.scheme}://{host}:{port or (443 if parts.scheme == 'https' else 80)}"
    return root + "/v1", root


def _get(url: str, key: str | None, timeout: float) -> bytes:
    headers = {"Accept": "application/json, text/plain"}
    if key is not None:
        headers["Authorization"] = "Bearer " + key
    try:
        with build_opener(NoRedirect()).open(Request(url, headers=headers), timeout=timeout) as response:
            result: bytes = response.read()
            return result
    except HTTPError as error:
        status = error.code
        error.close()
        raise CapacityUnavailable(f"telemetry_http_{status}") from None
    except (OSError, URLError, HTTPException) as error:
        raise CapacityUnavailable("telemetry_transport_error") from error


def _number(value: JsonValue) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise CapacityUnavailable("invalid_pressure")
    return float(value)


def _metrics(raw: bytes, server: ServerIdentity) -> list[_Metric]:
    result: list[_Metric] = []
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeError as error:
        raise CapacityUnavailable("invalid_metrics") from error
    metric_types = {
        parts[2]: parts[3] for line in lines if line.startswith("# TYPE ") and len(parts := line.split()) == 4
    }
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line.startswith("sglang:"):
            continue
        sample = _SAMPLE.fullmatch(line)
        if sample is None:
            raise CapacityUnavailable("invalid_metrics")
        name = sample["name"].removeprefix("sglang:")
        family_name = re.sub(r"_(?:bucket|sum|count|created)$", "", sample["name"])
        metric_type = metric_types.get(sample["name"], metric_types.get(family_name))
        if metric_type in {"counter", "histogram", "summary"} or family_name != sample["name"]:
            if name in _CORE:
                raise CapacityUnavailable("invalid_metric_type")
            continue
        relevant = (
            name in _CORE
            or "queue" in name
            or "waiting" in name
            or "pending" in name
            or name.endswith("_usage")
            or name.startswith("max_total_num_tokens")
        )
        if not relevant:
            continue
        labels: dict[str, str] = {}
        text = sample["labels"] or ""
        position = 0
        while position < len(text):
            label = _LABEL.match(text, position)
            if label is None or label[1] in labels:
                raise CapacityUnavailable("invalid_metric_labels")
            labels[label[1]] = json.loads('"' + label[2] + '"')
            position = label.end()
        models = [labels[label] for label in ("model_name", "model") if label in labels]
        if not models or any(model not in {server.model_path, server.served_model_name} for model in models):
            raise CapacityUnavailable("metric_model_mismatch")
        try:
            tp = int(labels.get("tp_rank", "0" if server.tp_size == 1 else "-1"))
            dp = int(labels.get("dp_rank", "0" if server.dp_size == 1 else "-1"))
            value = float(sample["value"])
            stamp = float(sample["timestamp"]) / 1000 if sample["timestamp"] else None
        except ValueError as error:
            raise CapacityUnavailable("invalid_metrics") from error
        if (
            not 0 <= tp < server.tp_size
            or not 0 <= dp < server.dp_size
            or not math.isfinite(value)
            or value < 0
            or (stamp is not None and not math.isfinite(stamp))
        ):
            raise CapacityUnavailable("invalid_metrics")
        result.append(_Metric(name, (tp, dp), value, stamp))
    expected = {(tp, dp) for tp in range(server.tp_size) for dp in range(server.dp_size)}
    leaders = {(0, dp) for dp in range(server.dp_size)}
    for name in {metric.name for metric in result} | _CORE:
        family = [metric for metric in result if metric.name == name]
        reported = {metric.rank for metric in family}
        if reported != expected and (server.enable_metrics_for_all_schedulers or reported != leaders):
            raise CapacityUnavailable("missing_metric_family")
        if name in _CORE - {"num_queue_reqs"} and len(family) != len(reported):
            raise CapacityUnavailable("duplicate_metric_family")
        if name in _CORE - {"token_usage"} and any(not metric.value.is_integer() for metric in family):
            raise CapacityUnavailable("noninteger_metric")
    return result


def _pressure(values: dict[str, JsonValue]) -> tuple[bool, bool]:
    queued = False
    blocked = False
    for name, value in values.items():
        if "queue" in name or "waiting" in name or "pending" in name:
            queued |= _number(value) != 0
        elif name.endswith("_usage"):
            usage = _number(value)
            if usage > 1:
                raise CapacityUnavailable("invalid_pool_ratio")
            if name not in {
                "token_usage",
                "full_token_usage",
                "prealloc_full_token_usage",
                "swa_token_usage",
                "mamba_usage",
            }:
                blocked |= usage != 0
        elif name not in {"max_total_num_tokens", "max_total_num_tokens_swa"}:
            blocked |= _number(value) != 0
    return queued, blocked


def _snapshot(
    root: str, key: str | None, timeout: float, config: CapacityConfig, deadline: float
) -> _Snapshot:
    started = time.monotonic()

    def get(path: str) -> bytes:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise CapacityUnavailable("maximum_wait_exceeded")
        return _get(root + path, key, min(timeout, remaining))

    try:
        server = ServerIdentity.model_validate(_decode(get("/get_server_info")))
        if (
            server.model_path != config.expected_model_path
            or server.tokenizer_path != config.expected_model_path
        ):
            raise CapacityUnavailable("backend_mismatch")
        if server.context_length != config.context_length:
            raise CapacityUnavailable("context_configuration_mismatch")
        loads = _Loads.model_validate(_decode(get("/v1/loads?include=core")))
        server_time = datetime.fromisoformat(loads.timestamp)
        if server_time.tzinfo is None:
            raise CapacityUnavailable("missing_server_timezone")
        clock = server_time.timestamp()
        metrics = _metrics(get("/metrics"), server)
    except (ValidationError, ValueError, OverflowError) as error:
        raise CapacityUnavailable("invalid_snapshot") from error
    if loads.version != server.version:
        raise CapacityUnavailable("serving_version_mismatch")
    if len(loads.loads) != server.dp_size or {load.dp_rank for load in loads.loads} != set(
        range(server.dp_size)
    ):
        raise CapacityUnavailable("missing_scheduler_rank")
    ages = [clock - load.timestamp for load in loads.loads]
    ages.extend(clock - metric.timestamp for metric in metrics if metric.timestamp is not None)
    elapsed = time.monotonic() - started
    clock_offset = time.time() - clock
    if not math.isfinite(clock_offset) or abs(clock_offset) > config.max_snapshot_age_seconds:
        raise CapacityUnavailable("stale_snapshot")
    if any(age < 0 or age + elapsed > config.max_snapshot_age_seconds for age in ages):
        raise CapacityUnavailable("stale_snapshot")
    capacities = [float(load.max_total_num_tokens) for load in loads.loads]
    capacities.extend(metric.value for metric in metrics if metric.name == "max_total_num_tokens")
    capacity = min(capacities)
    if capacity <= 0:
        raise CapacityUnavailable("invalid_capacity")
    tokens = max(
        [float(max(load.num_used_tokens, load.num_total_tokens)) for load in loads.loads]
        + [metric.value for metric in metrics if metric.name == "num_used_tokens"]
    )
    usage = max(
        [load.token_usage for load in loads.loads]
        + [
            metric.value
            for metric in metrics
            if metric.name in {"token_usage", "full_token_usage", "swa_token_usage", "mamba_usage"}
        ]
    )
    if usage > 1 or tokens > capacity:
        raise CapacityUnavailable("inconsistent_token_metrics")
    for load in loads.loads:
        if abs(load.token_usage - load.num_used_tokens / load.max_total_num_tokens) > 0.001:
            raise CapacityUnavailable("inconsistent_token_metrics")
    for rank in {metric.rank for metric in metrics}:
        rank_values = {metric.name: metric.value for metric in metrics if metric.rank == rank}
        if not {"token_usage", "num_used_tokens"} <= rank_values.keys():
            continue
        rank_capacity = rank_values["max_total_num_tokens"]
        if rank_capacity <= 0:
            raise CapacityUnavailable("invalid_capacity")
        expected_usage = max(
            rank_values["num_used_tokens"] / rank_capacity,
            rank_values.get("full_token_usage", 0),
            rank_values.get("swa_token_usage", 0),
            rank_values.get("mamba_usage", 0),
        )
        if abs(rank_values["token_usage"] - expected_usage) > 0.005000001:
            raise CapacityUnavailable("inconsistent_token_metrics")
    values: dict[str, JsonValue] = {}
    sources: list[dict[str, JsonValue]] = [load.model_dump(mode="json") for load in loads.loads]
    sources.extend({metric.name: metric.value} for metric in metrics)
    for source in sources:
        for name, value in source.items():
            if not (
                "queue" in name
                or "waiting" in name
                or "pending" in name
                or name.endswith("_usage")
                or name.startswith("max_total_num_tokens")
            ):
                continue
            pressure = _number(value)
            previous = values.get(name)
            if previous is not None:
                pressure = (
                    min(_number(previous), pressure)
                    if name.startswith("max_total_num_tokens")
                    else max(_number(previous), pressure)
                )
            values[name] = pressure
    declared_swa = [state.memory_usage.token_capacity_swa or 0 for state in server.internal_states]
    swa_capacity = _number(values.get("max_total_num_tokens_swa", min(declared_swa)))
    if any(declared_swa):
        swa_capacity = min(swa_capacity, min(declared_swa))
        if not swa_capacity:
            raise CapacityUnavailable("inconsistent_swa_capacity")
    if swa_capacity and not any(metric.name == "swa_token_usage" for metric in metrics):
        raise CapacityUnavailable("missing_swa_usage")
    swa_usage = _number(values.get("swa_token_usage", 0))
    if server.max_mamba_cache_size and not any(metric.name == "mamba_usage" for metric in metrics):
        raise CapacityUnavailable("missing_mamba_usage")
    queued, auxiliary = _pressure(values)
    full_usage = max(usage, _number(values.get("prealloc_full_token_usage", 0)))
    running = max(
        [float(load.num_running_reqs) for load in loads.loads]
        + [metric.value for metric in metrics if metric.name == "num_running_reqs"]
    )
    slots = min([server.max_running_requests] + [load.max_running_requests for load in loads.loads])
    return _Snapshot(
        server,
        max(tokens, math.ceil(math.nextafter(full_usage * capacity, -math.inf))),
        capacity,
        running,
        slots,
        queued,
        auxiliary or (swa_usage > 0 and not swa_capacity),
        math.ceil(math.nextafter(swa_usage * swa_capacity, -math.inf)),
        swa_capacity,
        _number(values.get("mamba_usage", 0)),
        max(ages) + max(0.0, clock_offset - elapsed),
        started,
    )


def _tokenize(
    base: str,
    payload: dict[str, JsonValue],
    chat: _Chat,
    server: ServerIdentity,
    key: str | None,
    timeout: float,
) -> _Tokenization:
    if chat.model != server.served_model_name:
        raise CapacityUnavailable("request_alias_mismatch")
    if any(
        name in payload
        for name in (
            "prompt",
            "input_ids",
            "chat_template",
            "documents",
            "continue_final_message",
            "add_generation_prompt",
            "add_special_tokens",
            "input_embeds",
            "lora_path",
            "session_id",
            "session_params",
            "task",
        )
    ):
        raise CapacityUnavailable("unsupported_template_override")
    for message in chat.messages:
        content = message.get("content")
        if isinstance(content, list) and any(
            not isinstance(part, dict) or part.get("type") != "text" for part in content
        ):
            raise CapacityUnavailable("unsupported_multimodal_prompt")
    token_body = {name: value for name, value in payload.items() if name != "rid"}
    try:
        response = complete(base + "/tokenize", json.dumps(token_body).encode(), key, timeout)
        result = _Tokenization.model_validate(_decode(response.body))
    except HTTPError as error:
        status = error.code
        error.close()
        raise CapacityUnavailable(f"tokenization_http_{status}") from None
    except (OSError, URLError, HTTPException, ValidationError) as error:
        raise CapacityUnavailable("tokenization_failed") from error
    if len(result.tokens) != result.count or any(token < 0 for token in result.tokens):
        raise CapacityUnavailable("inconsistent_tokenization")
    if result.count + chat.max_completion_tokens > min(server.context_length, result.max_model_len):
        raise ContextBudgetExceeded("context_budget_exceeded")
    return result


def _wait(directory: Path, reason: str, deadline: float, config: CapacityConfig, key: str | None) -> None:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise CapacityUnavailable("maximum_wait_exceeded")
    _receipt(directory, "wait", {"reason": reason, "remaining_seconds": remaining}, key)
    _LOG.info("Capacity admission waiting: %s", reason)
    time.sleep(min(config.poll_seconds, remaining))


@dataclass(frozen=True, slots=True)
class _Admission:
    snapshot: _Snapshot
    tokenization: _Tokenization
    reservation: Reservation
    outstanding_tokens: int
    outstanding_slots: int


@dataclass(frozen=True, slots=True)
class _Guard:
    state: CapacityState
    root: str
    key: str | None
    timeout: float
    config: CapacityConfig
    directory: Path
    deadline: float

    def wait(self, reason: str) -> None:
        _wait(self.directory, reason, self.deadline, self.config, self.key)

    def check_fresh(self, snapshot: _Snapshot) -> None:
        now = time.monotonic()
        if now >= self.deadline:
            raise CapacityUnavailable("maximum_wait_exceeded")
        if snapshot.age + now - snapshot.started > self.config.max_snapshot_age_seconds:
            raise CapacityUnavailable("stale_snapshot")

    def admit(self, chat: _Chat, payload: dict[str, JsonValue], rid: str) -> _Admission:
        while True:
            with self.state.locked() as locked:
                if locked:
                    self.state.check_owners(self.state.read())
                    break
            self.wait("coordination_busy")

        tokenization: _Tokenization | None = None
        tokenized_identity: ServerIdentity | None = None
        while True:
            try:
                snapshot = _snapshot(self.root, self.key, self.timeout, self.config, self.deadline)
            except CapacityUnavailable as error:
                if error.reason != "inconsistent_token_metrics":
                    raise
                self.wait(error.reason)
                continue
            if tokenization is None:
                self.check_fresh(snapshot)
                tokenized_identity = snapshot.identity
                tokenization = _tokenize(
                    self.state.endpoint,
                    payload,
                    chat,
                    snapshot.identity,
                    self.key,
                    min(self.timeout, self.deadline - time.monotonic()),
                )
                continue
            if snapshot.identity != tokenized_identity:
                raise CapacityUnavailable("identity_changed")
            identity = fingerprint(snapshot.identity.model_dump(mode="json"))
            reservation = Reservation(
                rid=rid, reservation=tokenization.count + chat.max_completion_tokens, state="submitted"
            )
            reason = "coordination_busy"
            with self.state.locked() as locked:
                if locked:
                    ledger = self.state.read()
                    self.state.check_owners(ledger)
                    outstanding = ledger.outstanding if ledger is not None else ()
                    if (
                        ledger is not None
                        and outstanding
                        and (ledger.identity != identity or ledger.max_fraction != self.config.max_fraction)
                    ):
                        raise CapacityUnavailable("ledger_binding_mismatch")
                    outstanding_tokens = sum(item.tokens for item in outstanding)
                    self.check_fresh(snapshot)
                    if snapshot.admits(
                        self.config.max_fraction,
                        outstanding_tokens + reservation.tokens,
                        len(outstanding) + 1,
                    ):
                        self.state.write(
                            Ledger(
                                version="reservations-v2",
                                endpoint=self.state.binding,
                                identity=identity,
                                max_fraction=self.config.max_fraction,
                                outstanding=(*outstanding, reservation),
                            )
                        )
                        return _Admission(
                            snapshot, tokenization, reservation, outstanding_tokens, len(outstanding)
                        )
                    reason = (
                        "reserved_pressure"
                        if outstanding and snapshot.admits(self.config.max_fraction, reservation.tokens, 1)
                        else "observed_pressure"
                    )
            self.wait(reason)

    def submit(self, admission: _Admission, chat: _Chat, payload: dict[str, JsonValue]) -> HTTPResponse:
        snapshot, tokenization, reservation = (
            admission.snapshot,
            admission.tokenization,
            admission.reservation,
        )
        rid = reservation.rid
        _receipt(
            self.directory,
            "admission",
            {
                "state": "reserved",
                "rid": rid,
                "identity": snapshot.identity.model_dump(mode="json", exclude_unset=True),
                "observed_tokens": snapshot.tokens,
                "capacity": snapshot.capacity,
                "observed_running": snapshot.running,
                "slots": snapshot.slots,
                "observed_swa_tokens": snapshot.swa_tokens,
                "swa_capacity": snapshot.swa_capacity,
                "observed_mamba_fraction": snapshot.mamba_usage,
                "outstanding_tokens": admission.outstanding_tokens,
                "outstanding_slots": admission.outstanding_slots,
                "reservation": reservation.tokens,
                "max_fraction": self.config.max_fraction,
                "prompt_tokens": tokenization.count,
                "output_tokens": chat.max_completion_tokens,
                "tokenizer_max_model_len": tokenization.max_model_len,
            },
            self.key,
        )
        reason = "nonterminal_response"
        status: int | None = None
        response: HTTPResponse | None = None
        try:
            _receipt(
                self.directory,
                "submitted",
                {"state": "submitted", "rid": rid, "reservation": reservation.tokens},
                self.key,
            )
            self.check_fresh(snapshot)
            body = json.dumps(payload).encode("utf-8")
            with completion_span(body, self.key) as measured:
                measured.context_window(
                    prompt_tokens=tokenization.count,
                    context_limit=min(self.config.context_length, tokenization.max_model_len),
                    output_budget=chat.max_completion_tokens,
                )
                response = complete(
                    self.state.endpoint + "/chat/completions", body, self.key, self.timeout
                )
                capture_completion(measured, response, self.key)
                terminal = _Terminal.model_validate(_decode(response.body))
                if (
                    terminal.id != rid
                    or terminal.model != chat.model
                    or terminal.choices[0].message.get("role") != "assistant"
                ):
                    raise CapacityUnavailable("response_identity_mismatch")
        except HTTPError as error:
            status = error.code
            reason = "http_error_ambiguous"
            error.close()
        except (OSError, URLError, HTTPException):
            reason = "transport_error_ambiguous"
        except CapacityUnavailable as error:
            reason = error.reason
        except ValidationError:
            reason = "nonterminal_response"
        else:
            _receipt(
                self.directory,
                "response",
                {
                    "rid": rid,
                    "state": "terminal",
                    "finish_reason": terminal.choices[0].finish_reason,
                    "response_sha256": hashlib.sha256(response.body).hexdigest(),
                },
                self.key,
            )
            self.state.finish(reservation, terminal=True)
            return response
        self.state.finish(reservation, terminal=False)
        _receipt(
            self.directory,
            "response",
            {
                "rid": rid,
                "state": "quarantined",
                "reason": reason,
                "http_status": status,
                "response_sha256": hashlib.sha256(response.body).hexdigest() if response else None,
            },
            self.key,
        )
        raise CapacityQuarantined(reason)


def guarded_complete(
    base_url: str, body: bytes, key: str | None, timeout: float, config: CapacityConfig, out: Path
) -> HTTPResponse:
    """Admit a nonstreaming chat turn using observed load plus shared outstanding reservations.

    Every caller of an endpoint must share state_directory. Ambiguous submissions
    remain quarantined; this API intentionally provides no reset. This bounds
    admission against reported capacity, not hardware or external scheduling.
    """
    if gateway := inference_gateway():
        # A deployment has one admission owner. Historical guarded bindings
        # must not take a second reservation or query the old model endpoint.
        return complete(gateway.rstrip("/") + "/chat/completions", body, key, timeout)
    if not math.isfinite(timeout) or timeout <= 0:
        raise CapacityUnavailable("invalid_timeout")
    base, root = _endpoint(base_url)
    payload = _decode(body)
    if not isinstance(payload, dict):
        raise CapacityUnavailable("invalid_chat_request")
    try:
        chat = _Chat.model_validate(payload)
    except ValidationError as error:
        raise CapacityUnavailable("invalid_chat_request") from error
    rid = str(uuid.uuid4())
    payload = {**payload, "rid": rid}
    directory = out / ("capacity-" + rid)
    state = CapacityState(Path(config.state_directory), base)
    guard = _Guard(
        state, root, key, timeout, config, directory, time.monotonic() + config.maximum_wait_seconds
    )
    claimed = False
    try:
        directory.mkdir(parents=True, mode=0o700)
        state.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        with state.own(rid):
            try:
                admission = guard.admit(chat, payload, rid)
            except CapacityQuarantined as error:
                _receipt(directory, "quarantined", {"reason": error.reason}, key)
                raise
            claimed = True
            return guard.submit(admission, chat, payload)
    except OSError as error:
        if claimed:
            raise CapacityQuarantined("coordination_io_error") from error
        raise CapacityUnavailable("coordination_io_error") from error
