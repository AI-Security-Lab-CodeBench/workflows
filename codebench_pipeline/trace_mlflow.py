import json
import socket
from collections.abc import Iterator
from itertools import chain, islice
from typing import Final

import httpx2
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from codebench_pipeline.trace_projection import Projection

_EXPERIMENT: Final = "CodeBench"
_EXPERIMENTS: Final = "api/2.0/mlflow/experiments"
_MAX_ACK_BYTES: Final = 4 * 1024 * 1024
_BATCH_BYTES: Final = 4 * 1024 * 1024
_BATCH_SPANS: Final = 256
_OTLP_PREFIX: Final = b'{"resourceSpans":[{"scopeSpans":[{"scope":{"name":"codebench.dagster"},"spans":['
_OTLP_SUFFIX: Final = b"]}]}]}"


class TraceDeliveryError(RuntimeError):
    """A trace has not been acknowledged by the tracking server."""


class _Experiment(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True)

    experiment_id: str = Field(pattern=r"^[0-9]+$")


class _ExperimentLookup(BaseModel):
    experiment: _Experiment


class _Problem(BaseModel):
    error_code: str


class _Partial(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    rejectedSpans: int | str = 0
    errorMessage: str = ""


class _Acknowledgment(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    partialSuccess: _Partial = Field(default_factory=_Partial)


def mlflow_client(uri: str) -> httpx2.Client:
    return httpx2.Client(
        base_url=uri,
        transport=httpx2.HTTPTransport(
            trust_env=False,
            limits=httpx2.Limits(max_connections=1, max_keepalive_connections=1),
            socket_options=[(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)],
        ),
        timeout=httpx2.Timeout(connect=3, read=5, write=5, pool=3),
        follow_redirects=False,
        trust_env=False,
        headers={"Accept": "application/json", "Accept-Encoding": "identity"},
    )


def _lookup(client: httpx2.Client) -> str | None:
    response = client.get(f"{_EXPERIMENTS}/get-by-name", params={"experiment_name": _EXPERIMENT})
    if response.status_code == 200:
        return _ExperimentLookup.model_validate_json(response.content).experiment.experiment_id
    if (
        response.status_code in (400, 404)
        and _Problem.model_validate_json(response.content).error_code == "RESOURCE_DOES_NOT_EXIST"
    ):
        return None
    raise TraceDeliveryError(f"experiment lookup returned HTTP {response.status_code}")


def experiment_id(client: httpx2.Client) -> str:
    existing = _lookup(client)
    if existing is not None:
        return existing
    response = client.post(f"{_EXPERIMENTS}/create", json={"name": _EXPERIMENT})
    if response.status_code == 200:
        return _Experiment.model_validate_json(response.content).experiment_id
    if (
        response.status_code in (400, 409)
        and _Problem.model_validate_json(response.content).error_code == "RESOURCE_ALREADY_EXISTS"
    ):
        existing = _lookup(client)
        if existing is not None:
            return existing
    raise TraceDeliveryError(f"experiment creation returned HTTP {response.status_code}")


def export_trace(
    client: httpx2.Client, experiment: str, projection: Projection, *, after_span_id: str | None,
) -> Iterator[str | None]:
    """Yield the acknowledged span position, then None when the run is complete."""
    if not projection.spans:
        return
    root = projection.spans[0]
    start = 1
    if after_span_id is not None:
        start = next(
            (index + 1 for index, span in enumerate(projection.spans) if span["spanId"] == after_span_id),
            1,
        )
    batch: list[bytes] = []
    envelope_size = len(_OTLP_PREFIX) + len(_OTLP_SUFFIX)
    size = envelope_size
    last = ""
    # MLflow upserts spans by ID. Send the root in the last batch so the trace
    # becomes terminal only when the last of its descendants arrive.
    for span in chain(islice(projection.spans, start, None), (root,)):
        encoded = json.dumps(projection.with_payloads(span), separators=(",", ":"), ensure_ascii=False).encode()
        if batch and (size + 1 + len(encoded) > _BATCH_BYTES or len(batch) == _BATCH_SPANS):
            _export_batch(client, experiment, batch)
            yield last
            batch.clear()
            size = envelope_size
        if span is root:
            batch.insert(0, encoded)
        else:
            batch.append(encoded)
        size += len(encoded)
        if len(batch) > 1:
            size += 1  # Separator between encoded spans.
        last = span["spanId"]
    _export_batch(client, experiment, batch)
    yield None


def _export_batch(client: httpx2.Client, experiment: str, spans: list[bytes]) -> None:
    with client.stream(
        "POST", "v1/traces",
        content=_OTLP_PREFIX + b",".join(spans) + _OTLP_SUFFIX,
        headers={"Content-Type": "application/json", "X-MLflow-Experiment-Id": experiment},
    ) as response:
        if response.status_code != 200:
            raise TraceDeliveryError(f"OTLP ingestion returned HTTP {response.status_code}")
        if response.headers.get("content-type", "").partition(";")[0].lower().strip() != "application/json":
            raise TraceDeliveryError("OTLP ingestion returned a non-JSON acknowledgment")
        body = bytearray()
        for chunk in response.iter_bytes(chunk_size=65536):
            if len(body) + len(chunk) > _MAX_ACK_BYTES:
                raise TraceDeliveryError("OTLP acknowledgment exceeded the response size limit")
            body.extend(chunk)
    try:
        ack = _Acknowledgment.model_validate_json(body)
    except ValidationError:
        raise TraceDeliveryError("OTLP acknowledgment was malformed") from None
    if ack.partialSuccess.rejectedSpans not in (0, "0"):
        raise TraceDeliveryError("OTLP acknowledgment rejected spans")
