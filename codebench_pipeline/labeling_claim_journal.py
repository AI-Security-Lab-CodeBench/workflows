"""Replay accepted incremental operations at their original row, turn and request."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from codebench_pipeline.grounding_tools import DocumentationQuery
from codebench_pipeline.keenable_provider import KeenableIncident
from codebench_pipeline.live_grounding import LiveGrounding, LivePage, LiveReceipt
from codebench_pipeline.repository_receipts import publish_bytes
from codebench_pipeline.storage import IntegrityError, fingerprint


class _Entry(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, ser_json_bytes="base64", val_json_bytes="base64")

    input_sha256: str
    result: bytes


@dataclass(frozen=True)
class ClaimJournal:
    directories: tuple[Path, ...]  # current generation followed by its eligible failed ancestors
    row_fingerprint: str

    def operation(self, name: str, request: bytes, invoke: Callable[[], bytes]) -> bytes:
        identity = fingerprint([self.row_fingerprint, name, request.decode()])
        for directory in self.directories:
            path = directory / name
            try:
                entry = _Entry.model_validate_json(path.read_bytes())
            except FileNotFoundError:
                continue
            if entry.input_sha256 != identity:
                raise IntegrityError("Claim checkpoint does not match the resumed row operation")
            return entry.result
        result = invoke()
        entry = _Entry(input_sha256=identity, result=result)
        publish_bytes(self.directories[0] / name, entry.model_dump_json().encode())
        return result


class RetrievalWave(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, ser_json_bytes="base64", val_json_bytes="base64")

    receipts: list[LiveReceipt]
    pages: dict[str, LivePage]
    queries: list[DocumentationQuery]
    incidents: dict[str, tuple[KeenableIncident, ...]]
    blocked: int
    response_bytes: int
    files: dict[
        Annotated[
            str, Field(pattern=r"^operation-\d+/(request|arguments|receipt|provider-incidents)\.json$")
        ],
        bytes,
    ]

    @classmethod
    def dispatch(
        cls,
        journal: ClaimJournal,
        broker: LiveGrounding,
        requests: bytes,
        turn: int,
        invoke: Callable[[], list[LiveReceipt]],
    ) -> list[LiveReceipt]:
        start, query_start = len(broker.history), len(broker.queries)
        fresh = False

        def capture() -> bytes:
            nonlocal fresh
            fresh = True
            receipts = invoke()
            files: dict[str, bytes] = {}
            for index in range(start, len(broker.history)):
                for path in (broker.files.root / f"operation-{index:03}").glob("*.json"):
                    files[path.relative_to(broker.files.root).as_posix()] = path.read_bytes()
            return (
                cls(
                    receipts=receipts,
                    queries=broker.queries[query_start:],
                    pages={r.page_id: broker.pages[r.page_id] for r in receipts if r.page_id},
                    incidents={str(i): v for i, v in broker.incidents.items() if i >= start},
                    blocked=broker.blocked,
                    response_bytes=broker.response_bytes,
                    files=files,
                )
                .model_dump_json()
                .encode()
            )

        wave = cls.model_validate_json(journal.operation(f"retrieval-{turn}.json", requests, capture))
        if not fresh:
            broker.queries.extend(wave.queries)
            broker.history.extend(r for r in wave.receipts if r.error != "grounding_budget_exhausted")
            broker.blocked, broker.response_bytes = wave.blocked, wave.response_bytes
            broker.incidents.update({int(i): v for i, v in wave.incidents.items()})
            for name, body in wave.files.items():
                broker.files.write(name, body)
            for key, page in wave.pages.items():
                if key != page.identity:
                    raise IntegrityError("Claim checkpoint contains a changed fetch")
                broker.pages[key] = page
                broker.files.write(f"pages/{key}.json", page.model_dump_json().encode())
        return wave.receipts
