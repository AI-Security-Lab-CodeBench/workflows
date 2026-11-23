from __future__ import annotations

import fcntl
import hashlib
import json
import os
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, JsonValue

from .agent_events import InferenceError, parse_json
from .models import Digest
from .storage import IntegrityError, open_directory, open_regular_file

_RID: Final = r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"


class CapacityUnavailable(InferenceError):
    """Admission failed before generation; no submission is authorized."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class CapacityQuarantined(CapacityUnavailable):
    """A durable reservation may still own server work and cannot be reused."""


class _MemoryPools(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True)
    token_capacity_swa: int | None = Field(ge=0)


class _SchedulerState(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True)
    memory_usage: _MemoryPools


class ServerIdentity(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True)

    model_path: str = Field(min_length=1)
    tokenizer_path: str = Field(min_length=1)
    served_model_name: str = Field(min_length=1)
    context_length: int = Field(gt=0)
    max_running_requests: int = Field(gt=0)
    tp_size: int = Field(gt=0, validation_alias=AliasChoices("tp_size", "tp"))
    dp_size: int = Field(gt=0, validation_alias=AliasChoices("dp_size", "dp"))
    version: str = Field(min_length=1)
    enable_metrics_for_all_schedulers: bool
    max_mamba_cache_size: int | None = Field(default=None, ge=0)
    internal_states: tuple[_SchedulerState, ...] = Field(min_length=1, strict=False)


class _LegacyLedger(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    endpoint: str
    rid: str = Field(pattern=_RID)
    state: Literal["reserved", "submitted", "terminal", "quarantined"]
    reservation: int = Field(ge=0)
    identity: ServerIdentity
    reason: str | None = None


class Reservation(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rid: str = Field(pattern=_RID)
    tokens: int = Field(alias="reservation", gt=0)
    state: Literal["submitted", "quarantined"]


class Ledger(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    version: Literal["reservations-v2"]
    endpoint: Digest
    identity: Digest
    max_fraction: float = Field(gt=0, le=0.5, allow_inf_nan=False)
    outstanding: tuple[Reservation, ...] = Field(strict=False)


def write_durable(path: Path, value: JsonValue) -> None:
    temporary = path.with_name(path.name + "." + str(uuid.uuid4()) + ".tmp")
    data = json.dumps(value, allow_nan=False, sort_keys=True).encode("utf-8")
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class CapacityState:
    directory: Path
    endpoint: str

    @property
    def binding(self) -> Digest:
        return hashlib.sha256(self.endpoint.encode()).hexdigest()

    @property
    def path(self) -> Path:
        return self.directory / (self.binding + ".json")

    @contextmanager
    def locked(self, *, blocking: bool = False) -> Generator[bool]:
        descriptor = os.open(self.directory / (self.binding + ".lock"), os.O_RDWR | os.O_CREAT, 0o600)
        with os.fdopen(descriptor, "a+b") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
            except BlockingIOError:
                yield False
            else:
                yield True

    def _owner_path(self, rid: str) -> Path:
        return self.directory / f"{self.binding}.{rid}.owner"

    @contextmanager
    def own(self, rid: str) -> Generator[None]:
        path = self._owner_path(rid)
        descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(descriptor, "a+b") as owner:
                fcntl.flock(owner.fileno(), fcntl.LOCK_EX)
                yield
        finally:
            path.unlink(missing_ok=True)

    def read(self) -> Ledger | None:
        try:
            with open_directory(self.directory) as directory:
                try:
                    with open_regular_file(directory, self.path.name) as stream:
                        raw = stream.read()
                except FileNotFoundError:
                    return None
        except (IntegrityError, OSError) as error:
            raise CapacityQuarantined("invalid_ledger") from error
        try:
            value = parse_json(raw.decode())
            if isinstance(value, dict) and "version" in value:
                ledger = Ledger.model_validate(value)
            else:
                legacy = _LegacyLedger.model_validate(value)
                if legacy.endpoint != self.endpoint or legacy.state != "terminal" or legacy.reservation != 0:
                    raise CapacityQuarantined("unresolved_ledger")
                return None
        except CapacityQuarantined:
            raise
        except (ValueError, InferenceError, RecursionError) as error:
            raise CapacityQuarantined("invalid_ledger") from error
        if ledger.endpoint != self.binding or len({item.rid for item in ledger.outstanding}) != len(
            ledger.outstanding
        ):
            raise CapacityQuarantined("invalid_ledger")
        return ledger

    def check_owners(self, ledger: Ledger | None) -> None:
        if ledger is None:
            return
        for item in ledger.outstanding:
            if item.state == "quarantined":
                raise CapacityQuarantined("unresolved_ledger")
            try:
                with self._owner_path(item.rid).open("rb") as owner:
                    try:
                        fcntl.flock(owner.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
            except FileNotFoundError as error:
                raise CapacityQuarantined("orphaned_reservation") from error
            raise CapacityQuarantined("orphaned_reservation")

    def write(self, ledger: Ledger) -> None:
        write_durable(self.path, ledger.model_dump(mode="json", by_alias=True))

    def finish(self, reservation: Reservation, *, terminal: bool) -> None:
        with self.locked(blocking=True) as locked:
            ledger = self.read() if locked else None
            if ledger is None or reservation not in ledger.outstanding:
                raise CapacityQuarantined("reservation_ownership_lost")
            outstanding = tuple(item for item in ledger.outstanding if item.rid != reservation.rid)
            if not terminal:
                outstanding += (
                    Reservation(rid=reservation.rid, reservation=reservation.tokens, state="quarantined"),
                )
            self.write(ledger.model_copy(update={"outstanding": outstanding}))
