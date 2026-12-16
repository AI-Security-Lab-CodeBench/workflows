import subprocess
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from dagster import Config
from pydantic import TypeAdapter, ValidationError

from codebench_pipeline.models import Digest
from codebench_pipeline.object_store import sha256
from codebench_pipeline.repository_receipts import publish_bytes, read_evidence_bytes
from codebench_pipeline.rules_artifacts import FinalizedRules
from codebench_pipeline.rules_engine import BashguardClient
from codebench_pipeline.storage import IntegrityError

MAX_IMPORT_BYTES = 16 * 1024 * 1024
_DIGEST = TypeAdapter(Digest)


class RulesReleaseConfig(Config):
    artifact_sha256: str | None = None
    evaluator_sha256: str | None = None


@dataclass(frozen=True)
class RulesReleaseImports:
    directory: Path
    binary: Path
    binary_digest: str | None

    @classmethod
    def for_home(cls, home: Path) -> "RulesReleaseImports":
        binary = Path(__file__).resolve().parents[1] / "bin/bashguard-http"
        return cls(home / "rules-release-imports", binary, sha256(binary.read_bytes()) if binary.is_file() else None)

    def stage(self, digest: str, payload: bytes) -> None:
        _decode_release(payload, digest)
        publish_bytes(self.directory / _DIGEST.validate_python(digest), payload)

    def load(self, digest: str) -> FinalizedRules:
        key = _DIGEST.validate_python(digest)
        return _decode_release(read_evidence_bytes(self.directory, key, limit=MAX_IMPORT_BYTES + 1), digest)

    @contextmanager
    def evaluator(self, digest: str) -> Generator[BashguardClient]:
        if self.binary_digest != _DIGEST.validate_python(digest):
            raise IntegrityError("The packaged BashGuard evaluator does not match the supplied SHA-256")
        with subprocess.Popen(
            [self.binary, "-listen", "127.0.0.1:0"], stdout=subprocess.PIPE, text=True,
        ) as process:
            try:
                assert process.stdout is not None
                host, _, port = process.stdout.readline().strip().partition(":")
                if host != "127.0.0.1" or not port.isdecimal():
                    raise IntegrityError("The packaged BashGuard evaluator did not start on loopback")
                yield BashguardClient(f"http://{host}:{port}", "sha256:" + digest)
            finally:
                if process.poll() is None:
                    process.terminate()


def _decode_release(payload: bytes, digest: str) -> FinalizedRules:
    if not payload or len(payload) > MAX_IMPORT_BYTES or sha256(payload) != digest:
        raise IntegrityError("Private rules release artifact does not match the supplied SHA-256 or size limit")
    try:
        return FinalizedRules.model_validate_json(payload, strict=True)
    except ValidationError:
        raise IntegrityError("Private rules release artifact has an invalid schema") from None
