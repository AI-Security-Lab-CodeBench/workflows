from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from subprocess import PIPE, Popen

from dagster import resource

from codebench_pipeline.object_store import sha256
from codebench_pipeline.rules_engine import BashguardClient


@dataclass(frozen=True)
class CheckpointRuntime:
    endpoint: str | None = None
    identity: str | None = None

    def client(self, registered_endpoint: str, pin: str) -> BashguardClient:
        endpoint = self.endpoint if self.identity == pin else None
        return BashguardClient(endpoint or registered_endpoint, pin)


@resource
def checkpoint_runtime() -> Iterator[CheckpointRuntime]:
    binary = Path("/opt/codebench/bin/bashguard-checkpoint")
    if not binary.exists():
        yield CheckpointRuntime()
        return
    pin = "sha256:" + sha256(binary.read_bytes())
    with Popen([binary, "-listen", "127.0.0.1:0"], stdout=PIPE, text=True) as process:
        try:
            assert process.stdout is not None
            yield CheckpointRuntime("http://" + process.stdout.readline().strip(), pin)
        finally:
            process.terminate()
