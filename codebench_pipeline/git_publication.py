import os
import shlex
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Protocol

from codebench_pipeline.storage import IntegrityError

type FileContent = bytes | Callable[[bytes], bytes]


class GitPublisher(Protocol):
    def __call__(
        self, repository: str, branches: Mapping[str, Mapping[str, FileContent]], message: str,
        require_current: Callable[[], None], *, base_branch: str | None = None,
    ) -> dict[str, str]: ...


def publish_files(
    repository: str,
    branches: Mapping[str, Mapping[str, FileContent]],
    message: str,
    require_current: Callable[[], None],
    *,
    base_branch: str | None = None,
) -> dict[str, str]:
    """Commit allowlisted files on the fetched tips; publish all refs in one transaction."""
    identity = Path("/run/codebench-git/identity")
    known_hosts = Path("/run/codebench-git/known_hosts")
    if not identity.is_file() or not known_hosts.is_file():
        raise IntegrityError("Git publication requires the mounted project identity and known_hosts")
    env = {
        "PATH": os.defpath,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_SSH_COMMAND": shlex.join([
            "ssh", "-F", "/dev/null", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", f"UserKnownHostsFile={known_hosts}", "-o", "IdentitiesOnly=yes", "-o",
            "IdentityAgent=none", "-o", "ConnectTimeout=15", "-i", str(identity),
        ]),
        "GIT_AUTHOR_NAME": os.environ["CODEBENCH_GIT_AUTHOR_NAME"],
        "GIT_AUTHOR_EMAIL": os.environ["CODEBENCH_GIT_AUTHOR_EMAIL"],
        "GIT_COMMITTER_NAME": os.environ["CODEBENCH_GIT_AUTHOR_NAME"],
        "GIT_COMMITTER_EMAIL": os.environ["CODEBENCH_GIT_AUTHOR_EMAIL"],
    }
    return push_files(repository, branches, message, require_current, env=env, base_branch=base_branch)


def push_files(
    repository: str,
    branches: Mapping[str, Mapping[str, FileContent]],
    message: str,
    require_current: Callable[[], None],
    *,
    env: Mapping[str, str],
    base_branch: str | None = None,
) -> dict[str, str]:
    if not branches or any(not files for files in branches.values()):
        raise IntegrityError("Publication requires files for every destination")

    with TemporaryDirectory(prefix="codebench-git-") as directory:
        root = Path(directory)

        def git(*args: str) -> str:
            return subprocess.run(
                ["git", *args], cwd=root, env=env,
                stdin=subprocess.DEVNULL, capture_output=True, check=True, text=True, timeout=90,
            ).stdout.strip()

        def remote_heads() -> dict[str, str]:
            return {
                ref.removeprefix("refs/heads/"): digest
                for line in git("ls-remote", "--heads", "publication", *refs).splitlines()
                for digest, ref in [line.split("\t")]
            }

        refs = [f"refs/heads/{branch}" for branch in branches]
        if base_branch is not None:
            refs.append(f"refs/heads/{base_branch}")
        git("init", "--quiet")
        git("config", "core.hooksPath", os.devnull)
        for ref in refs:
            git("check-ref-format", ref)
        git("remote", "add", "publication", repository)
        heads = remote_heads()
        commits: dict[str, str] = {}
        refspecs: list[str] = []
        for branch, files in branches.items():
            parent = heads.get(branch)
            if parent is None and base_branch is not None:
                parent = heads.get(base_branch)
            if parent is None:
                raise IntegrityError(f"No remote publication base for {branch}")
            git("fetch", "--no-tags", "--depth=1", "publication", parent)
            git("checkout", "--quiet", "--detach", parent)
            for name, content in files.items():
                relative = PurePosixPath(name)
                path = root / relative
                if (
                    relative.is_absolute() or not relative.parts
                    or any(part in {"..", ".git"} for part in relative.parts)
                    or not path.resolve().is_relative_to(root) or path.is_symlink()
                    or any(p.is_symlink() for p in path.parents if p != root and p.is_relative_to(root))
                ):
                    raise IntegrityError(f"Unsafe publication path: {name}")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content if isinstance(content, bytes) else content(path.read_bytes()))
            git("add", "--", *files)
            if git("diff", "--cached", "--name-only"):
                git("commit", "--quiet", "-m", message)
            commits[branch] = commit = git("rev-parse", "HEAD")
            if commit != heads.get(branch):
                refspecs.append(f"{commit}:refs/heads/{branch}")

        require_current()
        if remote_heads() != heads:
            raise IntegrityError("Remote publication tips changed while preparing the release; retry")
        if refspecs:
            git("push", "--atomic", "publication", *refspecs)
        verified = remote_heads()
        if any(verified.get(branch) != digest for branch, digest in commits.items()):
            raise IntegrityError("Git did not confirm the expected publication refs")
        return commits
