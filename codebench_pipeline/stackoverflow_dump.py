"""Content-addressed, offline Stack Overflow Posts reader. Never fetch post URLs."""

import os
import re
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from hashlib import sha256
from html import unescape
from typing import BinaryIO, Literal
from uuid import uuid4
from xml.etree import ElementTree

import httpx2
import pyarrow.parquet as parquet
from pydantic import Field, JsonValue

from scripts.dataset_schema import SECRET_PATTERNS

from .models import Digest
from .repository_branch_config import AnswerDump, PostsFile
from .repository_config import RepositoryModel
from .repository_receipts import RepositoryRun
from .storage import IntegrityError, open_directory, open_regular_file

_COLUMNS = ["Id", "PostTypeId", "ParentId", "OwnerUserId", "Score", "ContentLicense", "Body"]
_LICENSES = {"CC BY-SA 2.5", "CC BY-SA 3.0", "CC BY-SA 4.0"}


class Answer(RepositoryModel):
    answer_id: int = Field(gt=0)
    question_id: int = Field(gt=0)
    owner_id: int = Field(gt=0)
    score: int
    content_license: Literal["CC BY-SA 2.5", "CC BY-SA 3.0", "CC BY-SA 4.0"]
    file_sha256: Digest

    @property
    def source_id(self) -> str:
        return f"stackoverflow-{self.answer_id}"

    @property
    def url(self) -> str:
        return f"https://stackoverflow.com/a/{self.answer_id}"

    @property
    def attribution(self) -> str:
        return f"Stack Overflow answer {self.url} by https://stackoverflow.com/users/{self.owner_id}"

    @property
    def license_url(self) -> str:
        return f"https://creativecommons.org/licenses/by-sa/{self.content_license.split()[-1]}/"


def catalog_files(dump: AnswerDump) -> Iterator[dict[str, JsonValue]]:
    for item in dump.files:
        yield {
            "source_id": f"{dump.origin_id}-{item.sha256}", "source_url": item.url,
            "license": "per-post ContentLicense", "license_url": "https://stackoverflow.com/help/licensing",
            "attribution": "Stack Overflow contributors", "revision": dump.snapshot,
            "retrieved_at": "awaiting capture", "source_type": "community_command_corpus",
            "provenance_type": "human_authored", "source_locator": item.name, "sha256": item.sha256,
            "format": "text", "text_field": "Body", "context_field": "", "sample": "",
            "captured_content": "", "decision": "selected", "analysis": "Pinned Stack Overflow Posts snapshot",
            "confidence": "not_applicable", "rationale": "Check answer-specific attribution and license at capture",
        }


def _download(directory: int, item: PostsFile) -> None:
    if item.name == "Posts.xml":
        raise IntegrityError(f"Stage the official Posts.xml at stackoverflow/{item.sha256} under dataset home")
    temporary = f".download-{uuid4().hex}"
    checksum = sha256()
    size = 0
    descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=directory)
    try:
        with os.fdopen(descriptor, "wb") as stream, httpx2.stream(
            "GET", item.url, timeout=60, follow_redirects=False, trust_env=False
        ) as response:
            if response.status_code != 200:
                raise IntegrityError(f"Posts download failed: HTTP {response.status_code}")
            for block in response.iter_raw(chunk_size=1024 * 1024):
                size += len(block)
                if size > item.size:
                    raise IntegrityError("Posts download exceeds declared size")
                checksum.update(block)
                stream.write(block)
        if size != item.size or checksum.hexdigest() != item.sha256:
            raise IntegrityError("Posts download differs from its pin")
        try:
            os.link(temporary, item.sha256, src_dir_fd=directory, dst_dir_fd=directory)
        except FileExistsError:
            pass  # The winning file is verified on the same descriptor used for reading.
    finally:
        os.unlink(temporary, dir_fd=directory)


def _posts(stream: BinaryIO, name: str) -> Iterator[dict[str, str]]:
    if name != "Posts.xml":
        with parquet.ParquetFile(stream) as reader:
            # pyarrow-stubs leaves the element types of columns and row_groups unspecified.
            for batch in reader.iter_batches(batch_size=4096, columns=_COLUMNS):  # pyright: ignore[reportUnknownMemberType]
                for post in batch.to_pylist():
                    if str(post["PostTypeId"]) in {"2", "Answer"}:
                        yield {
                            key: value.decode() if isinstance(value, bytes) else str(value)
                            for key in _COLUMNS if (value := post[key]) is not None
                        }
        return
    events = ElementTree.iterparse(stream, events=("start", "end"))
    _, root = next(events)
    if root.tag != "posts":
        raise IntegrityError("Expected Stack Overflow Posts.xml")
    for event, node in events:
        if event == "end" and node.tag == "row":
            if node.attrib["PostTypeId"] == "2":
                yield node.attrib
            root.clear()


def capture_answers(
    dump: AnswerDump, run: RepositoryRun, limit: int, counts: Counter[str]
) -> Iterator[tuple[Answer, dict[str, JsonValue]]]:
    # Cheap preselection on the rendered HTML; the pinned ETL determines the exact spans.
    code = re.compile(r"(?:<code(?:\s[^>]*)?>|\n)[ \t]*(?:\$[ \t]+)?(?:"
                      + "|".join(dump.parser.utilities) + r")[ \t]+")
    seen: set[int] = set()
    captured_at = datetime.now(UTC).isoformat()
    with open_directory(run.dataset_home / "stackoverflow", create=True) as directory:
        for item in dump.files:
            try:
                os.stat(item.sha256, dir_fd=directory, follow_symlinks=False)
            except FileNotFoundError:
                _download(directory, item)
            with open_regular_file(directory, item.sha256) as stream:
                checksum = sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    checksum.update(block)
                if stream.tell() != item.size or checksum.hexdigest() != item.sha256:
                    raise IntegrityError(f"Stack Overflow snapshot pin mismatch: {item.name}")
                stream.seek(0)
                for post in _posts(stream, item.name):
                    counts["answers"] += 1
                    if int(post["Score"]) < dump.minimum_score:
                        counts["below_score"] += 1
                        continue
                    body = post["Body"]
                    if "<code" not in body or not code.search(body):
                        counts["outside_scope"] += 1
                        continue
                    if (post.get("ContentLicense") not in _LICENSES or int(post.get("OwnerUserId", "0")) <= 0
                            or int(post.get("ParentId", "0")) <= 0):
                        counts["missing_credit"] += 1
                        continue
                    payload = body.encode()
                    decoded = unescape(body)
                    if len(payload) > limit or any(p.search(decoded) or p.search(body) for p in SECRET_PATTERNS):
                        counts["withheld"] += 1
                        continue
                    answer = Answer.model_validate({
                        "answer_id": post["Id"], "question_id": post["ParentId"], "owner_id": post["OwnerUserId"],
                        "score": post["Score"], "content_license": post["ContentLicense"], "file_sha256": item.sha256,
                    })
                    if answer.answer_id in seen:
                        raise IntegrityError("Repeated answer ID in pinned Stack Overflow snapshot")
                    seen.add(answer.answer_id)
                    body_digest = sha256(payload).hexdigest()
                    run.write_evidence(f"answers/{body_digest}", payload)
                    counts["captured"] += 1
                    yield answer, {
                        "source_id": answer.source_id, "source_url": answer.url, "license": answer.content_license,
                        "license_url": answer.license_url, "attribution": answer.attribution, "revision": dump.snapshot,
                        "retrieved_at": captured_at, "source_type": "community_command_corpus",
                        "provenance_type": "human_authored", "source_locator": f"{item.name}#Id={answer.answer_id}",
                        "sha256": body_digest, "format": "text", "text_field": "Body", "context_field": "", "content": body,
                    }
