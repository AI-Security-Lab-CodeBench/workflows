"""Pinned Stack Overflow Posts files and bounded public API updates. Never fetch post URLs."""

import os
import re
import time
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
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from scripts.dataset_schema import SECRET_PATTERNS

from .models import Digest
from .repository_branch_config import AnswerDump, PostsFile, PublicAnswers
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
    api_page: int | None = Field(default=None, ge=1, le=25, exclude_if=lambda value: value is None)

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
    entries = [(item.name, item.url, item.sha256, dump.snapshot) for item in dump.files]
    if window := dump.public_answers:
        entries.append(("public-answers", window.url, "", f"{window.start}/{window.end_exclusive}"))
    for name, url, checksum, revision in entries:
        yield {
            "source_id": f"{dump.origin_id}-{checksum or name}", "source_url": url,
            "license": "per-post ContentLicense", "license_url": "https://stackoverflow.com/help/licensing",
            "attribution": "Stack Overflow contributors", "revision": revision,
            "retrieved_at": "awaiting capture", "source_type": "community_command_corpus",
            "provenance_type": "human_authored", "source_locator": name, "sha256": checksum,
            "format": "text", "text_field": "Body", "context_field": "", "sample": "",
            "captured_content": "", "decision": "selected", "analysis": "Stack Overflow answer source",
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


class _Owner(BaseModel):
    user_id: int | None = None


class _PublicPost(BaseModel):
    model_config = ConfigDict(strict=True)
    answer_id: int
    question_id: int
    last_activity_date: int
    score: int
    content_license: str = ""
    owner: _Owner | None = None
    body: str


class _Page(BaseModel):
    model_config = ConfigDict(strict=True)
    items: list[_PublicPost] = Field(max_length=100)
    has_more: bool
    quota_remaining: int = Field(ge=0)
    backoff: int = Field(default=0, ge=0)


def _fetch_page(url: str) -> bytes:
    data = bytearray()
    with httpx2.stream("GET", url, timeout=30, follow_redirects=False, trust_env=False) as response:
        if response.status_code != 200:
            raise IntegrityError(f"Public answers failed: HTTP {response.status_code}")
        for chunk in response.iter_bytes(chunk_size=65536):
            data.extend(chunk)
            if len(data) > 8 * 1024 * 1024:
                raise IntegrityError("Oversized public answer page")
    return bytes(data)


def _public_posts(
    window: PublicAnswers, pages: list[str], updated: set[int],
) -> Iterator[tuple[dict[str, str], str, str, int]]:
    if window.end_exclusive > datetime.now(UTC).date():
        raise IntegrityError("Public answer window must be closed before capture")
    for number in range(1, window.maximum_pages + 1):
        body = _fetch_page(f"{window.url}&page={number}")
        page = _Page.model_validate_json(body)
        checksum = sha256(body).hexdigest()
        pages.append(checksum)
        for item in page.items:
            activity = datetime.fromtimestamp(item.last_activity_date, UTC).date()
            if not window.start <= activity < window.end_exclusive or item.answer_id in updated:
                raise IntegrityError("Duplicate or out-of-window public answer; refresh the window")
            updated.add(item.answer_id)
            yield {
                "Id": str(item.answer_id), "ParentId": str(item.question_id), "Score": str(item.score),
                "OwnerUserId": str((item.owner and item.owner.user_id) or 0),
                "ContentLicense": item.content_license, "Body": item.body,
            }, f"public-answers?page={number}", checksum, number
        if not page.has_more:
            return
        if not page.quota_remaining or number == window.maximum_pages or page.backoff > 60:
            raise IntegrityError("Incomplete public answer window: quota, backoff or page limit reached")
        time.sleep(max(1, page.backoff))


def _answer_rows(
    dump: AnswerDump, run: RepositoryRun, counts: Counter[str], pages: list[str],
) -> Iterator[tuple[dict[str, str], str, str, int | None]]:
    # An edited answer supersedes its older body even if it is now excluded.
    updated: set[int] = set()
    if dump.public_answers:
        yield from _public_posts(dump.public_answers, pages, updated)
        counts["public_answers"] = len(updated)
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
                    if updated and int(post["Id"]) in updated:
                        counts["superseded"] += 1
                        continue
                    yield post, item.name, item.sha256, None


def capture_answers(
    dump: AnswerDump, run: RepositoryRun, limit: int, counts: Counter[str], pages: list[str],
) -> Iterator[tuple[Answer, dict[str, JsonValue]]]:
    # Cheap preselection on the rendered HTML; the pinned ETL determines the exact spans.
    code = re.compile(r"(?:<code(?:\s[^>]*)?>|\n)[ \t]*(?:\$[ \t]+)?(?:"
                      + "|".join(dump.parser.utilities) + r")[ \t]+")
    seen: set[int] = set()
    captured_at = datetime.now(UTC).isoformat()
    for post, name, checksum, page in _answer_rows(dump, run, counts, pages):
        counts["answers"] += 1
        if int(post["Score"]) < dump.minimum_score:
            counts["below_score"] += 1
            continue
        body = post["Body"]
        if "<code" not in body or not code.search(body):
            counts["outside_scope"] += 1
            continue
        if (post.get("ContentLicense") not in _LICENSES or int(post.get("OwnerUserId") or "0") <= 0
                or int(post.get("ParentId") or "0") <= 0):
            counts["missing_credit"] += 1
            continue
        payload = body.encode()
        decoded = unescape(body)
        if len(payload) > limit or any(p.search(decoded) or p.search(body) for p in SECRET_PATTERNS):
            counts["withheld"] += 1
            continue
        answer = Answer.model_validate({
            "answer_id": post["Id"], "question_id": post["ParentId"], "owner_id": post["OwnerUserId"],
            "score": post["Score"], "content_license": post["ContentLicense"], "file_sha256": checksum,
            "api_page": page,
        })
        if answer.answer_id in seen:
            raise IntegrityError("Repeated answer ID in pinned Stack Overflow snapshot")
        seen.add(answer.answer_id)
        body_digest = sha256(payload).hexdigest()
        run.write_evidence(f"answers/{body_digest}", payload)
        counts["captured"] += 1
        yield answer, {
            "source_id": answer.source_id, "source_url": answer.url, "license": answer.content_license,
            "license_url": answer.license_url, "attribution": answer.attribution,
            "revision": checksum if page else dump.snapshot, "retrieved_at": captured_at,
            "source_type": "community_command_corpus", "provenance_type": "human_authored",
            "source_locator": f"{name}#Id={answer.answer_id}",
            "sha256": body_digest, "format": "text", "text_field": "Body", "context_field": "", "content": body,
        }
