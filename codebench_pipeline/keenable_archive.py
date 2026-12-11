"""Read attributed examples from the independently published Stack Overflow Documentation archive."""

from dataclasses import dataclass
from html.parser import HTMLParser
from re import compile, finditer, fullmatch
from typing import Final, Literal

from pydantic import Field

from .keenable_inspection import Inspection, ShellSpan
from .keenable_policy import Digest, Record, digest
from .keenable_transport import Request, request_direct

ARCHIVE_SITE: Final = "riptutorial.com"
_URL = compile(r"https://riptutorial\.com/[a-z0-9-]+/example/([1-9][0-9]*)/[a-z0-9-]+/?")
_ORIGINAL: Final = "https://archive.org/details/documentation-dump.7z"
_LICENSE: Final = "https://creativecommons.org/licenses/by-sa/3.0/"


def contributor_url(url: str) -> str | None:
    match = _URL.fullmatch(url)
    return f"https://{ARCHIVE_SITE}/contributor?exampleId={match[1]}" if match else None


class ArchiveAttribution(Record):
    contributors: str
    original: Literal["https://archive.org/details/documentation-dump.7z"] = _ORIGINAL
    license_url: Literal["https://creativecommons.org/licenses/by-sa/3.0/"] = _LICENSE
    page_sha256: Digest
    block_byte_start: int = Field(ge=0)


@dataclass(frozen=True, slots=True)
class ArchiveBlock:
    text: str
    context: str
    attribution: ArchiveAttribution

    def spans(self, inspection: Inspection, operations: tuple[str, ...]) -> tuple[ShellSpan, ...]:
        spans: list[ShellSpan] = []
        offset = 0
        continued = False
        lines = self.text.encode().splitlines(keepends=True)
        console = any(line.lstrip().startswith(b"$ ") for line in lines)
        for line in lines:
            raw = line.strip()
            command = raw.removeprefix(b"$ ")
            start = offset + line.find(command)
            offset += len(line)
            continuation, continued = continued, command.endswith(b"\\")
            if continuation or continued or len(command) > 256 or (console and raw == command):
                continue
            literal = command.decode()
            boundaries = (word.end() for word in finditer(r"\S+", literal))
            lengths = [end for end in boundaries if literal[:end] in operations or inspection.command.fullmatch(literal[:end])]
            if not lengths:
                continue
            # Do not extract a prefix out of a longer command, pipeline or redirection.
            suffix = literal[lengths[-1]:]
            if suffix and not fullmatch(r"(?:[ \t]+(?:[-a-zA-Z0-9_=:.,/]+|'[-\w=:.,/ ]+'|\"[-\w=:.,/ ]+\"))+", suffix):
                continue
            spans.append(ShellSpan(start, start + len(command), self.context))
        return tuple(spans)


class _ExamplePage(HTMLParser):
    def __init__(self, text: str) -> None:
        super().__init__()
        self.text = text
        self.line_starts = [0]
        for line in text.split("\n")[:-1]:
            self.line_starts.append(self.line_starts[-1] + len(line) + 1)
        self.article = False
        self.example = False
        self.pre = False
        self.paragraph: list[str] | None = None
        self.context = ""
        self.code_start: int | None = None
        self.blocks: list[tuple[int, str, str]] = []
        self.footer_depth = 0
        self.notice_links: set[str] = set()

    def source_offset(self) -> int:
        line, column = self.getpos()
        return self.line_starts[line - 1] + column

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "div":
            classes = (attributes.get("class") or "").split()
            self.article = "body-article" in classes
            self.example = False
            self.code_start = None
            if self.footer_depth or "site-footer-copyright" in classes:
                self.footer_depth += 1
        if tag == "a" and self.footer_depth:
            self.notice_links.add(attributes.get("href") or "")
        if not self.article:
            return
        if tag == "h2":
            self.example = attributes.get("id") == "example"
        if not self.example:
            return
        if tag in {"form", "script", "style", "iframe", "template"}:
            self.example = False
        elif tag == "p":
            self.paragraph = []
        elif tag == "pre":
            self.pre = True
        elif tag == "code" and (self.pre or self.paragraph is not None):
            self.code_start = self.source_offset() + len(self.get_starttag_text() or "")

    def handle_data(self, data: str) -> None:
        if self.example and self.paragraph is not None:
            self.paragraph.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "div" and self.footer_depth:
            self.footer_depth -= 1
        if tag == "div" and self.article:
            self.article = self.example = False
        if not self.example:
            return
        if tag == "code" and self.code_start is not None:
            text = self.text[self.code_start:self.source_offset()]
            if text and "<" not in text and len(text) <= 16_000:
                self.blocks.append((self.code_start, text, self.context))
            self.code_start = None
        elif tag == "p" and self.paragraph is not None:
            self.context = " ".join("".join(self.paragraph).split())[:500]
            self.paragraph = None
        elif tag == "pre":
            self.pre = False


def fetch_archive_example(url: str) -> tuple[ArchiveBlock, ...] | None:
    """Fetch only a discovered archive example. Withhold pages without their specific credit and license."""
    credits = contributor_url(url)
    if credits is None:
        raise ValueError("Not a Stack Overflow Documentation archive example")
    response = request_direct(Request(url, "text/html"))
    text = response.body.decode("utf-8")
    page = _ExamplePage(text)
    page.feed(text)
    page.close()
    if not {_ORIGINAL, _LICENSE, credits.removeprefix(f"https://{ARCHIVE_SITE}")} <= page.notice_links:
        return None
    sha = digest(response.body)
    return tuple(
        ArchiveBlock(block, context, ArchiveAttribution(
            contributors=credits, page_sha256=sha, block_byte_start=len(text[:start].encode())
        ))
        for start, block, context in page.blocks
    )
