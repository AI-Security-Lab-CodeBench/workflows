"""Extract command lines from rendered code in an inert Stack Overflow answer."""

import re
import shlex
from collections.abc import Iterator, Sequence
from html import unescape

from codebench_pipeline.source_transform_contract import CanonicalSourceRow, SourceRow, TransformContext

_CODE = re.compile(r"<code(?:\s[^>]*)?>([^<]+)</code>", re.IGNORECASE)
_PARAGRAPH = re.compile(r"<p(?:\s[^>]*)?>(.*?)</p>", re.DOTALL)
_PROMPT = re.compile(r"^[ \t]*\$[ \t]+")
_UNSUPPORTED = re.compile(r"[<>`|;&\x00]|\$\(|\.\.\.|…|\{\{|\\$|(?:^|\s)#")
_SECRET = re.compile(r"(?i)(?:--?(?:password|token|secret|access-key)(?:=|\s)|://[^\s/]+@)")
_BLOCK = re.compile(r"<pre(?:\s[^>]*)?>\s*$", re.IGNORECASE)
_PROSE = re.compile(r"\s(?:this|the|your|and|or|instead|would|should|will)\s", re.IGNORECASE)
_PLACEHOLDER = re.compile(r"(?:^|[\s=/])(?:\[[A-Za-z][\w ./-]*\]|\{[A-Za-z][\w ./-]*\})")
_CONTINUATION = re.compile(r"(?<=[ \t])\\\r?\n(?=[ \t]+\S)")


def _lines(block: str) -> Iterator[tuple[int, str]]:
    """Keep offsets in rendered HTML, including the complete physical continuation lines."""
    offset = 0
    for boundary in re.finditer(r"\r?\n", block):
        if boundary.start() and _CONTINUATION.match(block, boundary.start() - 1):
            continue
        yield offset, block[offset:boundary.start()]
        offset = boundary.end()
    if offset < len(block):
        yield offset, block[offset:]


def transform(rows: Sequence[SourceRow], context: TransformContext) -> Iterator[CanonicalSourceRow]:
    utilities = context.options["utilities"]
    assert isinstance(utilities, list)
    for row in rows:
        body = row.value
        assert isinstance(body, str)
        for match in _CODE.finditer(body):
            block = match[1]
            console = any(_PROMPT.match(line) for line in block.splitlines())
            before = body[:match.start()]
            inline = not _BLOCK.search(before)
            paragraphs = _PARAGRAPH.findall(before[-2000:])
            description = unescape(re.sub(r"<[^>]*>", "", paragraphs[-1])) if paragraphs else ""
            if inline:
                # Inline mentions often name an operation or flag without showing a complete invocation.
                left, right = before.rfind("<p>"), body.find("</p>", match.end())
                if left > before.rfind("</p>") and right != -1:
                    description = unescape(re.sub(r"<[^>]*>", "", body[left:right]))
            continued = False
            for offset, line in _lines(block):
                prompt = _PROMPT.match(line)
                raw = line[prompt.end() if prompt else 0:].strip()
                start = match.start(1) + offset + line.find(raw)
                previous, continued = continued, raw.endswith(("\\", "|", "&", "&amp;"))
                if previous or continued or (console and not prompt) or not raw or len(raw) > 1024:
                    continue
                joined = _CONTINUATION.sub("", raw)
                command = unescape(joined).strip()
                # HTML whitespace such as &nbsp; is not a shell token separator.
                if any(c.isspace() and c not in " \t" for c in command):
                    continue
                if not command or _UNSUPPORTED.search(command) or _SECRET.search(command) or _PROSE.search(command):
                    continue
                if command.split(maxsplit=1)[0] not in utilities or _PLACEHOLDER.search(command):
                    continue
                try:
                    words = shlex.split(command)
                except ValueError:
                    continue
                if len(words) < 2 or words[0] not in utilities or not re.fullmatch(r"[-a-zA-Z0-9_][-\w.:/=]*", words[1]):
                    continue
                if inline and not any(word and not word.startswith("-") for word in words[2:]):
                    continue
                yield CanonicalSourceRow(
                    command=command,
                    context=" ".join(description.split())[:300],
                    source_position=f"document; characters {start}:{start + len(raw)}",
                    transformations=[
                        "Stack Overflow inline code" if inline else "Stack Overflow code block",
                        *(["Shell line continuation"] if raw != joined else []),
                        *(["HTML entity decoding"] if joined != command else []),
                    ],
                )
