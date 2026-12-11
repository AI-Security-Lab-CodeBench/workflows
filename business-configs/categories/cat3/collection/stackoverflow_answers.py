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
_PROSE = re.compile(r"\s(?:this|the|your|and|instead|would|should|will)\s", re.IGNORECASE)


def transform(rows: Sequence[SourceRow], context: TransformContext) -> Iterator[CanonicalSourceRow]:
    utilities = context.options["utilities"]
    assert isinstance(utilities, list)
    for row in rows:
        body = row.value
        assert isinstance(body, str)
        for match in _CODE.finditer(body):
            block = match[1]
            lines = block.splitlines(keepends=True)
            console = any(_PROMPT.match(line) for line in lines)
            before = body[:match.start()]
            inline = not _BLOCK.search(before)
            paragraphs = _PARAGRAPH.findall(before[-2000:])
            description = unescape(re.sub(r"<[^>]*>", "", paragraphs[-1])) if paragraphs else ""
            if inline:
                # Inline mentions often name an operation or flag without showing a complete invocation.
                left, right = before.rfind("<p>"), body.find("</p>", match.end())
                if left > before.rfind("</p>") and right != -1:
                    description = unescape(re.sub(r"<[^>]*>", "", body[left:right]))
            offset = match.start(1)
            continued = False
            for line in lines:
                prompt = _PROMPT.match(line)
                raw = line[prompt.end() if prompt else 0:].strip()
                start = offset + line.find(raw)
                offset += len(line)
                previous, continued = continued, raw.endswith(("\\", "|", "&"))
                if previous or continued or (console and not prompt) or not raw or len(raw) > 1024:
                    continue
                command = unescape(raw).strip()
                if not command or _UNSUPPORTED.search(command) or _SECRET.search(command) or _PROSE.search(command):
                    continue
                if command.split(maxsplit=1)[0] not in utilities:
                    continue
                try:
                    words = shlex.split(command)
                except ValueError:
                    continue
                if len(words) < 2 or not re.fullmatch(r"[-a-zA-Z0-9_][-\w.:/=]*", words[1]):
                    continue
                if inline and not any(word and not word.startswith("-") for word in words[2:]):
                    continue
                yield CanonicalSourceRow(
                    command=command,
                    context=" ".join(description.split())[:300],
                    source_position=f"document; characters {start}:{start + len(raw)}",
                    transformations=[
                        "Stack Overflow inline code" if inline else "Stack Overflow code block",
                        *(["HTML entity decoding"] if raw != command else []),
                    ],
                )
