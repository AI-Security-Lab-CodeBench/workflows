"""Extract standalone, literal CLI examples from selected publisher reference pages."""

import re
from collections.abc import Iterator, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from codebench_pipeline.source_transform_contract import CanonicalSourceRow, SourceRow, TransformContext


class Options(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    utilities: tuple[str, ...] = Field(min_length=1)
    markup: Literal["markdown", "rst"]
    context_characters: int = Field(ge=0, le=1000)


_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})[ \t]*([^ \t`~]*)[ \t]*$")
_DIRECTIVE = re.compile(r"^( *)\.\. (?:code-block|code):: (?:shell|bash|sh|console)\s*$")
_WORD = r"""(?:[A-Za-z0-9_./:=,@%+-]+|'[A-Za-z0-9_./:=,@%+ -]+'|"[A-Za-z0-9_./:=,@%+ -]+")"""
_COMMAND = re.compile(rf"([A-Za-z0-9_-]+)(?:[ \t]+{_WORD})+")


def _blocks(text: str, markup: str) -> Iterator[tuple[int, str]]:
    offset = 0
    start = 0
    delimiter = ""
    language = ""
    indent: int | None = None
    in_comment = False
    for raw in text.splitlines(keepends=True):
        line = raw.rstrip("\r\n")
        if markup == "rst":
            if indent is not None and line.strip() and len(line) - len(line.lstrip(" ")) <= indent:
                yield start, text[start:offset]
                indent = None
            if indent is None and (directive := _DIRECTIVE.fullmatch(line)):
                indent = len(directive[1])
                start = offset + len(raw)
        elif not delimiter and (in_comment or "<!--" in line or "{/*" in line):
            in_comment = "-->" not in line and "*/}" not in line
        elif fence := _FENCE.fullmatch(line):
            if not delimiter:
                delimiter, language, start = fence[1], fence[2], offset + len(raw)
            elif fence[1][0] == delimiter[0] and len(fence[1]) >= len(delimiter) and not fence[2]:
                if language in {"", "bash", "sh", "shell", "console", "shell-session"}:
                    yield start, text[start:offset]
                delimiter = ""
        offset += len(raw)
    if indent is not None:
        yield start, text[start:]


def transform(rows: Sequence[SourceRow], context: TransformContext) -> Iterator[CanonicalSourceRow]:
    options = Options.model_validate(context.options)
    for row in rows:
        if not isinstance(row.value, str):
            raise ValueError("Reference examples require a text document")
        text = row.value
        for offset, block in _blocks(text, options.markup):
            # Do not extract individual lines from a compound script or multiline literal.
            if any(mark in block for mark in ("<<", "\\\n", "\\\r\n", "$(", "`")):
                continue
            lines = block.splitlines(keepends=True)
            prompted = any(line.lstrip().startswith("$ ") for line in lines)
            if prompted and any(
                line.lstrip().startswith("$ ") and not _COMMAND.fullmatch(line.strip().removeprefix("$ "))
                for line in lines
            ):
                continue
            if not prompted and any(
                line.strip() and not line.lstrip().startswith(("#", ":"))
                and not _COMMAND.fullmatch(line.strip())
                for line in lines
            ):
                continue
            for raw in lines:
                literal = raw.rstrip("\r\n").lstrip(" \t").removeprefix("$ ").rstrip(" \t")
                match = _COMMAND.fullmatch(literal)
                if match and match[1] in options.utilities and (not prompted or raw.lstrip().startswith("$ ")):
                    start = offset + raw.index(literal)
                    end = start + len(literal)
                    yield CanonicalSourceRow(
                        command=text[start:end],
                        context=text[max(start - options.context_characters, 0):end + options.context_characters],
                        source_position=f"{row.position}; characters {start}:{end}",
                        transformations=["selected a literal command from a reference example block"],
                    )
                offset += len(raw)
