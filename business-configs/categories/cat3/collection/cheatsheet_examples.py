import re
import shlex
from collections.abc import Iterator, Sequence
from pathlib import Path
from urllib.parse import unquote, urlsplit

from pydantic import TypeAdapter
from yaml import BaseLoader, MappingNode, YAMLError

from codebench_pipeline.source_transform_contract import CanonicalSourceRow, SourceRow, TransformContext

_TEXT = TypeAdapter(str)
_FENCE = re.compile(r"(?P<mark>`{3,}|~{3,})(?P<info>.*)")
_LIST_EXAMPLE = re.compile(r"[-*][ \t]+[^:\n]+:[ \t]+")
_USAGE = re.compile(r"\[[^\]\n]+\]|(?:is|are|can|will|means|lists|displays|shows|exit codes)\b", re.I)
_PROMPT = re.compile(r"\$[ \t]+")
_SHELL_LANGUAGES = frozenset({"bash", "sh", "shell", "zsh"})
# A few upstream sheet names describe a topic rather than name its executable.
_TOPIC_PROGRAMS = {"maven": ("mvn", "mvnw"), "systemd": ("systemctl", "systemd-analyze")}


def _front_matter_end(lines: list[str]) -> int:
    if not lines or lines[0].lstrip("\ufeff").strip() != "---":
        return 0
    for index, line in enumerate(lines[1:], 1):
        if line.rstrip("\r\n \t") not in {"---", "..."}:
            continue
        try:
            node = BaseLoader("".join(lines[1:index])).get_single_node()
        except (YAMLError, RecursionError):
            return 0
        return index + 1 if isinstance(node, MappingNode) and node.value else 0
    return 0


def _words(line: str) -> list[str]:
    lexer = shlex.shlex(line, posix=False, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        return list(lexer)
    except ValueError:
        return []


def _topic_invocation(words: list[str], programs: frozenset[str]) -> bool:
    at_program = True
    for index, word in enumerate(words):
        if word in {"|", "|&", "||", "&&", ";"}:
            at_program = True
            continue
        if at_program and word.rsplit("/", 1)[-1] in programs and not _USAGE.match(" ".join(words[index + 1:])):
            return True
        if at_program and word in {"sudo", "env", "command", "exec", "time"}:
            continue
        at_program = False
    return False


def _heredoc_delimiters(words: list[str]) -> Iterator[tuple[str, bool]]:
    arithmetic = 0
    for token, following in zip(words, words[1:]):
        if token == "((":
            arithmetic += 1
        elif token == "))":
            arithmetic = max(arithmetic - 1, 0)
        elif token == "<<" and not arithmetic:
            yield following.removeprefix("-").strip("'\""), following.startswith("-")


def transform(rows: Sequence[SourceRow], context: TransformContext) -> Iterator[CanonicalSourceRow]:
    radius = TypeAdapter(int).validate_python(context.options.get("context_characters", 100), strict=True)
    topic = unquote(Path(urlsplit(context.source_url).path).name)
    programs = frozenset((topic, *_TOPIC_PROGRAMS.get(topic, ())))
    for row in rows:
        text = _TEXT.validate_python(row.value, strict=True)
        lines = text.splitlines(keepends=True)
        offsets = [0]
        for line in lines:
            offsets.append(offsets[-1] + len(line))
        index = _front_matter_end(lines)
        body_start = offsets[index]
        fence = ""
        language = ""
        while index < len(lines):
            line = lines[index]
            start = offsets[index] + len(line) - len(line.lstrip(" \t"))
            literal = line.strip()
            index += 1
            if marker := _FENCE.fullmatch(literal):
                mark = marker["mark"]
                info = marker["info"].lower().split(maxsplit=1)
                if not fence:
                    fence = mark
                    language = info[0] if info else ""
                elif mark.startswith(fence) and not info:
                    fence = ""
                    language = ""
                continue
            if not literal or literal.startswith("#"):
                continue
            prompt = _PROMPT.match(literal)
            if fence and language not in _SHELL_LANGUAGES and not (
                prompt and language in {"", "console", "shell-session"}
            ):
                continue
            if prompt:
                start += prompt.end()
                literal = literal[prompt.end():]
            elif description := _LIST_EXAMPLE.match(literal):
                start += description.end()
                literal = literal[description.end():]
            if not literal or literal in {"---", "..."} or literal.endswith(":"):
                continue
            end = offsets[index - 1] + len(line.rstrip("\r\n"))
            last_line = line.rstrip("\r\n")
            continued = (len(last_line) - len(last_line.rstrip("\\"))) % 2 == 1
            while continued and index < len(lines) and not _FENCE.fullmatch(lines[index].strip()):
                last_line = lines[index].rstrip("\r\n")
                end = offsets[index] + len(last_line)
                index += 1
                continued = (len(last_line) - len(last_line.rstrip("\\"))) % 2 == 1
            command = text[start:end]
            words = _words(command)
            if continued:
                continue
            for delimiter, trim_tabs in _heredoc_delimiters(words):
                found = False
                while index < len(lines) and not _FENCE.fullmatch(lines[index].strip()):
                    last_line = lines[index].rstrip("\r\n")
                    end = offsets[index] + len(last_line)
                    index += 1
                    if (last_line.lstrip("\t") if trim_tabs else last_line) == delimiter:
                        found = True
                        break
                if not found:
                    break
            else:
                if prompt or language in _SHELL_LANGUAGES or _topic_invocation(words, programs):
                    yield CanonicalSourceRow(
                        command=text[start:end],
                        context=text[max(body_start, start - radius):end + radius],
                        source_position=f"{row.position}; characters {start}:{end}",
                        transformations=["selected a shell example within the cheatsheet"],
                    )
