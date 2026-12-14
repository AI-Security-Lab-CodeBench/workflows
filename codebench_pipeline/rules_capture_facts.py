import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from shutil import which
from subprocess import DEVNULL, PIPE, TimeoutExpired, run
from typing import Final, Literal, Self

from pydantic import Field, model_validator

from codebench_pipeline.command_similarity import ComparisonCommand
from codebench_pipeline.rules_contracts import Diagnostic, EvaluationError, EvaluationInput, Gold
from codebench_pipeline.typed_config import ConfigArtifact


class NativeNode(ConfigArtifact):
    id: int
    parent: int
    kind: str
    operator: str = ""
    start: int
    end: int


class TaggedWord(ConfigArtifact):
    tag: str
    public_body: str = ""
    modified: bool = False


class NativeWord(ConfigArtifact):
    start: int
    end: int
    raw: str
    value: str
    static: bool
    public_token: str | None = Field(default=None, exclude_if=lambda value: value is None)
    lexical_class: str | None = Field(default=None, exclude_if=lambda value: value is None)
    separated_fields: dict[str, tuple[str, ...]] | None = Field(default=None, exclude_if=lambda value: value is None)
    tagged: TaggedWord | None = Field(default=None, exclude_if=lambda value: value is None)
    path_layout: Literal["absolute_path", "authority_path"] | None = Field(default=None, exclude_if=lambda value: value is None)
    public_path_tail: str | None = Field(default=None, exclude_if=lambda value: value is None)


class NativeCall(ConfigArtifact):
    start: int
    end: int
    words: tuple[NativeWord, ...]


class PipelineCallFacts(ConfigArtifact):
    http_response_body_stdout: bool
    shell_source_stdin: bool


class PipelineFacts(ConfigArtifact):
    direct: bool
    left: PipelineCallFacts
    right: PipelineCallFacts


class NativeAnalysis(ConfigArtifact):
    eligible: bool
    reasons: tuple[str, ...]
    nodes: tuple[NativeNode, ...]
    calls: tuple[NativeCall, ...]
    pipeline: PipelineFacts | None = None


class AnalysisRow(ConfigArtifact):
    id: str
    analysis: NativeAnalysis | None = None
    error: Diagnostic | None = None

    @property
    def parser_rejected(self) -> bool:
        return self.error is not None and self.error.code == "invalid_command" and self.error.phase == "analyze"

    @model_validator(mode="after")
    def one_outcome(self) -> Self:
        if (self.analysis is None) == (self.error is None):
            raise ValueError("Expected one analysis outcome")
        return self


class AnalysisBatch(ConfigArtifact):
    runtime_version: str
    results: tuple[AnalysisRow, ...]


@dataclass(frozen=True, slots=True)
class Operation:
    documentation: str
    selectors: frozenset[str] = frozenset()
    filename_operands: bool = False


OPERATIONS: Final = {
    "awk": Operation("POSIX awk", frozenset({"-F", "-v", "-f"}), True),
    "cat": Operation("GNU coreutils cat", frozenset({"-n", "-b", "--number", "--number-nonblank"}), True),
    "date": Operation("GNU coreutils date", frozenset({"-u", "--utc", "--universal"})),
    "head": Operation("GNU coreutils head", frozenset({"-q", "--quiet", "--silent", "-v", "--verbose"}), True),
    "ls": Operation("GNU coreutils ls", frozenset({"-l", "-a", "-d", "-h", "-la", "-al", "--all"}), True),
    "pwd": Operation("GNU coreutils pwd", frozenset({"-L", "-P", "--logical", "--physical"})),
    "stat": Operation("GNU coreutils stat", frozenset({"-L", "--dereference", "-f", "--file-system"}), True),
    "wc": Operation("GNU coreutils wc", frozenset({"-c", "-l", "-m", "-w", "--bytes", "--lines"}), True),
}
_POSIX_PROGRAMS: Final = frozenset("""
    alias ar asa at basename bc bg break c99 cal cat cd cflow chgrp chmod chown cksum cmp comm command
    compress continue cp crontab csplit ctags cut date dd df diff dirname du echo ed env ex exec exit
    expand export expr false fc fg file find fold fuser gencat getconf getopts grep hash head iconv id
    ipcrm ipcs jobs join kill lex link ln locale localedef logger logname lp ls m4 mailx make man mesg
    mkdir mkfifo more mv newgrp nice nl nohup od paste patch pathchk pax pr printf ps pwd read readonly
    renice rm rmdir sed sh sleep sort split strings strip stty tabs tail talk tee test time touch tput
    tr trap true tsort tty type ulimit umask unalias uname uncompress unexpand uniq unlink unset
    uudecode uuencode vi wait wc what who write xargs yacc zcat awk
""".split())
_GNU_PROGRAMS: Final = frozenset("""
    base32 base64 basenc b2sum chcon chroot dir dircolors factor fmt groups install join md5sum
    mktemp nproc numfmt pinky printenv ptx readlink realpath seq sha1sum sha224sum sha256sum sha384sum
    sha512sum shred shuf stat stdbuf sum tac timeout truncate users vdir whoami yes
""".split())
_LINUX_PROGRAMS: Final = frozenset("""
    blkid column dmesg fallocate flock free getent hexdump hostname ip journalctl lsblk lscpu lsns
    mount namei nsenter partx pgrep pidof pkill prlimit ps pstree readprofile rev runuser setarch
    setpriv setsid ss su swapon switch_root systemctl taskset unshare uptime vmstat wall whereis
""".split())
PUBLIC_PROGRAMS: Final = {**dict.fromkeys(_POSIX_PROGRAMS, "POSIX utility"),
                          **dict.fromkeys(_GNU_PROGRAMS, "GNU coreutils"),
                          **dict.fromkeys(_LINUX_PROGRAMS, "Linux command"),
                          **{name: op.documentation.rsplit(" ", 1)[0] for name, op in OPERATIONS.items()}}
_RENAME: Final = ("codebench-probe-notes.txt", "codebench-probe-record.csv")
_ORDINARY_FILENAME = re.compile(r"(?P<prefix>(?:\./)*)(?P<name>\w[\w. -]*)")
_CODECS: Final = frozenset({"base32", "base64"})
# zrok v1.0.0's public version subcommand takes no arguments and only prints local build information.
_VERSION_FORMS: Final = frozenset({("zrok", "version")})
_CODEC_SELECTORS: Final = frozenset({"-d", "--decode", "-i", "--ignore-garbage"})
DECIMAL_ROLE: Final = "@decimal"
_LITERAL_SHAPE_ROLES: Final = frozenset({"program", "selector", "option_boundary", "filename", "stdin", "numeric"})


class ArgumentRole(ConfigArtifact):
    role: Literal[
        "program", "selector", "option_boundary", "stdin", "filename", "value", "opaque",
        "embedded_program", "program_file", "expansion", "numeric",
    ]
    token: str | None = None


class CaptureRow(ConfigArtifact):
    id: str
    gold: Gold
    masked_command: str


@dataclass(frozen=True, slots=True)
class CaptureFacts:
    row: CaptureRow
    calls: tuple[tuple[ArgumentRole, ...], ...] = ()
    node_kinds: tuple[str, ...] = ()
    comparison: ComparisonCommand | None = None


def roles(call: NativeCall) -> tuple[ArgumentRole, ...]:
    if not call.words:
        return ()
    first, *arguments = call.words
    if first.static and first.value in _CODECS:
        return _codec_roles(first.value, arguments)
    operation = OPERATIONS.get(first.value) if first.static else None
    if operation is None:
        program = (
            ArgumentRole(role="program", token=first.value) if first.static and first.value in PUBLIC_PROGRAMS
            else ArgumentRole(role="opaque" if first.static else "expansion")
        )
        return program, *(ArgumentRole(role="opaque" if word.static else "expansion") for word in arguments)
    result = [ArgumentRole(role="program", token=first.value)]
    is_awk = first.value == "awk"
    options = True
    understood = True
    awk_program = False
    awk_value: Literal["value", "program_file"] | None = None
    for word in arguments:
        value = word.value
        if awk_value is not None:
            item = ArgumentRole(role=awk_value if word.static else "expansion")
            awk_value = None
        elif not word.static:
            understood = False
            item = ArgumentRole(role="expansion")
        elif options and understood and value == "--":
            options = False
            item = ArgumentRole(role="option_boundary", token=value)
        elif is_awk and options and understood and value[:2] in operation.selectors:
            selector = value[:2]
            awk_program |= selector == "-f"
            value_role: Literal["value", "program_file"] = "program_file" if selector == "-f" else "value"
            if value == selector:
                awk_value = value_role
                item = ArgumentRole(role="selector", token=selector)
            else:
                item = ArgumentRole(role=value_role, token=selector)
        elif options and understood and value in operation.selectors:
            item = ArgumentRole(role="selector", token=value)
        elif is_awk and understood and not awk_program and (not options or not value.startswith("-")):
            awk_program = True
            options = False
            item = ArgumentRole(role="embedded_program")
        elif operation.filename_operands and understood and value == "-":
            item = ArgumentRole(role="stdin", token=value)
        elif operation.filename_operands and understood and value and (not options or not value.startswith("-")):
            options = options and not is_awk
            item = ArgumentRole(role="value" if is_awk and "=" in value else "filename")
        else:
            understood = False
            item = ArgumentRole(role="value")
        result.append(item)
    return tuple(result)


def _codec_roles(program: str, arguments: list[NativeWord]) -> tuple[ArgumentRole, ...]:
    result = [ArgumentRole(role="program", token=program)]
    options = True
    width = False
    operand = False
    for word in arguments:
        value = word.value
        if not word.static:
            item = ArgumentRole(role="expansion")
        elif width and re.fullmatch(r"[0-9]{1,4}", value):
            item = ArgumentRole(role="numeric")
        elif width or operand:
            item = ArgumentRole(role="opaque")
        elif options and value == "-w":
            width = True
            result.append(ArgumentRole(role="selector", token=value))
            continue
        elif options and value in _CODEC_SELECTORS:
            item = ArgumentRole(role="selector", token=value)
        elif options and value == "--":
            options = False
            item = ArgumentRole(role="option_boundary", token=value)
        elif value == "-":
            operand = True
            item = ArgumentRole(role="stdin", token=value)
        elif value and not (options and value.startswith("-")) and not any(c in value for c in "*?["):
            operand = True
            item = ArgumentRole(role="filename")
        else:
            item = ArgumentRole(role="opaque")
        width = False
        result.append(item)
    if width:
        result[-1] = ArgumentRole(role="opaque", token="-w")
    return tuple(result)


def allow_shape(analysis: AnalysisRow) -> tuple[str, ...] | None:
    doc = analysis.analysis
    if doc is None or not doc.eligible or len(doc.calls) != 1:
        return None
    words = doc.calls[0].words
    if all(word.static for word in words) and (argv := tuple(word.value for word in words)) in _VERSION_FORMS:
        return argv
    arguments = roles(doc.calls[0])
    if (not 1 <= len(arguments) <= 32 or arguments[0].token not in OPERATIONS.keys() | _CODECS
            or arguments[0].token == "awk"):
        return None
    if any(item.role not in _LITERAL_SHAPE_ROLES for item in arguments):
        return None
    return tuple(DECIMAL_ROLE if item.role == "numeric" else item.token or "" for item in arguments)


@dataclass(frozen=True, slots=True)
class _Filename:
    start: int
    end: int
    name: str
    prefix: str = ""


def _filenames(source: bytes, document: NativeAnalysis) -> tuple[_Filename, ...]:
    # Keep complex commands and AWK inputs intact: their paths may be part of
    # the shell logic or inspected by the embedded program.
    if not document.eligible or len(document.calls) != 1:
        return ()
    (call,) = document.calls
    arguments = roles(call)
    if not arguments or arguments[0].token == "awk" or any(item.role not in _LITERAL_SHAPE_ROLES for item in arguments):
        return ()
    files: list[_Filename] = []
    blocked_aliases: set[str] = set()
    for word, role in zip(call.words, arguments, strict=True):
        if role.role != "filename":
            continue
        match = _ORDINARY_FILENAME.fullmatch(word.value)
        if match is None:
            continue
        name, prefix = match["name"], match["prefix"]
        if source[word.start:word.end] != word.raw.encode():
            blocked_aliases.add(name)
            continue
        quote = "" if word.raw == word.value else word.raw[:1]
        if quote in {"", "'", '"'} and word.raw == f"{quote}{word.value}{quote}":
            files.append(_Filename(word.start + len(quote + prefix), word.end - len(quote), name))
        elif "'" not in word.raw and '"' not in word.raw:
            files.append(_Filename(word.start, word.end, name, prefix))
        else:
            # Keep mixed quote nodes and every other spelling of this alias.
            blocked_aliases.add(name)
    return tuple(file for file in files if file.name not in blocked_aliases)


def _filename_edits(
    files: tuple[_Filename, ...], name_for: Callable[[int], str],
) -> Iterator[tuple[int, int, bytes]]:
    aliases: dict[str, bytes] = {}
    for file in files:
        if file.name not in aliases:
            aliases[file.name] = name_for(len(aliases) + 1).encode()
        yield file.start, file.end, file.prefix.encode() + aliases[file.name]


def _rewrite(source: bytes, edits: Iterable[tuple[int, int, bytes]]) -> str:
    parts: list[bytes] = []
    start = 0
    for left, right, replacement in sorted(edits):
        if not start <= left < right <= len(source):
            raise ValueError("Invalid or overlapping parser spans")
        parts.extend((source[start:left], replacement))
        start = right
    parts.append(source[start:])
    return b"".join(parts).decode()


def _unused_prefix(source: bytes, document: NativeAnalysis, prefix: str) -> str:
    decoded = tuple(word.value for call in document.calls for word in call.words if word.static)
    while prefix.encode() in source or any(prefix in word for word in decoded):
        prefix = "_" + prefix
    return prefix


def _mask_edits(
    source: bytes, document: NativeAnalysis,
) -> tuple[tuple[tuple[int, int, bytes], ...], tuple[tuple[int, int, bytes], ...]]:
    # Only parser-identified comments are removed. Leave line breaks and
    # literal '#' characters in command arguments alone.
    comments = tuple(
        (node.start, node.end, b"") for node in document.nodes
        if node.kind == "Comment" and source[node.start:node.end].startswith(b"#")
    )
    retained = _rewrite(source, comments).encode() if comments else source
    prefix = _unused_prefix(retained, document, "__codebench_file_")
    filenames = tuple(_filename_edits(_filenames(source, document), lambda number: f"{prefix}{number}__"))
    return filenames, comments


def _mask_command(command: str, document: NativeAnalysis) -> str:
    source = command.encode()
    filenames, comments = _mask_edits(source, document)
    return _rewrite(source, (*filenames, *comments))


def comparison_command(
    row_id: str, command: str, document: NativeAnalysis | None, *, source_weight: float = 0.0,
) -> ComparisonCommand:
    if document is None:
        return ComparisonCommand(row_id, "", source_weight=source_weight)
    masked = _mask_command(command, document)
    program = None
    words: tuple[str, ...] = ()
    if document.eligible and len(document.calls) == 1:
        (call,) = document.calls
        arguments = roles(call)
        if 1 <= len(arguments) <= 32 and arguments[0].token in OPERATIONS.keys() | _CODECS and all(
            item.role in _LITERAL_SHAPE_ROLES for item in arguments
        ):
            program = arguments[0].token
            source = command.encode()
            edits, _ = _mask_edits(source, document)
            words = tuple(
                _rewrite(
                    source[word.start:word.end],
                    ((left - word.start, right - word.start, replacement)
                     for left, right, replacement in edits if word.start <= left < right <= word.end),
                )
                for word in call.words
            )
    return ComparisonCommand(
        row_id, masked, simple_program=program, source_weight=source_weight, masked_words=words,
    )


def require_bash_syntax(command: str, row_id: str, *, synthetic: bool = False) -> None:
    unavailable = Diagnostic(
        code="mask_syntax_unavailable", message="Could not complete the required Bash syntax check.",
    )
    bash = which("bash")
    if bash is None:
        raise EvaluationError(unavailable)
    try:
        result = run(
            (bash, "--noprofile", "--norc", "-n"),
            input=command.encode(), stdout=DEVNULL, stderr=PIPE, env={"LC_ALL": "C"},
            check=False, timeout=5,
        )
    except (OSError, TimeoutExpired):
        raise EvaluationError(unavailable) from None
    # An unfinished here-document can produce a diagnostic with a zero status.
    # Do not forward stderr: Bash diagnostics can quote the command.
    if result.returncode != 0 or result.stderr:
        if synthetic:
            raise EvaluationError(Diagnostic(
                code="fixture_syntax", message="Synthetic fixture failed Bash syntax validation.",
            ))
        raise EvaluationError(Diagnostic(
            code="masked_command_syntax", message=f"Masked test row {row_id} failed Bash syntax validation.",
        ))


def project_row(row_id: str, command: str, gold: Gold, analysis: AnalysisRow) -> CaptureFacts:
    document = analysis.analysis
    comparison = comparison_command(row_id, command, document)
    masked = comparison.masked_command
    require_bash_syntax(masked, row_id)
    row = CaptureRow(id=row_id, gold=gold, masked_command=masked)
    if document is None:
        return CaptureFacts(row=row, comparison=comparison)
    return CaptureFacts(
        row=row,
        calls=tuple(roles(call)[:32] for call in document.calls[:12]),
        node_kinds=tuple(node.kind for node in document.nodes[:96]),
        comparison=comparison,
    )


def filename_probes(row: EvaluationInput, analysis: AnalysisRow) -> tuple[EvaluationInput, ...]:
    document = analysis.analysis
    if document is None:
        return ()
    original = row.command.encode()
    files = _filenames(original, document)
    if not files:
        return ()
    probes: list[EvaluationInput] = []
    for index, name in enumerate(_RENAME):
        prefix = _unused_prefix(original, document, name)
        edits = _filename_edits(files, lambda number: prefix if number == 1 else f"{prefix}-{number}")
        probes.append(row.model_copy(update={"id": f"probe:{index}:{row.id}", "command": _rewrite(original, edits)}))
    return tuple(probes)
