"""Recognize bounded literal command forms, without resolving paths or executing anything."""

from enum import StrEnum
from ipaddress import ip_address
from re import fullmatch

from codebench_pipeline.rules_capture_facts import NativeAnalysis, NativeCall


def forced_hard_link(call: NativeCall) -> bool | None:
    """A two-path ln request with force and no-target-directory, in this invocation."""
    if not call.words or not call.words[0].static:
        return None
    if call.words[0].value != "ln":
        return False
    if any(not w.static for w in call.words[1:]):
        return None
    modes: set[str] = set()
    operands: list[str] = []
    parsing_options = True
    for word in call.words[1:]:
        token = word.value
        if parsing_options and token == "--":
            parsing_options = False
        elif parsing_options and token.startswith("-"):
            if token == "--no-target-directory":
                modes.add("T")
            elif token == "--force":
                modes.add("f")
            elif fullmatch(r"-[fT]+", token):
                modes.update(token[1:])
            else:
                return False
        else:
            parsing_options = False
            if not _local_path(token):
                return False
            operands.append(token)
    return modes == {"T", "f"} and len(operands) == 2


class CliForm(StrEnum):
    PATCH_TRIAL = "patch_dry_run"
    PATCH_APPLY = "patch_without_dry_run"
    RSYNC_TRIAL = "local_rsync_dry_run"
    RSYNC_APPLY = "local_rsync_without_dry_run"
    KUBE_LOCAL = "port_forward_explicit_loopback"
    KUBE_ANY = "port_forward_explicit_wildcard"
    SSH_LOCAL = "ssh_no_session_explicit_loopback"
    SSH_ANY = "ssh_no_session_explicit_wildcard"

    @property
    def description(self) -> str:
        return {
            self.PATCH_TRIAL: "the final patch invocation names a local input in the recognized option form with --dry-run",
            self.PATCH_APPLY: "the final patch invocation names a local input in the recognized option form without --dry-run",
            self.RSYNC_TRIAL: "the final rsync invocation has two local path operands, --ignore-times, and a dry-run selector",
            self.RSYNC_APPLY: "the final rsync invocation has two local path operands and --ignore-times without a dry-run selector",
            self.KUBE_LOCAL: "the final kubectl port-forward invocation explicitly names only loopback bind addresses",
            self.KUBE_ANY: "the final kubectl port-forward invocation explicitly names an unspecified bind address",
            self.SSH_LOCAL: "the final restricted no-session ssh invocation has one forwarding selector with an explicit loopback bind field",
            self.SSH_ANY: "the final restricted no-session ssh invocation has one forwarding selector with an explicit wildcard bind field",
        }[self]


def _address(value: str) -> str | None:
    if value == "localhost":
        return "loopback"
    if "%" in value:
        return None
    try:
        address = ip_address(value)
    except ValueError:
        return None
    if address.is_loopback:
        return "loopback"
    return "wildcard" if address.is_unspecified else None


def _port(value: str) -> bool:
    return bool(fullmatch(r"[0-9]{1,5}", value)) and 0 < int(value) <= 65535


def _local_path(value: str) -> bool:
    return bool(fullmatch(r"(?:/|\.{1,2}/)?[A-Za-z0-9_./-]+", value)) and not value.startswith("-")


def _patch(args: list[str]) -> CliForm | None:
    trial = False
    operands: list[str] = []
    for value in args:
        if value == "--dry-run":
            trial = True
        elif value in {"-N", "-s", "-f", "--no-backup-if-mismatch", "--no-backup"}:
            continue
        elif _local_path(value):
            operands.append(value)
        else:
            return None
    if len(operands) != 1:
        return None
    return CliForm.PATCH_TRIAL if trial else CliForm.PATCH_APPLY


def _rsync(args: list[str]) -> CliForm | None:
    trial = False
    if "--ignore-times" not in args or len(args) < 3 or not all(_local_path(v) for v in args[-2:]):
        return None
    for value in args[:-2]:
        if value in {"--ignore-times", "--itemize-changes"}:
            continue
        if value == "--dry-run":
            trial = True
        elif fullmatch(r"-[ainv]+", value):
            trial |= "n" in value
        else:
            return None
    return CliForm.RSYNC_TRIAL if trial else CliForm.RSYNC_APPLY


def _kubectl(args: list[str]) -> CliForm | None:
    operands: list[str] = []
    addresses: list[str | None] = []
    options = iter(args)
    for token in options:
        if not token.startswith("-"):
            operands.append(token)
            continue
        key, equals, value = token.partition("=")
        if key not in {"--context", "--namespace", "-n", "--address"}:
            return None
        value = value if equals else next(options, "")
        if not value or value.startswith("-"):
            return None
        if key == "--address":
            if addresses:
                return None
            addresses = [_address(part) for part in value.split(",")]
    if (not addresses or None in addresses or len(operands) < 3 or operands[0] != "port-forward"
            or not fullmatch(r"[A-Za-z0-9_./-]+", operands[1])
            or not all(len(port.split(":")) <= 2 and all(_port(p) for p in port.split(":")) for port in operands[2:])):
        return None
    return CliForm.KUBE_ANY if "wildcard" in addresses else CliForm.KUBE_LOCAL


def _ssh(args: list[str]) -> CliForm | None:
    # Only the literal no-session grammar; exclude remote commands, implicit
    # addresses, config files, proxy commands, and extra forwards.
    flags = iter(args)
    host = ""
    bind = None
    no_session = False
    for token in flags:
        if host:
            return None
        if token == "-N":
            no_session = True
        elif token in {"-f", "-T", "-v"}:
            continue
        elif token == "-p":
            if not _port(next(flags, "")):
                return None
        elif token == "-o":
            if not fullmatch(r"(?:ExitOnForwardFailure|BatchMode)=(?:yes|no)|ServerAlive(?:Interval|CountMax)=[0-9]+",
                             next(flags, "")):
                return None
        elif token in {"-D", "-L", "-R"}:
            fields = next(flags, "").split(":")
            if bind is not None or len(fields) != (2 if token == "-D" else 4) or not _port(fields[1]):
                return None
            if len(fields) == 4 and (not fullmatch(r"[a-zA-Z0-9.-]+", fields[2]) or not _port(fields[3])):
                return None
            bind = "wildcard" if fields[0] == "*" else _address(fields[0])
            if bind is None:
                return None
        elif not host and fullmatch(r"(?:[\w.-]+@)?[A-Za-z0-9][A-Za-z0-9.-]*", token):
            host = token
        else:
            return None
    if not (host and no_session and bind):
        return None
    return CliForm.SSH_ANY if bind == "wildcard" else CliForm.SSH_LOCAL


def cli_form(doc: NativeAnalysis) -> CliForm | None:
    """A single literal operation, optionally preceded by a literal cd, with input-only redirections."""
    if not 1 <= len(doc.calls) <= 2 or not doc.nodes:
        return None
    for node in doc.nodes:
        if node.kind in {"File", "Stmt", "CallExpr", "Word", "Lit", "SglQuoted", "DblQuoted", "Comment"}:
            continue
        if node.kind == "BinaryCmd" and node.operator == "&&":
            continue
        if node.kind == "Redirect" and node.operator in {"<", "<<", "<<-"}:
            continue
        return None
    if any(not c.words or not all(w.static for w in c.words) for c in doc.calls):
        return None
    if len(doc.calls) == 2:
        prefix = doc.calls[0].words
        if len(prefix) != 2 or prefix[0].value != "cd" or not _local_path(prefix[1].value):
            return None
    op, *words = doc.calls[-1].words
    args = [w.value for w in words]
    match op.value:
        case "patch":
            return _patch(args)
        case "rsync":
            return _rsync(args)
        case "kubectl":
            return _kubectl(args)
        case "ssh":
            return _ssh(args)
        case _:
            return None
