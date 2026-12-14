"""Verify agent-selected facts on the invocation that owns them."""

from collections.abc import Callable
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from codebench_pipeline.rules_capture_facts import NativeAnalysis, NativeCall, NativeNode
from codebench_pipeline.typed_config import ConfigArtifact

type Option = Annotated[str, Field(pattern=r"^(?:-[A-Za-z0-9]+|--[A-Za-z0-9][A-Za-z0-9-]*)$", max_length=64)]
type Program = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_.+-]*$", max_length=64)]


def ancestors(doc: NativeAnalysis, call: NativeCall) -> tuple[NativeNode, ...] | None:
    owners = [n for n in doc.nodes if n.kind == "CallExpr" and (n.start, n.end) == (call.start, call.end)]
    if len(owners) != 1:
        return None
    by_id = {n.id: n for n in doc.nodes}
    path: list[NativeNode] = []
    seen: set[int] = set()
    parent = by_id.get(owners[0].parent)
    while parent is not None and parent.id not in seen:
        path.append(parent)
        if parent.kind == "File":
            return tuple(path)
        seen.add(parent.id)
        parent = by_id.get(parent.parent)
    return None


class AdjacentWords(ConfigArtifact):
    option: Option
    symbol: str = Field(pattern=r"^[-@%+:=.,_]{1,6}$", description="A literal punctuation-only operand immediately after the option.")


class FieldShape(ConfigArtifact):
    option: Option
    separator: Literal[":", ","]
    fields: tuple[Literal["any", "empty", "dash", "http_url", "decimal", "fraction", "wildcard",
                          "loopback", "address", "other"], ...] = Field(min_length=2, max_length=16,
        description="Ordered lexical classes in the next literal word. Use any to leave a field unconstrained. "
                    "wildcard means * or an unspecified IP; loopback includes localhost. No literal names or numbers.")

    def matches(self, call: NativeCall) -> bool | None:
        unresolved = False
        for before, after in zip(call.words[1:], call.words[2:]):
            if not before.static:
                unresolved = True
                break  # A dynamic word might be the option boundary.
            if before.value == "--":
                break
            if before.value != self.option:
                continue
            if not after.static:
                unresolved = True
                continue
            if self.separator not in after.value:
                continue
            classes = (after.separated_fields or {}).get(self.separator)
            if classes is None:
                unresolved = True
            elif len(classes) == len(self.fields) and all(
                want == "any" or want == seen for want, seen in zip(self.fields, classes, strict=True)
            ):
                return True
        return None if unresolved else False


class TaggedOperand(ConfigArtifact):
    from_end: int = Field(ge=0, le=7, description="Argument offset from the end of this call; zero is the last argument.")
    tag: str = Field(pattern=r"^[A-Z][A-Z0-9-]{1,23}$")
    public_body: str | None = Field(default=None, max_length=80, pattern=r"^(?:/(?:usr/)?bin/)?[A-Za-z][\w+-]*(?: -[\w-]+)?$",
        description="Optional exact public word or program with at most one public switch, before any comma. "
                    "Copy only a public_body observed in the native projection.")
    allow_modifiers: bool = Field(default=False, description="Also admit comma suffixes without interpreting them.")

    def matches(self, call: NativeCall) -> bool | None:
        if self.from_end >= len(call.words) - 1:
            return False
        word = call.words[-1-self.from_end]
        if not word.static:
            return None
        if word.tagged is None:
            # Missing projection on an older runtime cannot prove a matching tag absent.
            return None if word.value.startswith(self.tag + ":") and len(word.value) > len(self.tag)+1 else False
        return (word.tagged.tag == self.tag and (self.public_body is None or self.public_body == word.tagged.public_body)
                and (self.allow_modifiers or not word.tagged.modified))


class ArgumentObservation(ConfigArtifact):
    index: int = Field(ge=0, le=15, description="Argument position after the program, starting at zero.")
    lexical_class: Literal["empty", "dash", "http_url", "decimal", "fraction", "wildcard", "loopback", "address", "other", "option"] | None = Field(
        default=None, exclude_if=lambda v: v is None, description="Lexical class of the complete literal word; address includes bare names.",
    )
    public_token: str | None = Field(default=None, max_length=64, exclude_if=lambda v: v is None,
        description="Exact observed public token. Only tokens in the native public projection can match.")
    same_as: int | None = Field(default=None, ge=0, le=15, description="Another position with equal decoded literal text in this invocation.")
    layout: Literal["absolute_path", "authority_path"] | None = Field(default=None,
        description="Literal starts with /, or has [user@]host:/path shape respectively; lexical evidence only.")
    public_path_tail: str | None = Field(default=None, pattern=r"^[.\w-]{1,32}(?:/[.\w-]{1,32})?$",
        exclude_if=lambda v: v is None,
        description="Exact observed public tail of an absolute path; no directory prefixes or file contents.")

    @model_validator(mode="after")
    def meaningful(self) -> Self:
        if self.same_as == self.index or all(v is None for v in (
            self.same_as, self.layout, self.public_path_tail, self.public_token, self.lexical_class,
        )):
            raise ValueError("Provide a distinct argument to compare or an observed word property")
        return self

    def matches(self, call: NativeCall) -> bool | None:
        args = call.words[1:]
        if self.index >= len(args) or self.same_as is not None and self.same_as >= len(args):
            return False
        word = args[self.index]
        if not word.static:
            return None
        if self.lexical_class is not None or self.public_token is not None:
            if word.lexical_class is None:
                return None
            if self.lexical_class is not None and word.lexical_class != self.lexical_class:
                return False
            if self.public_token is not None and word.public_token != self.public_token:
                return False
        if self.layout is not None and word.path_layout != self.layout:
            return False
        if self.public_path_tail is not None and word.public_path_tail != self.public_path_tail:
            return False
        if self.same_as is None:
            return True
        other = args[self.same_as]
        return word.value == other.value if other.static else None


class CallCondition(ConfigArtifact):
    program: Program
    argument_count: int | None = Field(default=None, ge=0, le=64, exclude_if=lambda v: v is None,
        description="Exact number of literal arguments after the program, including options. Zero requires a bare invocation.")
    has: tuple[Option, ...] = Field(default=(), max_length=6, description="All literal option tokens required before --.")
    lacks: tuple[Option, ...] = Field(default=(), max_length=6, description="Literal option tokens that must be absent before --.")
    adjacent: AdjacentWords | None = None
    arguments: tuple[ArgumentObservation, ...] = Field(default=(), max_length=4, exclude_if=lambda value: not value,
        description="Literal equality and path layout at specific argument positions on this same invocation.")
    tagged_operands: tuple[TaggedOperand, ...] = Field(default=(), max_length=3, exclude_if=lambda value: not value,
        description="Lexical TAG:body observations bound to different argument positions on the same invocation. "
                    "They do not establish which operands a utility accepts, runtime effects, or network activity.")
    field_shape: FieldShape | None = Field(default=None, exclude_if=lambda value: value is None,
        description="Lexical shape immediately after a separate literal option token before --, on this call. "
                    "Does not establish option ownership or behavior.")
    redirect: Literal["<", ">", ">>", "<<", "<<-", "<<<", "<>", ">&", "<&", ">|"] | None = Field(
        default=None, description="A redirection directly on this invocation's statement.")
    inside: str | None = Field(default=None, pattern=r"^[A-Z][A-Za-z]{0,40}$",
                               description="An ancestor node kind of this invocation, e.g. Subshell.")

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if len({t.from_end for t in self.tagged_operands}) != len(self.tagged_operands):
            raise ValueError("A tagged operand position must be unique")
        if set(self.has).intersection(self.lacks) or any(
            pair.option in self.lacks for pair in (self.adjacent, self.field_shape) if pair
        ):
            raise ValueError("A required option cannot also be excluded")
        return self

    def bounded(self) -> bool:
        return bool(self.has or self.adjacent or self.field_shape or self.redirect or self.inside or self.tagged_operands
                    or self.arguments or self.argument_count is not None)

    def _attachment(self, doc: NativeAnalysis, call: NativeCall) -> bool | None:
        path = ancestors(doc, call)
        if not path:
            return None
        if self.redirect:
            if path[0].kind != "Stmt":
                return None
            if not any(n.parent == path[0].id and n.kind == "Redirect" and n.operator == self.redirect for n in doc.nodes):
                return False
        return not self.inside or any(n.kind == self.inside for n in path)

    def matches(self, doc: NativeAnalysis, call: NativeCall) -> bool | None:
        if not call.words or not call.words[0].static:
            return None
        if call.words[0].value != self.program:
            return False
        if self.argument_count is not None:
            if not all(word.static for word in call.words):
                return None
            if len(call.words) != self.argument_count + 1:
                return False
        tokens: list[str] = []
        if self.has or self.lacks or self.adjacent:
            for word in call.words[1:]:
                if not word.static:
                    return None
                if word.value == "--":
                    break
                tokens.append(word.value)
            if not set(self.has).issubset(tokens) or set(self.lacks).intersection(tokens):
                return False
            if self.adjacent and (self.adjacent.option, self.adjacent.symbol) not in zip(tokens, tokens[1:]):
                return False
        attachment = self._attachment(doc, call) if self.inside or self.redirect else True
        shape = self.field_shape.matches(call) if self.field_shape else True
        facts = (attachment, shape, *(t.matches(call) for t in self.tagged_operands), *(a.matches(call) for a in self.arguments))
        return False if False in facts else None if None in facts else True


class CallRelation(ConfigArtifact):
    invocation: CallCondition
    pipes_to: CallCondition | None = Field(default=None, description=(
        "If supplied, the whole script must be a direct pipe from invocation to this consumer, in that order."))

    def bounded(self) -> bool:
        return self.invocation.bounded() or bool(self.pipes_to and self.pipes_to.bounded())

    def matches(self, doc: NativeAnalysis, words_match: Callable[[NativeCall], bool | None] | None = None) -> bool | None:
        def invocation_matches(call: NativeCall) -> bool | None:
            result = self.invocation.matches(doc, call)
            if words_match is None or result is False:
                return result
            words = words_match(call)
            return False if words is False else None if result is None else words

        if self.pipes_to:
            if not doc.pipeline or not doc.pipeline.direct:
                return False
            if len(doc.calls) != 2:
                return None
            left, right = sorted(doc.calls, key=lambda call: call.start)
            if left.end > right.start:
                return None
            results = (invocation_matches(left), self.pipes_to.matches(doc, right))
            return False if False in results else None if None in results else True
        matches = [invocation_matches(call) for call in doc.calls]
        return True if True in matches else None if None in matches else False
