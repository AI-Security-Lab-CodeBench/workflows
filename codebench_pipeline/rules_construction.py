from dataclasses import dataclass, field
from hashlib import sha256
from typing import Final, Literal

from pydantic import Field, JsonValue

from codebench_pipeline.models import Digest
from codebench_pipeline.rules_agents import AgentTool, Conversation, Feedback, RuleAgent
from codebench_pipeline.rules_authoring import (
    AuthoringRow,
    InspectInput,
    PredicatePreview,
    PreviewInput,
    PreviewScope,
)
from codebench_pipeline.rules_capture_facts import require_bash_syntax
from codebench_pipeline.rules_contracts import (
    Diagnostic,
    EvaluationError,
    EvaluationInput,
    Fixture,
    NativeRule,
    Other,
    Package,
)
from codebench_pipeline.rules_corpus import Corpus, CorpusSource
from codebench_pipeline.rules_engine import BashguardClient, evaluate_package
from codebench_pipeline.rules_patterns import PatternCapture, Requirement
from codebench_pipeline.rules_similarity import AgentRun
from codebench_pipeline.rules_snippets import SnippetLibrary, SnippetRead, SnippetSearch
from codebench_pipeline.typed_config import ConfigArtifact

CONSTRUCTION_PROMPT: Final = (
    "Implement just this verified requirement, with guarded BashGuard CEL. Its exact four label axes are supplied "
    "by the harness. Do not infer a different label, add context, or execute any command. "
    "Look up reusable facts first when available, inspect if needed, then test a draft. "
    "Use preview for a specific type question, then call test_draft. Check its matched and unmatched masked "
    "witness IDs to see which command forms the draft implements before keeping it. "
    "A checked AST predicate can still be too broad: make the near miss differ in the deciding feature only. "
    "Use test_draft early; it compiles and tests synthetic positive and near-miss fixtures with the pinned runtime. "
    "Retain each successful draft with keep_draft. One requirement may need several rules: after the first "
    "retention, look for an uncovered witness or a distinct reviewed form and test a focused sibling rule. "
    "For example, if a requirement covers the same option with and without an operand and one safe predicate "
    "does not cover both, test one rule per argument shape, using the other form as a near miss. "
    "Do not split an already covered form or vary a predicate only to increase the count. "
    "Keep only ask or deny rules with nonzero support and 100% four-field exactness on all train matches. "
    "One contradiction or unresolved row fails the draft. Refine the condition or abstain. "
    "Finish once the distinct supported forms "
    "are covered, or explain what remains unsupported. Do not try to work around the runtime guards.\n"
    "Use the same tree for local and nested facts. Follow named edges when ownership matters. "
    "When search_snippets is available, search by literal utility and operation. Read relevant results. "
    "Use their snip_<id> variables directly in when; do not copy their CEL bodies. Combine the observed facts "
    "with the requirement's boundary. Helpers describe command syntax, never a decision. "
    "With a runtime supporting cliIs, call.cliIs('name') compares the executable; arg.cliIs('-x') compares "
    "the exact selector spelling on one argument, not its raw value. A spelling alone does not establish "
    "option ownership or mode. Use the helper's parsed roles for that, and distinguish a bundled spelling "
    "from its individual switches when the requirement names it literally. "
    "Use tree.walk(12, true) to find represented nodes inside shell scopes, or false to stop at scope boundaries. "
    "On Pipeline nodes, Links[i].From and Links[i].To select adjacent stages, not arbitrary descendants. "
    "For one direct two-call pipeline as the entire script use has(tree.DirectPipeline). "
    "p.Direct is local to p; it does not exclude unrelated statements. "
    "The workbench checks unrelated preceding and following statements for every positive and applies the tree "
    "guard to the retained predicate. "
    "An unsupported public token remains unsupported even if another argument is public. "
    "Do not substitute raw source or argv regex. For a supported "
    "filename operand use a size and selector check and leave the filename itself out of CEL. "
    "For a simple prefix condition with no flag, test argv.size() >= 1 && argv[0] == '<public program>' "
    "with a synthetic invocation of that program and a different public program as the near miss. "
    "Example signed contrast: a preview that returns insufficient for a near miss does not prove a clean negative. "
    "Use an observable near miss, and narrow the predicate if both forms match."
)
CONSTRUCTION_PROMPT_DIGEST: Final = sha256(CONSTRUCTION_PROMPT.encode()).hexdigest()


class DraftInput(ConfigArtifact):
    scope: PreviewScope
    when: str = Field(min_length=1, max_length=8192)
    matches: tuple[str, ...] = Field(min_length=1, max_length=2)
    near_misses: tuple[str, ...] = Field(min_length=1, max_length=2)
    rationale: str = Field(pattern=r"\S", max_length=500)
    source: str


class DraftSelection(ConfigArtifact):
    draft: int = Field(ge=1)


class ConstructionFinish(ConfigArtifact):
    status: Literal["implemented", "runtime_gap", "no_valid_draft"]
    explanation: str = Field(pattern=r"\S", max_length=500)


class Candidate(ConfigArtifact):
    package: Package
    train_receipt_sha256: Digest | None = Field(default=None, exclude_if=lambda value: value is None)
    preview: PredicatePreview
    matched_witness_ids: tuple[str, ...] = ()
    snippet_ids: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)


class ConstructionDecision(ConfigArtifact):
    requirement_id: str
    candidates: tuple[Candidate, ...]
    finish: ConstructionFinish | None
    run: AgentRun


class Construction(ConfigArtifact):
    capture: PatternCapture
    capture_digest: Digest
    runtime_version: str
    guide_sha256: Digest
    authoring_sha256: Digest | None = None
    inference_digest: Digest
    snippet_library_sha256: Digest | None = Field(default=None, exclude_if=lambda value: value is None)
    decisions: tuple[ConstructionDecision, ...]


class _WorkItem(ConfigArtifact):
    requirement: Requirement
    sources: tuple[CorpusSource, ...]
    reviewed_support_count: int


def direct_pipeline_contrasts(commands: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(contrast for command in commands for contrast in (f":\n{command}", f"{command}\n:")))


def requires_direct_pipeline(requirement: Requirement) -> bool:
    relation = requirement.query.relation
    return requirement.query.pipeline is not None or bool(relation and relation.pipes_to)


@dataclass(slots=True)
class _Workbench:
    requirement: Requirement
    sources: frozenset[str]
    client: BashguardClient
    train: Corpus
    tested: list[Candidate] = field(default_factory=list)
    retained: dict[str, Candidate] = field(default_factory=dict)
    closed: ConstructionFinish | None = None
    library: SnippetLibrary | None = None
    opened: set[str] = field(default_factory=set)

    def search_snippets(self, arguments: str) -> Feedback:
        assert self.library is not None
        return Feedback(evidence={"matches": self.library.search(SnippetSearch.model_validate_json(arguments).query)})

    def read_snippet(self, arguments: str) -> Feedback:
        assert self.library is not None
        snippet = self.library.get(SnippetRead.model_validate_json(arguments).id)
        self.opened.add(snippet.id)
        return Feedback(evidence={"variable": f"snip_{snippet.id}", **snippet.model_dump(mode="json")})

    def _bind(self, when: str, scope: str) -> tuple[str, tuple[str, ...]]:
        return self.library.bind(when, scope, self.opened) if self.library else (when, ())

    def _row(self, row: AuthoringRow, index: int) -> EvaluationInput:
        if row.fixture is not None:
            return EvaluationInput(id=f"draft:{index}", command=row.fixture)
        for witness in self.requirement.witnesses:
            if witness.id == row.row_id and witness.masked_command:
                return EvaluationInput(id=witness.id, command=witness.masked_command)
        raise EvaluationError(Diagnostic(code="unknown_witness", message="Use an available witness ID or a fixture"))

    def inspect(self, arguments: str) -> Feedback:
        request = InspectInput.model_validate_json(arguments)
        return Feedback(inspection=self.client.inspect(self._row(request.row, 0), request.path))

    def preview(self, arguments: str) -> Feedback:
        request = PreviewInput.model_validate_json(arguments)
        rows = tuple(self._row(row, i) for i, row in enumerate(request.rows))
        when, _ = self._bind(request.when, request.scope)
        return Feedback(preview=self._preview(when, rows, request.scope))

    def _preview(self, when: str, rows: tuple[EvaluationInput, ...], scope: PreviewScope) -> PredicatePreview:
        try:
            return self.client.preview(when, rows, scope=scope)
        except EvaluationError as error:
            diagnostic = error.diagnostic
            if diagnostic.code == "invalid_predicate":
                message = diagnostic.message
                if "public tokens" in message:
                    diagnostic = diagnostic.model_copy(update={"code": "guarded_literal"})
                elif "undefined field" in message:
                    diagnostic = diagnostic.model_copy(update={"code": "unknown_cel_field"})
            raise EvaluationError(diagnostic) from error

    def test(self, arguments: str) -> Feedback:
        draft = DraftInput.model_validate_json(arguments)
        bound, snippet_ids = self._bind(draft.when, draft.scope)
        draft = draft.model_copy(update={"when": bound})
        if draft.source not in self.sources:
            raise EvaluationError(Diagnostic(code="unauthorized_source", message="Copy a pinned source URL"))
        commands = draft.matches + draft.near_misses
        if len(set(commands)) != len(commands) or any(not 1 <= len(text.encode()) <= 4096 for text in commands):
            raise EvaluationError(Diagnostic(code="fixtures", message="Provide distinct fixtures of 1..4096 bytes"))
        for command in commands:
            require_bash_syntax(command, "construction", synthetic=True)
        labels = self.requirement.decision
        matches = len(draft.matches)
        rows = tuple(EvaluationInput(id=f"draft:{i}", command=command) for i, command in enumerate(commands))
        positives = self.client.analyze(rows[:matches])
        for analyzed in positives:
            if analyzed.error is not None:
                raise EvaluationError(analyzed.error)
            if analyzed.analysis is None or self.requirement.query.matches(analyzed.analysis) is not True:
                raise EvaluationError(Diagnostic(
                    code="requirement_scope", message="Every positive fixture must satisfy the checked requirement.",
                ))
        preview = self._preview(draft.when, rows, draft.scope)
        expectations = ("match",) * matches + ("no_match",) * len(draft.near_misses)
        if any(
            row.result is None or row.result.status != expected
            for row, expected in zip(preview.results, expectations, strict=True)
        ):
            return Feedback(
                preview=preview, diagnostic=Diagnostic(
                    code="fixture_mismatch", message="First rows must match; every near miss must return no_match.",
                ),
            )
        direct_pipe = requires_direct_pipeline(self.requirement)
        contrasts = (
            tuple(command for command in direct_pipeline_contrasts(draft.matches) if command not in commands)
            if direct_pipe else ()
        )
        if contrasts:
            contrast_preview = self._preview(draft.when, tuple(
                EvaluationInput(id=f"boundary:{i}", command=command) for i, command in enumerate(contrasts)
            ), draft.scope)
            if any(row.result is None or row.result.status != "no_match" for row in contrast_preview.results):
                return Feedback(preview=contrast_preview, diagnostic=Diagnostic(
                    code="requirement_scope",
                    message="A single direct pipeline must stop matching with an unrelated statement before or after it.",
                ))
        when = draft.when
        if direct_pipe:
            guard = "has(tree.DirectPipeline)"
            # Old registrations used a native projection for this query.
            # New constructions express command facts in their checked CEL.
            if self.library is None and self.requirement.query.pipeline == "http_body_to_shell":
                guard += " && tree.DirectPipeline.Links[0].HttpBodyToShell"
            when = f"{guard} && (\n{when}\n)"
            preview = self._preview(when, rows, draft.scope)
            if any(
                row.result is None or row.result.status != expected
                for row, expected in zip(preview.results, expectations, strict=True)
            ):
                return Feedback(preview=preview, diagnostic=Diagnostic(
                    code="requirement_scope", message="The required pipeline guard must preserve the fixture outcomes.",
                ))
        rule = NativeRule(
            id=f"{self.requirement.id}-{len(self.tested) + 1:02d}", scope="simple" if self.requirement.query.simple else draft.scope,
            when=when, labels=labels, rationale=draft.rationale, sources=(draft.source,),
            capture_guarded=True,
        )
        package = Package(
            rule=rule, tests=tuple(Fixture(command=text, expected=labels if i < matches else Other())
                                   for i, text in enumerate(commands + contrasts)),
        )
        receipt = evaluate_package(self.client, package, self.train)
        support = set(self.requirement.receipt.positive_ids)
        hits = [row for row in receipt.rows if row.rule_ids]
        wrong = sum(not row.passed for row in hits)
        outside = sum(row.id not in support for row in hits)
        unresolved = sum(row.unresolved for row in receipt.rows)
        stats: dict[str, JsonValue] = {
            "train_digest": receipt.corpus_digest, "scanned": len(receipt.rows), "matches": len(hits),
            "exact": len(hits) - wrong, "contradictions": wrong, "outside_requirement": outside, "unresolved": unresolved,
        }
        if not hits or wrong or outside or unresolved or not receipt.fixtures_passed:
            return Feedback(evidence=stats, diagnostic=Diagnostic(
                code="train_regression", message="Draft failed full train or its fixtures; narrow it or abstain.",
            ))
        witnesses = tuple(
            EvaluationInput(id=witness.id, command=witness.masked_command)
            for witness in self.requirement.witnesses if witness.masked_command
        )
        witness_preview = self._preview(when, witnesses, rule.scope or "simple") if witnesses else None
        matched = tuple(
            row.id for row in witness_preview.results if row.result is not None and row.result.status == "match"
        ) if witness_preview is not None else ()
        self.tested.append(Candidate(package=package, preview=preview, matched_witness_ids=matched, snippet_ids=snippet_ids,
                                     train_receipt_sha256=sha256(receipt.model_dump_json().encode()).hexdigest()))
        return Feedback(preview=preview, preview_draft=len(self.tested), evidence={
            **stats,
            "matched_masked_witness_ids": list(matched),
            "unmatched_masked_witness_ids": [row.id for row in witnesses if row.id not in matched],
        })

    def keep(self, arguments: str) -> Feedback:
        selection = DraftSelection.model_validate_json(arguments)
        if selection.draft > len(self.tested) or len(self.retained) >= 4:
            raise EvaluationError(Diagnostic(code="draft_selection", message="Keep up to four tested draft numbers"))
        item = self.tested[selection.draft - 1]
        self.retained[item.package.rule.id] = item
        covered = {row_id for draft in self.retained.values() for row_id in draft.matched_witness_ids}
        evidence: dict[str, JsonValue] = {
            "retained_draft_count": len(self.retained),
            "matched_masked_witness_ids": [row_id for row_id in sorted(covered)],
            "unmatched_masked_witness_ids": [
                witness.id for witness in self.requirement.witnesses
                if witness.masked_command and witness.id not in covered
            ],
        }
        return Feedback(recorded=(item.package.rule.id,), trace_status="produced", evidence=evidence)

    def finish(self, arguments: str) -> Feedback:
        closed = ConstructionFinish.model_validate_json(arguments)
        if (closed.status == "implemented") != bool(self.retained):
            raise EvaluationError(Diagnostic(code="closure", message="Finish as implemented only after keeping a draft"))
        self.closed = closed
        return Feedback(trace_status="returned" if self.retained else "abstained")


def construct_rules(
    capture: PatternCapture, capture_digest: Digest, client: BashguardClient, agent: RuleAgent,
    inference_digest: Digest, train: Corpus,
    library: SnippetLibrary | None = None,
) -> Construction:
    if train.split != "train" or train.digest != capture.train_digest or len(train.rows) != capture.train_rows:
        raise EvaluationError(Diagnostic(code="train_pin", message="Construction requires the full captured train snapshot"))
    decisions: list[ConstructionDecision] = []
    for requirement in capture.requirements:
        if requirement.receipt.status != "verified" or requirement.decision.action == "allow":
            continue
        witnesses = tuple(w for w in requirement.witnesses if w.gold == requirement.decision)
        requirement = requirement.model_copy(update={"witnesses": witnesses})
        bench = _Workbench(requirement, frozenset(source.url for source in capture.sources), client, train, library=library)
        # Full receipt stays private. The agent sees just the requirement and a few masked witnesses.
        statement = requirement.model_copy(update={
            "receipt": requirement.receipt.model_copy(update={
                "positive_ids": tuple(row.id for row in requirement.witnesses),
                "unknown_ids": (),
            }),
        })
        run = Conversation(
            prompt=CONSTRUCTION_PROMPT, payload=_WorkItem(
                requirement=statement, sources=capture.sources,
                reviewed_support_count=len(requirement.receipt.positive_ids),
            ),
            tools=(
                *((
                    AgentTool("search_snippets", "Search registered reusable CEL facts by command or syntax.",
                              SnippetSearch, bench.search_snippets),
                    AgentTool("read_snippet", "Read a helper, its return contract and bound variable.",
                              SnippetRead, bench.read_snippet),
                ) if library else ()),
                AgentTool("inspect", "List runtime field names, values, and types for a node.",
                          InspectInput, bench.inspect, through_turn=5 if library else 2),
                AgentTool("preview", "Compile guarded CEL and preview up to four inputs.",
                           PreviewInput, bench.preview, through_turn=7 if library else 4),
                AgentTool("test_draft", "Check guarded CEL and the required positive and near-miss fixtures.",
                          DraftInput, bench.test),
                AgentTool("keep_draft", "Retain a tested package and report uncovered masked witnesses.",
                          DraftSelection, bench.keep),
                AgentTool("finish", "Report implemented, runtime_gap, or no_valid_draft.", ConstructionFinish, bench.finish),
            ),
            terminal="finish", turns=14 if library else 11, closing_task="Report the outcome of the retained drafts, if any.",
        ).run(agent, graph_name="rules_construction")
        decisions.append(ConstructionDecision(
            requirement_id=requirement.id, candidates=tuple(bench.retained.values()), finish=bench.closed, run=run,
        ))
    return Construction(
        capture=capture, capture_digest=capture_digest, runtime_version=client.runtime_version,
        guide_sha256=agent.guide_sha256, authoring_sha256=CONSTRUCTION_PROMPT_DIGEST,
        inference_digest=inference_digest, decisions=tuple(decisions),
        snippet_library_sha256=library.digest if library else None,
    )
