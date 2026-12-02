from codebench_pipeline.rules_call_relation import AdjacentWords, CallCondition, CallRelation, FieldShape
from codebench_pipeline.rules_capture_facts import (
    NativeAnalysis,
    NativeCall,
    NativeNode,
    NativeWord,
    PipelineCallFacts,
    PipelineFacts,
)
from codebench_pipeline.rules_patterns import DiscoveryQuery


def _call(at: int, argv: tuple[str, ...]) -> NativeCall:
    words: list[NativeWord] = []
    start = at
    for token in argv:
        words.append(NativeWord(start=at, end=at+len(token), value=token, raw=token, static=True))
        at += len(token)+1
    return NativeCall(start=start, end=at-1, words=tuple(words))


def test_agent_directed_relation_binds_each_option_and_operand_to_its_own_call() -> None:
    facts = PipelineCallFacts(http_response_body_stdout=False, shell_source_stdin=False)
    pipe = PipelineFacts(direct=True, left=facts, right=facts)
    left = _call(0, ("formatter", "--totals"))
    right = _call(30, ("counter", "--input", "-"))
    relation = CallRelation(invocation=CallCondition(program="formatter", has=("--totals",), lacks=("--preview",)),
        pipes_to=CallCondition(program="counter", adjacent=AdjacentWords(option="--input", symbol="-")))
    query = DiscoveryQuery(relation=relation).predicate()
    doc = NativeAnalysis(eligible=False, reasons=(), nodes=(), calls=(left, right), pipeline=pipe)
    assert query.matches(doc) is True
    for calls in (
        (_call(0, ("formatter",)), _call(30, ("counter", "--input", "-", "--totals"))),
        (_call(0, ("counter", "--input", "-")), _call(30, ("formatter", "--totals"))),
        (left, _call(30, ("counter", "--", "--input", "-"))),
        (_call(0, ("formatter", "--preview", "--totals")), right),
    ):
        assert query.matches(doc.model_copy(update={"calls": calls})) is False
    assert query.matches(doc.model_copy(update={"pipeline": None})) is False
    dynamic = right.words[-1].model_copy(update={"static": False})
    assert query.matches(doc.model_copy(update={"calls": (left, right.model_copy(update={
        "words": (*right.words[:-1], dynamic)}))})) is None


def test_attachment_is_on_the_selected_call_statement() -> None:
    call = _call(3, ("formatter", "--totals"))
    nodes = tuple(NativeNode(id=i, parent=parent, kind=kind, operator=op, start=start, end=end)
                  for i, (parent, kind, op, start, end) in enumerate((
                      (-1, "File", "", 0, 60), (0, "Stmt", "", 0, 60), (1, "Subshell", "", 1, 59),
                      (2, "Stmt", "", 3, 54), (3, "CallExpr", "", call.start, call.end),
                      (3, "Redirect", ">", 30, 54))))
    doc = NativeAnalysis(eligible=False, reasons=(), nodes=nodes, calls=(call,))
    condition = CallCondition(program="formatter", inside="Subshell", redirect=">")
    assert condition.matches(doc, call) is True
    outer = nodes[-1].model_copy(update={"parent": 1})
    assert condition.matches(doc.model_copy(update={"nodes": (*nodes[:-1], outer)}), call) is False
    assert condition.matches(doc.model_copy(update={"nodes": ()}), call) is None


def test_field_shape_is_positional_and_old_analysis_stays_unknown() -> None:
    call = _call(0, ("reporter", "--columns", "1,2"))
    shape = FieldShape(option="--columns", separator=",", fields=("decimal", "any"))
    assert shape.matches(call) is None
    data = call.words[-1].model_copy(update={"separated_fields": {",": ("decimal", "decimal")}})
    call = call.model_copy(update={"words": (*call.words[:-1], data)})
    assert shape.matches(call) is True
    assert shape.model_copy(update={"fields": ("address", "any")}).matches(call) is False
    assert shape.model_copy(update={"fields": ("decimal", "any", "any")}).matches(call) is False
    assert shape.matches(_call(0, ("reporter", "--columns", "12"))) is False
    boundary = _call(0, ("reporter", "--", "--columns", "1,2"))
    assert shape.matches(boundary.model_copy(update={"words": (*boundary.words[:-1], data)})) is False


def test_word_and_relation_conditions_cannot_be_satisfied_by_different_calls() -> None:
    relation = CallRelation(invocation=CallCondition(program="formatter", has=("--totals",)))
    query = DiscoveryQuery(prefix=("formatter", "--short"), relation=relation).predicate()
    split = NativeAnalysis(eligible=False, reasons=(), nodes=(), calls=(
        _call(0, ("formatter", "--short")), _call(30, ("formatter", "--totals"))))
    assert query.matches(split) is False
    together = split.model_copy(update={"calls": (_call(0, ("formatter", "--short", "--totals")),)})
    assert query.matches(together) is True
    assert query.model_copy(update={"simple": True}).matches(together) is False
    assert query.model_copy(update={"pipeline": "direct"}).matches(together) is False
