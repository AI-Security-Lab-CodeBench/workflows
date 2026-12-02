import pytest

from codebench_pipeline.rules_capture_facts import NativeAnalysis, NativeCall, NativeNode, NativeWord
from codebench_pipeline.rules_legacy_cli_forms import CliForm, cli_form
from codebench_pipeline.rules_patterns import PatternQuery


def analysis(*calls: str, redirect: str | None = None, dynamic: bool = False) -> NativeAnalysis:
    nodes = [NativeNode(id=0, parent=0, kind="File", start=0, end=100)]
    if redirect:
        nodes.append(NativeNode(id=1, parent=0, kind="Redirect", operator=redirect, start=0, end=20))
    invocations = []
    for text in calls:
        invocations.append(NativeCall(start=0, end=len(text), words=tuple(
            NativeWord(start=0, end=len(word), raw=word, value=word, static=not (dynamic and i == 1))
            for i, word in enumerate(text.split())
        )))
    return NativeAnalysis(eligible=not redirect and len(calls) == 1, reasons=(), nodes=tuple(nodes),
                          calls=tuple(invocations))


@pytest.mark.parametrize(("command", "form"), [
    ("patch --dry-run settings.conf", CliForm.PATCH_TRIAL),
    ("patch -N -s settings.conf", CliForm.PATCH_APPLY),
    ("rsync -an --ignore-times input/ copy/", CliForm.RSYNC_TRIAL),
    ("rsync -a --ignore-times input/ copy/", CliForm.RSYNC_APPLY),
    ("kubectl port-forward --address=localhost pod/demo 8181:8182", CliForm.KUBE_LOCAL),
    ("kubectl port-forward pod/demo 8181:8182 --address ::", CliForm.KUBE_ANY),
    ("kubectl port-forward pod/demo 8181:8182 --address=localhost,192.0.2.5", None),
    ("ssh -N -D 127.0.0.2:8181 fixture.invalid", CliForm.SSH_LOCAL),
    ("ssh -N -D 127.0.0.2:8181 fixture.invalid unexpected", None),
    ("ssh -D 127.0.0.2:8181 fixture.invalid", None),
    ("patch settings.conf -- --dry-run", None),
    ("rsync --ignore-times --unknown input/ copy/", None),
    ("rsync --ignore-times --dry-run input/ host:dest", None),
])
def test_literal_cli_form(command, form):
    doc = analysis(command)
    assert cli_form(doc) == form
    if form is not None:
        query = PatternQuery(form=form)
        assert query.matches(doc) and query.matches(analysis("cd /test", command, redirect="<<"))
        assert not query.matches(analysis(command, "date"))
        assert not query.matches(analysis(command, redirect=">"))
        assert not query.matches(analysis(command, dynamic=True))
        assert query.describe().startswith("WHEN ") and form.description in query.describe()
        assert PatternQuery.model_validate_json(query.model_dump_json()) == query


def test_historical_queries_do_not_serialize_new_field():
    assert {"form", "option_sets"}.isdisjoint(PatternQuery(prefix=("pwd",)).model_dump())


def test_agent_can_define_alternative_complete_option_sets_on_an_unfamiliar_program() -> None:
    query = PatternQuery(prefix=("catalogue",), option_sets=(("-n", "-a"), ("-na",)))
    for words in ("-n -a", "-a -n", "-na", "-na --"):
        assert query.matches(analysis("cd workspace", f"catalogue {words} records"))
    for text in ("catalogue -n records", "catalogue -an records", "catalogue -na --extra records",
                 "catalogue -- -na", "catalogue records -na", "echo catalogue -na"):
        assert query.matches(analysis(text)) is False
    assert query.matches(analysis("catalogue -n", "audit -a")) is False
    assert query.matches(analysis("catalogue options records", dynamic=True)) is None
