import pytest

from codebench_pipeline.rules_capture_facts import NativeAnalysis, NativeCall, NativeNode, NativeWord
from codebench_pipeline.rules_cli_forms import CliForm, cli_form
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
    assert {"form", "call_form"}.isdisjoint(PatternQuery(prefix=("pwd",)).model_dump())


def test_link_replacement_requires_both_modes_on_the_link_call() -> None:
    query = PatternQuery(call_form="forced_hard_link")
    for options in ("-Tf", "-fT", "-T -f", "--force --no-target-directory --"):
        assert query.matches(analysis("cd /test", f"ln {options} original newname", redirect=">"))
    for command in ("ln -T original newname", "ln -f original newname", "ln -sTf original newname",
                    "ln -Tf --interactive original newname", "echo ln -Tf original newname",
                    "ln -- -Tf original", "ln -Tf original newname extra"):
        assert query.matches(analysis(command)) is False
    assert query.matches(analysis("ln -T original newname", "echo -f")) is False
    assert query.matches(analysis("ln option original newname", dynamic=True)) is None
