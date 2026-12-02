import pytest

from scripts.check_agent_revision import BusinessForm, Candidate, Discovery, assess_form, resolve_discovery


def test_packet_references_resolve_to_pinned_rows_without_accepting_prose() -> None:
    form = BusinessForm(operation="link", boundary="force", variants={"combined": ["r1"]}, contrasts=["r2"])
    reply = Discovery(batch=1, rationale="contrast", forms=[form], proposals=[Candidate(witness="r1", spec={})])
    refs = {"r1": "pinned-a", "r2": "pinned-b"}
    resolved = resolve_discovery(reply, 1, refs)
    assert resolved.forms[0].variants == {"combined": ["pinned-a"]}
    assert resolved.forms[0].contrasts == ["pinned-b"]
    assert resolved.proposals[0].witness == "pinned-a"
    for invalid in ("r2: safe neighbor", "r3", "r1"):
        form.contrasts = [invalid]
        with pytest.raises(ValueError):
            resolve_discovery(reply, 1, refs)


def test_form_coverage_preserves_the_decision_boundary_across_requirements() -> None:
    form = BusinessForm(operation="replace a destination when linking", boundary="force option on the link operation",
                        variants={"bundled options": ["a"], "separate options": ["b"]}, contrasts=["c"])
    receipts = {
        "bundled": {"positive_ids": ["a"], "unknown_ids": ["b"]},
        "separate": {"positive_ids": ["b"], "unknown_ids": []},
        "program_only": {"positive_ids": ["a", "b", "c"], "unknown_ids": []},
    }
    narrow = assess_form(form, ["separate"], receipts)
    assert narrow["status"] == "observed_gap" and narrow["missed"] == ["a"]
    both = assess_form(form, ["bundled", "separate"], receipts)
    assert both["status"] == "supported_on_sample" and both["excluded_contrasts"] == ["c"]
    assert both["matched_by_requirement"] == {"bundled": ["a"], "separate": ["b"]}
    broad = assess_form(form, ["program_only"], receipts)
    assert broad["status"] == "observed_gap" and broad["false_positives"] == ["c"]
    unresolved = assess_form(form, ["bundled"], receipts)
    assert unresolved["status"] == "insufficient_evidence" and unresolved["unknown"] == ["b"]
    assert not unresolved["missed"]
    no_contrast = form.model_copy(update={"contrasts": []})
    assert assess_form(no_contrast, ["bundled", "separate"], receipts)["status"] == "insufficient_evidence"
