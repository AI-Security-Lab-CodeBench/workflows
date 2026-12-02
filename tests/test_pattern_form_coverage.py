from scripts.check_agent_revision import BusinessForm, assess_form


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
