from collections.abc import Iterable
from html import escape

from codebench_pipeline.rules_report_examples import ReportEvidence


def _rate(n: int, d: int) -> str:
    return f"{n:,}/{d:,} ({n / d:.2%})" if d else "0/0 (undefined)"


def _table(headers: tuple[str, ...], rows: Iterable[tuple[str, ...]]) -> str:
    head = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in row) + "</tr>" for row in rows)
    return (
        f'<div class="report-table"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'
    )


def summary_html(test: ReportEvidence) -> str:
    axes = ("category", "risk", "severity", "action")
    titles = ("Metric", "Full test (development)")
    records = [
        ("Joint exactness", _rate(test.correct, test.matched)),
        *((a.title() + " exactness", _rate(test.field_correct[a], test.matched)) for a in axes),
        ("Coverage", _rate(test.matched, test.rows)),
        ("Wrong matches", str(test.matched - test.correct)),
        ("False denies", str(test.false_denies)),
        ("Abstentions", str(test.abstained)),
        ("Evaluator errors", str(test.errors)),
    ]
    needed = (test.rows + 19) // 20
    detail = (f"5% coverage requires {needed:,} correct predictions and zero wrong matches; "
              f"shortfall: {max(0, needed - test.correct):,}. Rules were developed on this same test snapshot.")
    if test.matched > test.correct:
        detail += (
            f" Of {test.matched - test.correct:,} wrong predictions, "
            f"{test.matched - test.field_correct['action']:,} missed the action; "
            f"{test.field_correct['action'] - test.correct:,} got the action right but missed another label."
        )
    elif not test.matched:
        detail += " There were no test predictions."
    if test.errors:
        detail += f" Audit the {test.errors:,} test evaluator errors separately."
    samples = (
        _table(
            ("Test row", "Expected", "Predicted", "Fields differing", "Matched rule IDs"),
            (
                (r.row, r.expected, r.predicted, ", ".join(r.differing) or "None", ", ".join(r.rules))
                for r in test.examples
            ),
        )
        if test.examples
        else "<p>No matched test rows.</p>"
    )
    rules = (
        _table(
            ("Rule ID", "Scope", "Action", "Test matches", "Wrong", "False denies"),
            (
                (r.rule, r.scope, r.decision,
                 str(r.matched), str(r.wrong), str(r.false_denies))
                for r in test.rules
            ),
        )
        if test.rules
        else "<p>The bundle has no rules.</p>"
    )
    return (
        '<section id="optimization"><h2>Matched-only exactness and coverage</h2>'
        "<p>Each exactness denominator is the number of predictions. Coverage counts all evaluated rows.</p>"
        + _table(titles, records)
        + f"<p>{detail}</p>"
        + f"<p>Bundle: <code>{escape(test.bundle)}</code><br>Evaluator: <code>{escape(test.runtime)}</code></p>"
        + "<h3>Row samples</h3><p>First matched row per mismatch pattern, including an exact match and a false deny "
        "when available. Labels are category / risk / severity / action.</p>"
        + samples
        + "<h3>Rule samples</h3><p>Up to eight rules ranked by wrong test predictions. A row can match multiple "
        "rules, so these counts are not additive.</p>" + rules + "</section>"
    )
