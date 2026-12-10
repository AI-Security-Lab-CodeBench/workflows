from html import escape
from importlib.resources import files
from urllib.parse import urlencode

from dagster import resource

from codebench_pipeline.rules_report_tokens import TOKENS

_SECTIONS = (
    ("category", "Released rows by category", "Rows in this published partition after admission and caps.", "dataset_release"),
    ("risk", "Released rows by risk", "Each published row counts once. Configured risks with no rows are retained.", "dataset_release"),
    ("action", "Action labels within each subrisk", "Each percentage uses the released rows in that subrisk.", "dataset_release"),
    ("syntax", "Syntax audit", "Parser outcomes across all merged source rows, before filtering.", "bashguard_syntax_audit"),
    ("uncertainty", "Uncertainty audit", "Original proposals routed to the uncertainty audit, grouped by proposed risk.", "uncertain_candidates"),
    ("failures", "Labeling failures", "Attempts without a valid label, grouped by failure code.", "labeling_failures"),
)

_CSS = """
* { box-sizing: border-box }
body { margin: 0; background: var(--page); color: var(--ink); font: 1rem/1.5 var(--sans) }
main { max-width: 62rem; margin: auto; padding: clamp(1rem, 4vw, 3rem) }
header, section { background: var(--paper); padding: clamp(1rem, 3vw, 2rem); margin: 1rem 0;
  border: 1px solid var(--line); border-radius: .75rem }
header { border-top: .4rem solid var(--accent) }
h1, h2 { font-family: var(--serif); line-height: 1.15; margin: .4rem 0 }
h1 { font-size: clamp(2rem, 5vw, 3.75rem) }
p { color: var(--muted) }
nav { display: flex; flex-wrap: wrap; gap: .5rem 1rem }
a { color: var(--accent); text-underline-offset: .2em }
.eyebrow { font-weight: 700; letter-spacing: .12em; font-size: .8rem; text-transform: uppercase }
button { font: inherit; background: var(--wash); color: var(--ink); border: 1px solid var(--edge);
  border-radius: .4rem; padding: .5rem 1rem; cursor: pointer }
.plot { padding-right: 4.5rem; margin: 1.5rem 0 }
table.charts-css.bar { --color: linear-gradient(90deg, var(--edge), var(--accent));
  --labels-size: clamp(7rem, 35vw, 21rem); color: var(--ink) }
table.charts-css.bar tbody { gap: .6rem }
table.charts-css.bar tbody tr { min-height: 2.8rem; align-items: center }
table.charts-css.bar tbody tr th { text-align: left; padding-right: .75rem; font-size: .9rem;
  line-height: 1.2; display: flex; justify-content: flex-start; align-items: center }
table.charts-css.bar tbody tr td { height: 1rem; min-height: 0; padding: 0; border-radius: 0 .4rem .4rem 0 }
.data { padding-inline: .5rem; font-variant-numeric: tabular-nums; font-weight: 650; color: var(--ink) }
:focus-visible { outline: 3px solid var(--focus); outline-offset: 3px }
"""

_SCRIPT = """
const toggle = document.querySelector("button");
toggle.hidden = false;
toggle.addEventListener("click", () => {
  const percentages = toggle.getAttribute("aria-pressed") !== "true";
  toggle.setAttribute("aria-pressed", String(percentages));
  for (const cell of document.querySelectorAll(".data")) {
    cell.textContent = percentages ? cell.dataset.share : cell.dataset.count;
  }
});
"""


def _chart(title: str, values: dict[str, int]) -> str:
    if not values:
        return "<p>No rows in this audit.</p>"
    total = sum(values.values())
    rows: list[str] = []
    for label, count in values.items():
        share = count / total if total else 0
        percentage = f"{share:.1%}" if total else "—"
        rows.append(
            f'<tr><th scope="row">{escape(label)}</th><td style="--size:{share:.10f}">'
            f'<span class="data" data-count="{count:,}" data-share="{percentage}">{count:,}</span></td></tr>'
        )
    return (
        '<div class="plot"><table class="charts-css bar show-labels data-outside">'
        f'<caption>{escape(title)}. Total: {total:,} rows.</caption><tbody>{"".join(rows)}</tbody></table></div>'
    )


@resource
def chart_stylesheet() -> str:
    return files("codebench_pipeline").joinpath("vendor/charts_css/charts.min.css").read_text(encoding="utf-8")


def render_stats_report(
    partition: str, counts: dict[str, dict[str, int]], actions: dict[str, dict[str, int]], charts_css: str,
) -> str:
    """Render a self-contained snapshot. No commands, source text or review rationales are embedded."""
    sections: list[str] = []
    query = escape(urlencode({"view": "data", "partition": partition}), quote=True)
    for key, title, description, asset in _SECTIONS:
        if key == "action":
            plot = "".join(f"<h3>{escape(risk)}</h3>{_chart(risk, values)}" for risk, values in actions.items())
        else:
            values = counts[key]
            plot = f'<strong>{sum(values.values()):,} rows</strong>{_chart(title, values)}'
        sections.append(
            f'<section id="{key}"><h2>{title}</h2><p>{description}</p>'
            f'{plot}'
            f'<a href="/assets/datasets/{asset}?{query}">Open source table: {asset}</a></section>'
        )
    navigation = "".join(f'<a href="#{key}">{title}</a>' for key, title, _, _ in _SECTIONS)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(partition)} · Release statistics</title><style>{charts_css}</style><style>{TOKENS}{_CSS}</style>
</head><body><main><header><span class="eyebrow">Dataset release · {escape(partition)}</span>
<h1>Release statistics</h1><p>Bar lengths show each label’s share of its section.
Audit totals describe different populations and are shown separately.</p>
<button type="button" aria-pressed="false" hidden>Show percentages</button></header>
<nav aria-label="Charts">{navigation}</nav>{"".join(sections)}</main><script>{_SCRIPT}</script></body></html>"""
