from typing import Protocol

from dagster import AssetKey, AssetSpec

from codebench_pipeline.bashguard_audit import AUDIT_STAGE
from codebench_pipeline.collection_descriptions import (
    DECLARED_COLLECTION_DESCRIPTIONS,
    FINALIZATION_DESCRIPTIONS,
)
from codebench_pipeline.dataset_branches import BRANCH_BY_NAMESPACE, FINALIZATION_GROUPS, asset_branch

DESCRIPTIONS: dict[str, str] = {
    AUDIT_STAGE: """
**How it works:** BashGuard parses the inert text in each saved merged candidate and
walks the syntax tree for features such as pipelines, redirects and substitutions.
The audit keeps the merged candidate ID and original source and candidate IDs so each
result can be traced to the original row. It counts candidates by parser outcome and
counts the number of candidates containing each flag.

**Input:** The previously materialized merged candidate table for this partition.
**Output:** A `BashGuardAuditTable` with one row per candidate and aggregate metrics.
Unparseable or oversized text remains in the table with its parser outcome and no
flags. An unavailable analyzer or invalid analyzer response fails the audit.
The parser never executes Bash or decodes payloads. Flags do not assign labels or
change eligibility, review or publication.
""",
    "category_rules": """
**How it works:** Registration combines the shared labeling policy with the selected
category's taxonomy, instructions and examples. This asset extracts the resolved rules
from `global_config` for this category partition. Mappings that need taxonomy read this
persisted value and project the fields their stages use. Command patterns route records
to risks; they do not assign labels.

**Input:** Registered shared instructions, class and severity definitions, output language,
and the selected category's membership rules, routing, defaults and examples.

**Goal:** Preserve the exact rules used by selection, labeling, review and publication.

**Why:** Category policy must be explicit and inspectable, not hidden in Python or prompts.

**Output:** A validated `CategoryRules` value stored as JSON, with rule/version metadata.
Inspect its `rules` metadata rather than a row sample.
Patterns route candidates but never assign safety labels.
""",
    "filtered_commands": """
**How it works:** Each candidate is matched against the category's command-family patterns,
then checked for oversized text, unresolved placeholders, opaque shell constructs and
unbalanced quotes. Every row is retained with either an eligible marker or a concrete
 quarantine reason. Eligible rows proceed to command similarity selection.

**Input:** All raw candidates, category command-family patterns and filtering settings.

**Goal:** Mark candidates eligible for inference or quarantine them with a concrete reason.

**Why:** Unrelated text, unresolved templates and opaque shell forms must not become guessed labels.

**Output:** `FilteredCommandsTable`, retaining every candidate and adding risk routing,
`filter_decision` and `filter_reason`. Filtering does not assign safety labels.
Quarantined records remain here, not in the downstream human-review queue.
""",
    "deduplicated_commands": """
**How it works:** Parse filter-eligible commands with Bashguard. Compare masked forms
in conservative similarity groups and retain up to three distinct forms per group by
default, prioritizing the farthest pair and then the largest distance to the nearest
selected form. Unavailable syntax and rows without a command are recorded separately.
When a CLI catalog is configured, explicitly unrelated invocations are excluded
before grouping; unresolved calls remain eligible. The receipt records the
matched command paths and call spans.

**Input:** Filter-eligible originals and command similarity settings.
**Output:** Selected original rows with unchanged command values, context and provenance.
When configured, catalog matches supply advisory family hints.
An optional labeling budget ranks the winners by family relevance, local context
and diversity of command prefixes. The receipt records groups and the final ranked IDs. Only these rows are
eligible for labeling.
""",
    "reranked_commands": """
**How it works:** Rank all dedup winners locally by likely risk and operation prefix.
Filter `priority_family` and sort `risk_rank` ascending to page through one risk.
Ambiguous rows remain in `unassigned`. An optional cluster sample marks the
labeling cohort with `sample_position > 0`. Ranking and sampling make no model calls.
""",
    "labeling_attempts": """
**How it works:** CAT-3 screens ranked commands for usefulness with one structured
model call per command, before retrieval. It grounds very useful commands first
and revisits the rest if any quota remains open. Only grounded labels earn credit.
Grounding runs a separate ReAct conversation for each row, with up to
`row_concurrency` active rows (default 8).
In each grounding iteration the model can ask Keenable MCP to run multiple searches or
fetches. Their observations all return before the model reasons again. At most five
retrievals run in a shared wave across rows. Searches and fetches draw on the same
10 calls/sec budget for each configured organization, even when it has several keys.
Transient retries do not consume a model turn; server errors are recorded separately
even if retrieval subsequently succeeds. There is no five-call total per row.
Only fetched pages from configured trusted origins can support the label.

**Input:** Selected original commands, labeling rules and mapped inference settings.
**Grounding and finalization:** `maximum_grounding_turns` counts full grounding
iterations (default 5), not provider calls. A mixed response runs retrievals and
ignores finalize; malformed nonterminal responses still spend an iteration.
A row not already finalized gets one finalize-only invocation after the grounding
iterations, or immediately when the limit is zero.
**Output:** A complete `LabelingAttemptsTable` with exact evidence, transcripts,
and explicit failures. Malformed or unsupported outcomes cannot become labels.
Stop scheduling a subrisk at 250 distinct eligible all-high labels and record quota
deferrals. Plain transport calls the configured model directly; guarded transport
also requires capacity admission. Completed successful rows are resumable only
within a matching failed-step retry lineage.
""",
    "proposed_annotations": """
**How it works:** The current labeling-attempt table is validated, and only successful
outcomes are decoded into complete command labels. Each label retains its own documentation
and original inference reference. Grounded rejections and context-dependent needs_review
labels remain inspectable; failed attempts cannot enter this projection.

**Input:** Current labeling attempts, the target category, risk routing patterns, and allowed class and severity names.
**Goal:** Supply complete, validated proposals to exact deduplication and eligibility.
**Why:** Retrieval or protocol failures must not masquerade as accepted or rejected labels.
**Output:** `ProposedAnnotationsTable` with original evidence, category, risk, severity, class,
four confidences, rationale and citations. This projection runs no inference and creates
no human approval. Invalid identities, routing or evidence fail validation.
""",
    "labeling_failures": """
**How it works:** Failed outcomes are selected from the same current labeling-attempt
table that supplies successful annotations. Original commands, failure reasons and
evidence references are retained without manufacturing taxonomy or confidence values.
Inspect the attempt evidence to distinguish a terminal provider error from missing
documentation or invalid model output. A recovered provider error is recorded with
the attempt; it does not by itself put a supported label in the failure table.

**Input:** The current complete labeling-attempt table.
**Goal:** Make unsupported and failed labeling attempts visible for audit and targeted repair.
**Why:** A smaller review queue must not hide missing labels or unsupported confidence.
**Output:** `LabelingFailuresTable`; these rows are excluded from deduplication, review
admission and release. An empty failure table is valid. Malformed failure records fail
validation; capacity pauses remain execution state, not failed command judgments.
""",
    "deduplicated_annotations": """
**How it works:** The mapped policy determines whether plain commands are compared
literally or with repeated spaces and tabs collapsed. Quoting and shell syntax always
require a literal match. The command, annotation, context and documentation must all
match. The highest source weight wins when weights differ; ties keep the first row.
Each excluded duplicate links to its survivor.

**Input:** Supported proposals with their evidence, and `map_deduplicated_annotations_config`.

**Goal:** Remove only proven exact normalized command duplicates before release selection.

**Why:** One category release must avoid exact duplicates without erasing meaningful command or label differences.

**Output:** `ProposedAnnotationsTable` of retained records with linked duplicate-to-survivor provenance
and exclusion reasons. Normalization preserves shell semantics, quoted text, flags, operands,
substitutions and meaningful context/label disagreements. Ambiguous similarities remain for review.
Fuzzy matching, resource renaming, safe-pair construction and model-conditioned deduplication are excluded.
""",
    "category_eligible_annotations": """
**How it works:** The deduplicated labels are filtered by the configured category:
rejected labels, other-category assignments and low category confidence are excluded.
Target-category rows with medium or high category confidence are retained, along with
their other confidence values for release selection. Excluded identities and reasons
are recorded separately, so an empty result is explainable rather than padded.

**Input:** Exact-deduplicated annotations and the target category ID.

**Goal:** Keep relevant category labels with medium or high category confidence.

**Why:** Unrelated commands and low-confidence category assignments must not enter final review or release.

**Output:** `ProposedAnnotationsTable` retaining target-category, non-rejected rows with medium/high
category confidence. Excluded identities and reasons are preserved in `category_exclusions`
and the category-exclusions.json receipt; original rows remain in deduplicated_annotations.
An empty result is valid. Invalid input schemas fail; no inference or human decision runs here.
Labels with any medium/low confidence are excluded at release.
""",
    "dataset_release": """
**How it works:** Release documented, category-eligible accepted labels only when category, risk,
severity and class confidence are all high. Apply the per-risk caps to these rows. Each row
retains its machine provenance and has human_reviewed=false. Uncertain labels remain available
in the independent audit table; no audit decision is required to build this release.
""",
}


class DescribedAsset(Protocol):
    @property
    def key(self) -> AssetKey: ...

    def replace_attributes(self, *, description: str, group_name: str) -> AssetSpec: ...


def describe_stage(spec: DescribedAsset) -> AssetSpec:
    stage = spec.key.path[-1]
    qualified = "/".join(spec.key.path[1:])
    if qualified in DECLARED_COLLECTION_DESCRIPTIONS:
        return spec.replace_attributes(
            description=f"**How it works:** {DECLARED_COLLECTION_DESCRIPTIONS[qualified]}",
            group_name=BRANCH_BY_NAMESPACE[asset_branch(spec.key.path)].group,
        )
    if stage in FINALIZATION_DESCRIPTIONS:
        return spec.replace_attributes(
            description=f"**How it works:** {FINALIZATION_DESCRIPTIONS[stage]}",
            group_name=FINALIZATION_GROUPS[stage],
        )
    return spec.replace_attributes(
        description=DESCRIPTIONS[stage].strip(),
        group_name="configuration" if stage == "category_rules" else FINALIZATION_GROUPS[stage],
    )
