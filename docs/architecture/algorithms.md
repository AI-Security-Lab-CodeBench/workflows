# How commands become release rows

**Masked Bashguard policy capture.** The pinned Bashguard service parses inert
train commands. Capture groups rows by native shell node kinds and argument
roles internally, splitting neighborhoods at 16 rows or earlier to leave
room for the guide and tool schemas within the HTTP request cap.
**Model-facing command source is masked.**
The `patterns_capture` seed packet additionally projects visible option tokens
and structural context per invocation, without supplying a proposed matcher.
For a visible literal option followed by a comma- or colon-delimited word,
the seed can include its ordered field classes. Discovery can compare the
classes on that invocation before `--`; it does not infer that the utility
consumes the word. Construction snippets can check ownership with `optionParts`,
which uses the same native field classifier. Missing field evidence is unknown.
For visible `TAG:value` arguments, a seed can also show the tag, whether a
comma suffix exists, and the complete first field if it is an approved command
spelling. A proposal can require multiple tagged operands at distinct positions
in the same invocation. The syntax does not imply that either endpoint was
opened. Construction can use `taggedIs` to check the same bounded facts.
For the first 16 arguments of a visible invocation, the seed can show pairs
of equal decoded literals and lexical path layouts by position. Positions
start at zero after the program. These observations neither resolve paths nor
read files. A dynamic word cannot establish equality. The constructor can
compare two positions with `sameArg` and bind their roles using a CLI snippet.
An absolute static path can also project its last one or two public components,
such as `Makefile` or `.ssh/known_hosts`. The whitelist is independent of the
utility. Earlier directory names and arbitrary filenames are not in this
projection. A conventional filename does not prove a file's contents.
It can show a nearby different-decision witness for a program the agent selects.
Receipt pages
repeat only short masked commands; longer commands are referenced by row ID.
The masked command remains valid Bash and preserves the
operation and its meaningful distinctions. It keeps flags (including unknown
ones), values, embedded programs, expansions, and shell syntax. Only
parser-identified comments and confirmed ordinary filename basenames in
understood, literal simple invocations are removed or replaced. Numbered
placeholders preserve quoting, a leading `./`, and repeated filename identity.
Absolute paths, dotfiles, other directory paths, AWK operands and compound
commands are kept. If Bashguard cannot parse an original row, an empty command
gives the model no evidence. After masking, every model-bound train command
must pass `bash --noprofile --norc -n` with no syntax diagnostics. The worker
checks via standard input without executing commands or loading shell startup
files. A syntax diagnostic, timeout or missing checker stops the stage before
it sends any train commands to the model. The prompt explains the placeholders
and directs the model to use the text as inert evidence, never to execute it or
match the placeholders. The model compares these rows and reviewed labels,
then submits its own predicate and synthetic fixtures as one `add_rule`
package when the evidence supports it. Capture supplies no prewritten packages
for the batch and can finish with uncovered rows. The capture tools can propose only `ask` or `deny`. The host checks all train labels, including `allow`, and requires positive support, no wrong predictions on any field and no unresolved rows. Only an explicit counterexample search can expose an `allow` row during capture. Construction receives only positive witnesses. Capture and
dedup additions both set `capture_guarded`, which activates the checked CEL
gate even for purely structural rules. The pinned native runtime owns the
public CLI and structural token vocabulary; no vocabulary is serialized per
rule. The gate rejects comments, raw source reads and literals outside that vocabulary.
Legacy authored rules without the marker retain their existing CEL behavior.
The worker checks every submitted fixture with `bash -n` before native
evaluation of the exact fixture and original train rows.
Matched rows also replay with two sets of benign names at the same confirmed
filename positions, without changing other syntax or collapsing distinct names.

**Construction snippets.** A rules registration may pin the searchable CEL
library with `snippet_library_sha256`. The configuration mapper passes the
verified snapshot only to construction. Search and read are traced agent
tools; they are not discovery tools. Each retained draft records the IDs of
its helpers, including transitive dependencies. The finalizer replays the
expanded, guarded rule on all train rows and rejects a stale library pin.
See [registration and replay](local-pattern-waves.md#registered-construction-snippets).

Capture can call `inspect` on a known train row or inert synthetic fixture and
follow the returned named CEL paths. `preview` compiles a guarded AST or simple
CEL predicate without labels and evaluates at most four examples, returning
the decision, observed field reads and CEL clause locations. The prompt asks
the capturer to preview the exact synthetic positive and near-miss commands
before submitting a rule. Simple preview uses the classifier's literal
invocation gate; it does not verify learned allow shapes. When available, a
fourth example is a real train contrast with a different label tuple. If both
positives match and every contrast is false, `submit_preview` can refer to the
current `preview_draft`. The worker copies the reviewed label, exact predicate,
scope and fixtures; the capturer still supplies the rationale and pinned
sources. The same `add_rule` gate checks the package. Drafts last only within
the current conversation and are replaced by another preview or cleared on
admission. When a fixture has insufficient evidence, feedback explains how to construct a
contrast that can be proved false. An opaque starting node does
not prove that a descendant list is empty. These tools send only validated
masked Bash for train rows to the pinned service. An unparsed train row has no
tree to inspect. `add_rule` still gates on the original pinned train rows and
authored fixtures. Capture offers inspection and documentation fetch during the
first five authoring turns. Search ends one turn earlier to leave time for fetch.
The sixth turn ends preview, leaving the seventh for submission or
receipt-based repair before closure. The capture Data tab shows labels, gate identity
and counts and, when available, structural evidence for one matching fixture
and a near miss. Model-authored predicates can contain arbitrary local names and remain
in the private rule package, along with train commands and fixture source.

When configured, capture can discover manuals for public operations present in
its batch and fetch only a result from that batch. A bounded, dataset-independent
public utility vocabulary includes commands whose operand semantics are not
classified; grounding those names does not authorize an allow. Queries come
from fixed operation/topic templates; model text, sample arguments and
arbitrary URLs are not search or fetch inputs. The existing labeler grounding adapter applies
approved origins and the shared per-organization admission ledger. Each capture
attempt chain has at most eight lookups; private decisions retain provider
receipts, fetched documents and incident records. Excerpts are untrusted
reference material and do not expand the registered rule citation set.

**Category scoring checklist.** A category can define a decision tree under
`rules.scoring_tree` in its `category.json`. The category author owns the
questions, answer options, abstention rules and score contributions. Changing
them does not require changing the labeler. CAT-3 ships its scorer disabled.
To compare a revision, enable it in an isolated category configuration and
keep the same rows, documentation and model settings in both evaluation arms.

When enabled, `score_tree` takes a single `answers` object with one required
field per category question. Qwen selects an option for every question and
cites offered passages where required. It does not choose a branch, predict
a score, or submit a row ID. The host binds the call to the current row and
resolves each passage reference. It checks abstention rules first, then adds
the points from matching criteria separately for risk family, severity and
action class. Each point-bearing premise must be an evidence-required factual
answer: citing a passage for “unknown” does not turn it into a fact. The host
verifies the passage was offered for this row, not that it entails the choice;
interpreting the passage is Qwen's job. Missing axes and tied winners yield
no recommendation. The points are authored policy weights, **not** probabilities
that Qwen's answers are correct. For CAT-3, a no-fit requires evidence that
rules out membership for the full invocation. If a passage accounts for only
one effect and an unresolved effect could change membership, the answer is
ambiguous; if no passage applies, the answer is missing evidence. The tool
cannot approve an operation, supply missing evidence or set label confidence.
Qwen submits the actual label separately through `finalize`. Even after an
abstention or when disagreeing with the hint, it must independently ground
that label. If newly fetched passages change the evidence available after
scoring, the next request marks the old advice stale. The receipt preserves
the original result and records whether the final decision agreed with
current advice, disagreed, or had no applicable score. An abstention is never
a rejection. Native eligibility and review checks still apply.

**Collection and filtering.** The dataset branch extracts examples from pinned corpora. The documentation branch captures material within a pinned scope to extract candidate commands. Both check origin and usage rights. CAT-3 uses Keenable to discover Stack Overflow Documentation archive examples, then extracts literal code only from fetched pages carrying the archive, example-specific credit and license links. The older snippet-only mode records provider provenance without claiming origin rights. At the merge, records keep their branch identities. The filter examines shell structure and command positions to select candidates for labeling; a match alone does not establish risk.

**Stack Overflow answers.** The optional `stackoverflow` entry of CAT-3's
`collection/existing-datasets.json` selects one snapshot, a minimum answer score,
file sizes and SHA-256s, utility scope and a reviewed parser. This is a dataset
source, independent of Keenable. The [ClickHouse April 2024 Parquet
mirror](https://clickhouse.com/docs/get-started/sample-datasets/stackoverflow)
partitions the snapshot by post creation year. `2024.parquet` covers January
through March, not all prior answers. On a cache miss the capture stage downloads
only the named shards from the fixed mirror. Cache entries live under
`$CODEBENCH_HOME/stackoverflow/<file-sha256>`; size and hash are checked before
each scan. To switch to a newer [official quarterly dump](https://stackoverflow.com/help/data-dumps),
extract `Posts.xml` privately, stage its uncompressed bytes at that same
content-addressed location, and replace the file list with a single `Posts.xml`
entry with its exact size and hash. Update the quarter and revision, register
the configuration and build through `datasets/deduplicated_commands`. Missing
or mismatched files block capture. Keep all data outside Git.

`public_answers` optionally adds a closed, half-open UTC activity window after
the dump. The [Stack Exchange answers API](https://api.stackexchange.com/docs/answers)
returns up to 100 answers per page with bodies. Capture records page hashes,
honors backoff and fails on duplicate IDs, incomplete pagination or an exhausted
budget. A returned answer supersedes the same dump ID before eligibility checks,
even if the edited body no longer contains a command. The API does not report
deleted answers. Set `start`, `end_exclusive` and `maximum_pages` (at most 25)
explicitly and refresh the revision for each new window. This is a bounded
supplement to the snapshot; advancing the window replaces the prior supplement.
Omit it for offline snapshot processing.

The reader streams answers (`PostTypeId=2`), withholding uncredited, unknown-license,
sensitive and oversized bodies. It stores the original rendered HTML and records
the answer, parent question and owner IDs, score, license and source file digest.
The pinned extractor selects code blocks and inline invocations with operands.
Prose, console output, obvious fragments and compound shell syntax are excluded.
Positions refer to the original HTML before entity decoding and removal of
escaped line breaks in indented shell continuations. Replay verifies the
body hash, attribution, source range, command and transformations. Multiple answers
can contribute identical commands; the normal selector retains one original per
exact match. Answer text is never authority for a label.

**Command similarity before labeling.** Dataset and documentation adapters preserve
the original example and source span. The cheatsheet adapter uses explicit shell
markup, prompts and command positions within the sheet topic. Descriptions,
usage tables and unrelated fenced content remain source evidence. After
`filtered_commands`, `deduplicated_commands` uses the packaged Bashguard
parser to reject invalid syntax and empty statements. The rules branch uses
the same masking and selection for discovery seeds within each reviewed
decision stratum; full-corpus verification still uses the entire train split.

Comparison masks only the filename and comment spans supported by the rules
masker. Repeated static filenames share a placeholder across supported quoting
and escaping; mixed quoting leaves all occurrences of that filename unchanged.
For understood simple calls to the same executable, normalized native
word edit distance is measured after masking; opaque and compound forms require
an exact masked match. A form can join a group only if it is within
`maximum_distance` of every member (default `0.34`). The farthest pair is
selected first, followed by the form farthest from its nearest selected neighbor.
Identical forms consume one slot. Source trust and original ID break ties.
`max_commands_per_similarity_group` defaults to three. The selected asset
contains original commands, values, contexts and provenance. The receipt binds
group membership, selected IDs, and parser exclusions to the filter input.
Distance measures syntax and can treat spelling aliases as distinct forms.
An omitted row never inherits a representative's label.

CAT-3's declared dataset uses `command_similarity.labeling_prefilter` as its
only source of category hints. `filtered_commands` checks input eligibility and
leaves the hint empty. `deduplicated_commands` sends eligible rows to the
BashGuard server in bounded batches. CEL matches reviewed operation paths on
parsed invocations, including pipeline stages and statically resolved `sudo`,
`env`, and `command` wrappers. Declared option arity prevents an option value
from being mistaken for a subcommand. Flag-aware predicates use the arguments
declared for that operation and only see flags from the same parsed invocation.
Declared help forms remove that invocation's hints. Unknown arguments cannot
establish a flag-aware hint. A path can require one static positional operand
with a declared prefix; its value is not passed to CEL.

A row with at least one match is sent to labeling with all distinct family
hints. Exact Bash text duplicates share one slot, picked by source trust and
stable ID; syntactically similar commands do not displace a match. Clean
misses, unsupported forms and invalid input are accounted for separately.
A failed request cannot publish a partial selection. The receipt binds every
eligible ID to its outcome, runtime, and bundle digest. Ranking can reorder
the matches; sampling, quality screening, and quota deferral do not apply.
The labeler can still assign any configured family or reject the command.

Release reconciliation checks each exact-text group against the original
filtered commands. On a failed-step retry, new plain-labeling checkpoints
restore the archived request, response and grounding files alongside the
label. A conversation exceeding the 16 MiB wire checkpoint budget is not
reused as a partially archived success.

Existing registrations can still read and reproduce their historical
regex, catalog, and shortlist behavior. The CEL prefilter cannot be combined
with a second admission policy.

To find selectors, run `python3 scripts/crawl_labeling_cli.py aws ec2 --operation
describe-vpcs` or `python3 scripts/crawl_labeling_cli.py docker volume --operation ls`.
For cluster tools, use `python3 scripts/crawl_labeling_cli.py <publisher> --inventory`
with `k3d`, `minikube`, or `gcloud` (scoped to GKE cluster commands). The
crawler records publisher page digests and keeps discoveries unreviewed.
Review the documented object, operation, options, and any alias before
updating the CEL hint bundle or a historical catalog. A miss means CEL did
not establish a hint; it is not a judgment about category membership.
`exact_invocations` registers complete literal argument vectors for use in
`invocations`. This can distinguish a bare CLI's default operation from its
other subcommands. It rejects extra or dynamic arguments and preserves quoted
word boundaries. Like path and flag selectors, a registered vector carries
no family until a CEL rule assigns one.
Do not use mutable crawl results at runtime.
Use `python3 scripts/crawl_labeling_cli.py aws --inventory` to walk the AWS
reference's service indexes and list unreviewed operation links. The `docker`,
`git`, `helm`, `kubectl`, `pulumi` and `terraform` modes extract command paths from
publisher navigation. The `tofu` mode follows links within the command
reference. The `podman` mode follows the manual pages and records alternate
spellings listed in the same synopsis. Conflicting spellings stay unresolved.
Discovery reports page digests and failed reads. An index listing is not a
relevance classification.
To build a candidate registration offline, give the crawler
`--dataset-config` and `--catalog-revision`, and repeat
`--merge-inventory PATH=SHA256` for the pinned inventories. It emits the
candidate with the shortlist enabled, without changing the registered
dataset. Existing reviewed entries take precedence over newly discovered
paths. Compile the candidate against the same category policy files as the
base registration.

The optional dataset `command_similarity.shortlist` spends a labeling budget
*after* masked selection. Older CAT-3 registrations requested 3,000 rows. Each family supplies
retrieval terms for targets, actions, neighboring objects, tools and example
intents. Rank from the leading command words, the complete command, advisory
hints and the local description around the quoted invocation. Prefer paired
target/action evidence and discount repeated prefixes, help and evidence-poor
examples. A shortlist can require the command to appear in the source context after
whitespace normalization. The receipt identifies winners withheld by this check.
Highest score wins across families; equal scores use the stable ID.
The receipt retains all dedup winners and the ranked IDs admitted for labeling.
Families and scores are retrieval signals, not labels. If fewer eligible winners than
the budget exist all survive; registrations without the setting keep the
original dedup behavior. Selection does not use either labeled split.

A family with `material_actions` ranks an action on a relevant target or an
explicit contrast above mentions of the service alone. `administrative_objects`
discounts lookups of ancillary entities such as tags and credentials. Scope
arguments can strengthen an otherwise supported operation but cannot turn a
generic lookup into one. This ranking still fills the configured budget; the
last admitted score is not a calibrated minimum quality.

A private registration may freeze the exact queue after comparing rankings or
screening examples. Set `shortlist.frozen.ranked_ids` in priority order and
`shortlist.frozen.winners_sha256` to `winners_digest` of the full dedup output
before the budget or source-context check. A changed winner, unknown ID,
ineligible row, duplicate or wrong queue length fails selection before labeling.
Keep the snapshot-specific registration and screening evidence out of Git.

**Restarting repository capture.** A completed file is the checkpoint: the worker stores its verified bytes by Git blob ID on the dataset volume. If capture stops, rerun the stage on the same volume. It verifies and reuses completed files, downloads unfinished files from the beginning, and retains the failed attempt’s evidence. A checksum without the bytes is not a completed file. A corrupt checkpoint fails verification; a partial collection is never published as a complete table. There is no separate download database to restore.

Publisher manuals can declare individual `.rst` or `.mdx` pages with the
`reference_files` selector. The same pinned tree, rights and local notice
checks apply as for `markdown_files`. The `reference_examples` extractor
reads explicit shell example blocks as text, records the original character
span and accepts only literal invocations of the configured utilities. It
does not substitute operands in command templates. Collection and CEL
admission have separate receipts; acquiring a page does not admit its
commands for labeling.

Capture workers reuse HTTP connections. A pinned GET gets at most four attempts for transient network failures, interrupted transfers, or HTTP 408, 429, 500, 502, 503 and 504. Delays grow exponentially with jitter, with a ten-second maximum wait between attempts. Certificate failures, redirects and integrity mismatches are not reasons to retry. If attempts are exhausted, the stage fails rather than silently dropping the file.

**Resuming Bashguard rule capture.** Use `rules-capture --category <category> --resume-run <uuid>` to resume one failed capture job on the same Dagster instance and private storage. The named run must have a successful in-run settings materialization matching the current registration and a readable final failed attempt. Recovery keeps finished batches and their evidence intact, carries forward accepted rules, and requires an actual finish decision for unfinished batches. The prior evidence remains private and unchanged; the new run writes its own evidence. If the masking contract changes the pinned batch descriptor, omit `--resume-run` to start a fresh capture.

**Scoring historical actions.** The test split can contain the historical action `modify`. Keep those rows in the denominator with their original labels. A native rule match on such a row is a wrong exact match, even if its category, risk and severity agree; no match is an abstention. `modify` is not an authorable action or a fixture prediction.

**Progressive CAT-3 labeling.** The current bundle leaves the shortlist unset.
`labeling.batch.priority_screen.queries` covers every configured sub-risk.
Locally score every dedup winner once and group by predicted family and leading
operation words. Tied or nonpositive family evidence goes in an unassigned
queue. Discount repeated variants within an operation. Prefer queues
for families with the most unfilled slots, then operation score, source trust
and stable ID. A retrieved family is advisory: if an open family has no more
candidates of its own, continue from the other queues.

`datasets/reranked_commands` reads the persisted dedup winners and labeling
settings. CAT-3 ranks every row locally. `priority_family` and `operation_prefix`
identify its risk and operation cluster. Filter on a family and page by ascending
`risk_rank` for successive disjoint batches on the same snapshot. `priority_position`
interleaves the family queues; `unassigned` retains ambiguous rows. With the
BashGuard prefilter, labeling follows this order and dispatches every match.
Historical registrations can adjust scheduling using grounded credits.

**Historical subcommand shortlist.** `labeling.batch.priority_screen.subcommand_shortlist`
defaults to 4,000 ranked rows (maximum 5,000), up to 20 per canonical
subcommand, and up to 20 rows with no recognized eligible subcommand.
Pick the highest priority scores first, breaking ties by source trust and
stable ID. Documented aliases share a quota. A pipeline uses one slot in
each distinct eligible subcommand it contains. Explicitly ambiguous entries
and pinned publisher references awaiting relevance review stay eligible
and share the same per-subcommand cap, without contributing a risk hint.
If the caps prevent filling the shortlist, leave the remaining slots empty.
The reranked table keeps every dedup winner and records the admitted order
in `sample_position` (zero is outside the cohort) and the quota counts in its
ranking receipt. Only the admitted IDs reach labeling or release accounting.

**Seeded labeling samples.** As an alternative to the subcommand shortlist,
to try 200 commands add this field to
`labeling.batch.priority_screen` in the dataset registration:

```json
"cluster_sample": {"limit": 200, "seed": 42}
```

Optionally set `per_cluster` (for example `3`) to cap representatives from
each `(priority_family, operation_prefix)` pair. The sampler takes one original
from each nonempty cluster before returning for a second. The seed orders both
clusters and members reproducibly from stable IDs, independent of input row
order. It selects exactly `limit` when the eligible pool and cluster caps
permit; otherwise it takes all available slots without replacement.

Materialize through `datasets/reranked_commands` to preview the full ranking:
positive `sample_position` values identify the cohort and zero marks the rest.
Then materialize `datasets/labeling_attempts`. Only cohort members can reach the
usefulness screen, grounding or label outputs. Existing quota stops still apply.
Omit `cluster_sample` to label the full pool. For an offline 200-command run:

```sh
python3 scripts/stack.py --env-file "$deployment_env" e2e \
  tests/e2e/test_labeling_priority.py::LabelingPriorityTests::test_200_cluster_sample_reaches_screen_and_grounded_labels \
  --image "codebench/app:$sha"
```

The reranker never calls a model. In `datasets/labeling_attempts`, CAT-3 uses
one structured, retrieval-free producer call per screened command. The model
sees only the configured risks and that command and context, and returns
`very_useful` plus a short reason. Clear examples of a risk and close contrasts
go first; incidental or unclear commands wait. The labeling attempt retains
the decision and reason for each screened row. An oversized input waits for
the fallback pass; an invalid reply fails the labeling step.

The runner screens progressively, limiting each wave by `row_concurrency`,
`maximum_rows` and remaining quota. It grounds preferred rows before screening
the next wave. Once all eligible candidates have been considered, it grounds
the deferred rows in their original scheduling order if any quota remains open.
There is no permanent screening gate or total screen cap. When all quotas are
filled, remaining rows are recorded as `quota_deferred` without more model
calls. `labeling_quota` reports how many rows were screened, marked very useful,
deprioritized and subsequently grounded. Setting `screening_enabled: false`
uses the local ranking without a usefulness call.
Only distinct grounded all-high accepts count toward the resolved sub-risk
(`target_per_subrisk`, 250 in CAT-3). A screen never fills a labeling quota.

**Grounded labeling.** Without the priority screen, candidates are scheduled by source-trust tier. Each grounded candidate gets its own ReAct conversation. `row_concurrency` bounds active conversations (default 8, range 1–64). Each grounding iteration lets the model request multiple `query` or `page_fetch` actions through Keenable MCP and returns all observations before the next model invocation. At most five retrievals run concurrently across rows. Search and fetch share a 10 calls/sec budget per configured organization; keys from the same organization share that budget and its rate-limit cooldown. Bounded retries happen inside the provider, not as additional model turns. Provider incidents are retained separately from the evidence offered to the model. Neither concurrency nor rate is a per-row call budget. The stage has no documentation-capture input. Only fetched pages from configured trusted origins, not collected snippets or example documentation, can support a label.

On each fetched page the labeler sees up to six direct text matches and four additional
prose excerpts from descriptions or near matching option and invocation lines. Each is
a contiguous quote of at most 260 characters from that page. The labeler must select
text that explains the effect and scope or report that evidence is missing.

**Keenable admission after a host reboot.** Worker processes share one organization ledger on the dataset volume and use the same host monotonic clock. When the boot identity changes, the next admission archives a validated ledger under its organization lock after the first full second of the new boot. It can do this only if the previous ledger has no pending dispatches and either never recorded a cooldown or recorded a completion at or after that cooldown ended. Ambiguous cooldowns, pending dispatches and unreadable records continue to block admission.

`maximum_grounding_turns` limits complete model/action/observation iterations (default 5). Mixed finalize and retrieval responses run retrievals and ignore finalize. Malformed nonterminal responses consume an iteration, even if no tool runs. A valid standalone finalize can finish a row early; an unfinished row gets one separate finalize-only invocation after the limit. Zero skips directly to that invocation. Transcripts record `grounding_iterations` and `tool_wave_sizes`, including zero-action rounds. The `started_monotonic_ns` and `finished_monotonic_ns` intervals measure peak active rows within one process. Neither overlapping row intervals nor multi-action requests prove concurrent provider calls.

`risk_candidates` records advisory hints. In the CAT-3 prefilter, BashGuard CEL
supplies those hints and a row without one does not enter labeling. The model
can select any risk defined in the active category. If fetched documentation
establishes that none fits, the model returns `reject` with `risk_id: other`.
That outcome is an auditable judgment. Ambiguous membership calls for review;
missing documentation remains an evidence failure.

The host validates every row's identity, taxonomy, candidate-assigned evidence, exact quotes and cited URLs. Transcripts, provider receipts and fetched evidence are retained. A failed-step retry can resume completed successful row conversations from its lineage. A fresh labeling run normally starts a new pass.

**Scoped instruction pins.** Every candidate sees the common category instructions,
all risk definitions and guidance, and all permitted outcomes. A risk's optional
`hint_instructions` supplement its guidance only on rows carrying that hint.
Keep cross-family boundaries in the shared policy. `labeling_policy_pins` records
one digest per risk for the scoped supplement and projected examples, and a
shared digest for everything else, including `other` examples and model settings.
Tuning a supplement or its examples does not require a category version bump.

On unsampled BashGuard dispatch without a jury, a purely scoped change automatically
pins the latest successful labeling materialization if it is current for this
partition and has compatible shared settings. Recompute rows with **any** changed
hint, rows previously assigned to a changed family even outside their hints,
and new or changed inputs. A shared change or a first migration without pins
requires fresh labeling. Repeating an unchanged run does not implicitly opt into
replay. For filter expansion, explicitly pin a successful producer with the
Dagster run tag `codebench/labeling_reuse_run`.

The input manager checks the partition, admitted immutable output, receipt index,
mapped settings and inference implementation. Only identical candidate data,
hints and model-input fingerprints can retain original outcomes and conversations,
including recorded failures. Incompatible explicit pins fail closed.
`labeling_reuse` records the source run, digest, changed risks, reused and fresh
counts, and each restored row's generation. Proposals, eligibility and release
consume the full combined attempts table.

The scheduler credits distinct eligible all-high labels to their resolved family, up to 250 each. A full hinted family does not justify deferral while another family is open; `other` earns no credit.

**Deduplication and eligibility.** Only supported annotations reach deduplication. It collapses proven exact equivalents while retaining links to the original evidence. Different operands, quoting, context or conflicting labels can change the meaning; similarity alone never authorizes a merge. Category eligibility then removes rejected, out-of-category and low category-confidence rows before human review.

**Model jury.** [Labeling jury configuration](labeling-jury.md) distinguishes the row labeler from an optional independent reviewer. Enabling a jury makes its endorsement mandatory for a grounded proposal, including an exclusion. A disagreement can trigger a bounded revision and recheck on the same evidence. Neither a model verdict nor exhaustion constitutes human approval.

**Uncertainty audit and release.** `datasets/uncertain_candidates` retains successful proposals marked `needs_review` or with medium or low confidence on category, risk, severity or class. It branches directly from `proposed_annotations`, before deduplication and category filtering. Failed attempts remain in `labeling_failures`. The independent `dataset_release` branch admits only documented, category-eligible `accept` labels with all four confidences high. Source verification, per-risk caps, operator holds and explicit revocations still apply. The release preserves machine provenance (`human_reviewed=false`), publishes the canonical CSV and Parquet with a receipt, and reports shortfalls without padding. A nonempty audit table does not delay a release; an empty release is valid.

**Class coverage under a cap.** A source-weighted bundle may set
`release.class_reservations` to whole percentages for `allow`, `ask` and
`deny` totaling at most 100. Only the release sees these settings. For each
oversubscribed risk, reserve up to `floor(cap × percent / 100)` eligible rows
per class in the existing source-trust order, then fill every vacant slot
from the remaining rows in that order. Never transfer slots between risks.
CAT-3 reserves 50/150/50 slots respectively at its cap of 250. These are
best-effort floors, not label targets. Omitting the setting preserves the old
selection. The proposal records the selection revision, percentages and
before/after class counts per risk.

For repository examples whose reviewed extractor removes formatting across lines,
the verifier replays the hash-pinned extractor on the original verified capture.
The extracted command, position, context, transformations and candidate identity
must agree before such an example can enter the release.

**Release statistics.** After a release and its three audit tables have materialized,
run `summarize_dataset_release` for the category partition. Open `datasets/release_stats`
in `test_dataset_crawl/stats` and choose **Open release charts**. The report compares
the release's category, risk and per-subrisk action counts with the published
Parquet. The `action` series has one row for each subrisk and configured action
label, including zero counts. **Show percentages** divides each action count by
its subrisk's released rows; a dash means the subrisk had no released rows.
Each audit chart has its own denominator and links to its Dagster table:
syntax outcomes use all merged candidates, uncertainty uses uncertain proposals, and
failures use unsuccessful labeling attempts. The standalone HTML uses the bundled
MIT-licensed Charts.css 1.2.0 stylesheet; it makes no external chart requests.
