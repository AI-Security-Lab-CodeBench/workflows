# CodeBench pipeline architecture

### Inspecting a run in MLflow

Open the [local MLflow dashboard](http://localhost:5000), select the **CodeBench**
experiment, and open **Traces**. A completed Dagster run appears as one trace.
The **Input** and **Output** previews show the job name and execution status,
not the job's actual inputs or outputs. Find `capture_rules` and check its Dagster run ID
to distinguish rematerializations of the same partition. Expand the step,
then a numbered agent invocation and **Cycle #1**. Under `complete`, select
**LLM: chat_completions** to inspect an individual model call. Under `tools`,
select **Tool: …** to see which tool ran, when, and for how long. If one model
turn dispatches several tools, they appear separately under the same cycle.
The next `complete` starts a new cycle; the adaptive discovery planner uses
`choose` and `search` instead. Steps that never invoked an agent have no cycles.

A node visit is not proof of a call. Historical traces recorded before
call-level instrumentation have no call leaves; opening an old trace or
retrying its export cannot recover those measurements. Inspect a newly
executed run for the detailed hierarchy.

For payload tracing, set `CODEBENCH_TRACE_PAYLOAD_DIR` in the private pipeline
environment for **both** workers, to a directory on their shared dataset
volume (for example `/var/lib/codebench/datasets/trace-payloads`). Enable
this only for a tracking server whose readers may see the underlying data.
This is a content disclosure setting, not just a logging verbosity setting.
It is off by default.

On a newly executed **LLM: chat_completions** leaf, open **Inputs / Outputs**.
Inputs are the outgoing application request, including ordered messages, model,
offered tools and generation options when sent. Compare successive calls to see
which prior messages survived a context reduction. Outputs show the provider
response or an explicit error/omission; token usage is only available when the
provider returned it. For capacity-admitted calls, **Attributes →
`codebench.context_window`** gives the tokenizer's prompt count, effective
context limit and requested output-token budget. Plain requests do not
invent a context-window limit. These are client-visible messages, not the provider's
hidden context, model thoughts or an estimate of tokens. **Tool: …** leaves
show the arguments and return value for that dispatch. Compare the tool-call ID
with the assistant message and the following request where the protocol supplies
one. **Attributes → `codebench.call_summary`** retains the execution and business
outcomes. The graph and cycle outputs remain summaries rather than copies of
every payload.

Dagster INFO records contain only content digests, not the payload bodies.
The observer resolves those digests from the shared directory, verifies them
and sends the JSON to MLflow. Restrict access to **both** stores and include
both in retention decisions. A missing or corrupt payload is marked unavailable,
not reconstructed. Clearing the worker copy does not erase an already exported
MLflow trace. Transport credentials are not call inputs. Sensitive content may
be redacted or withheld; arbitrary user text is still sensitive. Old traces have
no recoverable payloads.

To check the view without spending provider quota, use the synthetic trace
job from the running release. This explicitly writes one `flow_trace_qa`
run to Dagster; it does not materialize pipeline assets:

```sh
docker compose -p codebench --env-file "$deployment_env" exec -T \
  -e PYTHONPATH=.:tests webserver python -m tests.e2e.test_flow_trace --deployed
```

Find the printed `CODEBENCH_TRACE_QA_RUN_ID` in **CodeBench → Traces**. For
the rules agent, expand `learn_rules → rules_capture #1 → Cycle #1`, then
inspect the `complete` and `tools` branches side by side.

Dagster is the source of truth while a run is in progress. The trace observer
reads persisted events after termination; it does not run assets, enable
materialization, or make an MLflow outage a reason to repeat a model call.
Select a **Cycle** to see its actions and observed results; select a tool
leaf for its own outcome. An accepted rule ID identifies a rule the learner
actually accepted, not just one the model proposed. A rejected action can
be followed by a successful cycle in the same run.

For the persisted result, select the producing **step** or the **run root**
and open **Inputs / Outputs**. Rules runs report their materialized assets,
partitions, available digests and counts. Evaluation reports exact matches,
wrong matches, abstentions and evaluator errors separately: a successful
Dagster run does not mean the rules matched every test row. When payload
capture is disabled, inspect the authorized pipeline evidence for row content.
The `mlflow_run_trace_projection` sensor checks for terminal runs at a minimum
interval of 15 seconds. Its first tick starts a new observation window; it
does not backfill runs from before tracing was enabled. A failed delivery
keeps the unacknowledged run pending. Run and span IDs remain stable on replay.

For independent category-partitioned imports that do not run collection or labeling,
see [Loading pinned train and test splits](split-loading.md).

### Teaching Bashguard rules

The `dataset_load` group contains the `train`, `test`, and `dataset_merge`
subgroups. `codebench/full_dataset` bundles the train and test members, which
retain their separate asset keys and partitions. Rules use only `test/merged_rows` for development and evaluation.
This is same-snapshot performance, not independent holdout accuracy. The rules
jobs do not select train, collection, labeling or review.
The `rules` group contains sampling, patterns, construction, finalization,
and evaluation subgroups.

| Stage | Data available | Decision |
| --- | --- | --- |
| `rules_test_sample` | Complete test merge | Select private, stratified discovery seeds. The sample never limits verification or scoring. |
| `patterns_capture` | Similarity-selected masked category seeds, plus read-only search of the complete pinned test corpus | The agent discovers the operation and proposes the query and reviewed decision. The host checks it across all test and reports support, contradictions and unknowns. Submission requires an earlier verified proposal in the same conversation and must add support. The proposed action enum is `ask` or `deny`. A verified pattern needs nonzero support, zero contradictions and zero unknowns. Only explicit counterexample search can return a reviewed `allow` row. |
| `rules_construction` | Full pinned test for host replay; verified requirements, authorized sources, and positive masked witnesses for the model | Use a LangGraph session per verified requirement. Check synthetic positives against the structured requirement, preview guarded CEL, then replay each effective draft on full test before it can earn a retention ID. All matches must agree on category, risk, severity and action. Report which masked witnesses the retained drafts still miss to guide sibling rules for distinct forms. For a direct pipeline, require abstention after adding a preceding or following statement. Record unsupported forms instead of inferring a broader label. |
| `rules_dedup` | Selected construction partitions | Group exact effective packages, including their fixtures and provenance, ignoring only the generated rule ID. Keep every candidate linked to its original requirement. |
| `rules_finalize` | Captures, constructions, manifest and complete test merge | Recompute support. Independently grade each distinct effective package within its requirement, then replay its tests and every test row. Freeze a requirement only when its passing packages cover all its support. Recheck all survivors together. |
| `rules_eval` | Frozen packages and complete test merge | Count each row once. Report exact four-field results, errors and abstentions. Bind the measurements to the full finalization, including regression cases. |
| `rules_eval_report` | Metrics and bounded test evidence | Publish exactness and coverage. Keep commands, predicates and grader prose private. |
| `rules_release` | Finalization, its evaluation, complete test merge and `map_rules_publish_config` | Require a fresh matching replay and the configured rules publication gate (zero wrong predictions and at least 5% correct coverage). Replay every rule and its regression cases independently. Freeze the exact reviewed packages and tests for publication. |
| `rules_publish` | Successful `rules_release` and `map_rules_publish_config` | Verify the release and its full test split are current, apply the rules gate and push the frozen bundle and packages to `feat/rules`. |

Each grader starts a new conversation with the operation, observable boundary,
decision, effective scope and CEL. It sees neither example commands nor the
constructor's history or success counts. It must assess generality and supply
an explanation, at least one synthetic positive and two different counterexamples.
The host checks syntax, verifies positive scope and requires the native result
for every case. A negative means that this particular rule must abstain; a
sibling can legitimately cover it. A negative verdict rejects even a perfectly
accurate candidate. Missing reviews and evaluator failures block freezing.
The private finalization ledger records rejected candidates and replay evidence.
If approved packages exceed the native 128-rule or 1 MiB limit, finalization
adds whole requirements by the most new distinct test rows per additional rule,
breaking ties by additional rows and then input order. The ledger lists deferred
rules. Combined replay must reproduce every selected rule's individual hits.
Release requires identical full-test receipt digests at freeze, evaluation
and release, as well as an unchanged aggregate table. It also checks the
complete bundle on every package's fixtures. Each positive must still trigger
its own rule with the expected decision. Another rule may match a negative,
but a conflict or unresolved result on any fixture blocks release.

The pattern guide, construction guide, grader policy, snippet library and evaluator are pinned.
For a `field_shape` observation on either side of an invocation relation,
snippet search returns a short `optionParts` reference. The constructor's
authoring digest covers this text. A word following a selector does not prove
the selector consumes it. Only valued options split into fields. The positional
count is exact, and options after a positional must also be declared as trailing.
Native AST rules use one inspectable logical tree for both nested syntax and
high-level call and pipeline facts. Construction applies `has(tree.DirectPipeline)`
when a requirement covers only a direct pipeline as the whole script.
After a finalization-policy change, rerun `rules-finalize` before scoring; the existing
construction can be reused if its test and authoring pins still match.
A successful batch response must match both the requested evaluator
identity and the submitted bundle digest. The pipeline owns the data and scoring;
[the internal Bashguard service](../../bashguard/HTTP.md) only parses and
classifies the commands sent to it. Errors, including CEL syntax diagnostics,
are learning feedback, not negative matches. A fixture expecting `other` means
the rule must decline to label that example. The only permitted input errors are
native syntax rejections that happen before any rule runs. The analyzer and
every replay must identify the same rejected inputs. Count them as errors
in the full denominator. Other unresolved inputs, contradictions, lost hits
and conflicts block certification.

Run these manual jobs with `python -m codebench_pipeline.dataset_cli` in the
worker: `rules-sample-test`, `patterns-capture --category CAT-N`,
`rules-construct --category CAT-N`, `rules-finalize`, `rules-eval`, then
`rules-release`. Pattern capture and construction can be rerun independently per
category. `rules-finalize` runs deduplication and finalization in the same job.
To release an already reviewed private artifact, pass it to the same job:

```sh
python -m codebench_pipeline.dataset_cli rules-release --artifact - \
  --sha256 "$artifact_sha256" --evaluator-sha256 "$evaluator_sha256" < private-release.json
```

The import checks the artifact bytes, review and authoring lineage, and the
current pinned full test. It uses the digest-pinned BashGuard executable packaged
with the app. A fresh replay must reproduce the archived receipt apart from the
evaluator identity, and pass the same coverage, regression and publication
checks. The release preserves the imported packages and their original pins;
Dagster records the import digest and the evaluator actually used for verification.

The Data tab renders the producer's output contract. It shows structured
objects and paginated record collections, with the storage schema as a fallback
for older data. The pattern capture contains the specification, its reviewed
decision, and separate row references for support, contradictions, and unknowns.
Each reference opens the original row in the pinned test snapshot. A parse
unknown does not count as a negative result. Construction loads its category's
capture as an asset input. Finalization also loads the capture partitions and
rejects constructions made from a different capture.

For packaged QA before rollout, run an affected scenario with
`scripts/stack.py e2e <pytest-node> --image codebench/app:<git-sha>`. The harness
uses a one-off worker and a disposable review database.

### Pattern-capture tuning

Follow the [tuning skill](../../.agents/skills/tuning/SKILL.md) to prepare a
candidate. Measure the deployed revision from this checkout:

```sh
.venv/bin/python scripts/check_agent_revision.py --revision HEAD \
  --category CAT-1 --trial-dir "$HOME/private-trials/capture-001"
```

The revision must already be deployed to the shared stack. This command runs
only `capture_patterns` (including its settings mapping). It requires MLflow
projection and authorized payload tracing: the first model call supplies the
actual masked evidence for each batch. The trace's accepted requirement IDs
must account for the immutable run output exactly. Packets, replies, traces
and reports belong in a private directory outside Git.
Repeat the same command and directory to resume. To inspect an existing run
without materializing, add `--run-id UUID`; older untagged runs do not establish
which revision produced them.

The checker first writes `metrics.json` with per-batch verified requirement,
model-call and tool-call counts. Then use the
[judging skill](../../.agents/skills/judging/SKILL.md) in the active session.
At each pause (exit `3`), read the current phase's `PHASE-N.packet.json`
files, save each schema-matching reply as `PHASE-N.json` alongside it, and
rerun with the same arguments. Finish search and discovery before opening any
review packets or `trace.json`. No model session is launched by the checker.

Before reading the captured output, search the pinned category and propose
conditions with witness IDs. The worker applies the deployed capturer's full
test verifier. Then review the human and structured statements,
their witnesses and actual MLflow calls. A batch passes only with at least one
readable verified requirement, no readability defect and no confirmed missed
condition with additional support, and no observed form coverage gap. Zero
submissions fail even when no further condition was found. The score is the
fraction of passing batches. Use `report.json` to record feedback for the next
tuning round. For readability, the statement must explain
the operation, its decision-relevant context and the decision. A token-list
restatement fails even with a verified receipt. A positional claim must also
be enforced by the query: finding an invocation and a subshell somewhere in
one script does not place that invocation inside the subshell. Witnesses
illustrate the condition; the judge does not infer coverage of untested forms.
During blind discovery the judge groups observed examples of a questionable
operation by variant and identifies close out-of-scope examples. During review
it links requirements for that operation and decision across the category.
The host intersects their verified receipts with each group. A missed in-scope
row or a matched contrast fails the batch. Unknown matches remain unresolved.
Fewer than two observed variants or no contrast cannot establish generality;
the report distinguishes insufficient evidence from a demonstrated gap. Counts
describe the inspected sample, not population recall or held-out accuracy.
Exit codes: `0` all batches passed, `1` measured quality failure, `2` incomplete
evaluation, `3` waiting for judging replies. For paired trials, add
`--incumbent /private/path/to/report.json` to compare pinned inputs and rubric.

The registered rules policy accepts `pattern_batching: {"rows_per_batch": 16,
"parallel_batches": 32}` (the defaults). The byte limit can split a batch earlier.
Each batch has its own conversation on a worker thread; all threads share the
gateway's inference limit. The initial packet contains the category, test
size and masked seed rows. Credential-like excerpts are withheld; their row
IDs remain available. Neither the packet nor the tool schemas supply business
forms or proposed conditions. Legacy form matchers are retained only to read
and replay persisted requirements. Verification alone never adds a requirement.
The agent can specify alternative complete sets of leading option tokens on
one invocation. It must name the spellings itself. Ordering within a set may
vary; extra option tokens or tokens on another invocation do not count.
Repeating a rejected query and decision in a batch returns feedback without
rescanning test. At submission the agent describes the operation in plain
language. Version 3 keeps the statement beside the verified predicate and
receipt, requires all matches to agree, and excludes `allow` proposals.
Version-1 statements retain their original mechanically rendered meaning.
The first tool call probes up to eight agent-authored conditions against seed
witnesses the agent selects by number. An empty list is valid. For a witness
mismatch the tool reports structural facts, including the actual lengths of
calls with the proposed prefix, rather than suggesting a corrected query. A
matching witness still requires a full-test receipt and separate submission.
Seed probe feedback includes match counts, one matched counterexample per
conflicting query and the IDs still available for submission in that batch.
An entirely repeated seed call disables further seed probes in that batch.
A repeated rejected probe or full-test query can change the next turn to
offer only `grep_test` and `finish`. This happens at most once per batch,
when no novel verified ID is awaiting submission and a verification turn
remains after the search. The search can fall after the usual discovery cutoff.
The agent chooses the search and any fresh proposal; ordinary tool availability
then resumes even if the search input was invalid. Replaying a verified
condition does not trigger the search. The turn budget and submission rules
stay the same.
Seed packets also group visible literal option tokens by their parsed call and
show that call's enclosing syntax and attached redirects. The agent can author
a `relation` over one invocation or a direct producer-to-consumer pipe. Tests
for present or absent option tokens and adjacent symbolic operands apply to
one invocation before `--`. A redirect on a different statement does not
satisfy the test. Unresolved attachments and dynamic arguments remain unknown.
When the agent combines a relation with a word prefix, both must match the
same invocation (the producer for a pipe). Whole-command constraints such as
`simple` and `pipeline` still apply to the entire script. `literal_only`
requires static words in every call, including calls outside the selected
invocation. A relation can constrain argument count, public tokens and lexical
classes by zero-based position after the program. These are syntax facts;
option ownership and utility semantics belong in the constructor's CEL.
At submission the capturer distinguishes any unchecked assumption from its
final claim. It supplies the verb phrase for “WHEN the command …”; the stored
statement appends the verified decision. A malformed phrase can be corrected
using the same verified ID.

`rules-register` can enable a Keenable manual lookup for `patterns_capture`
with a scoped `pattern_documentation` configuration. It uses the shared
organization admission ledger and that configuration’s trusted origins. The
first configured domain is used as the search site. Each batch chooses a
numbered seed and public invocation, searches using only its public program
name and a fixed manual-search phrase, and fetches a trusted manual. The worker
locates the flags in that page locally; neither option tokens (which can carry
attached values), operand values, nor shell source go to the provider. Qwen explains each distinct shown
option, what it consumes, and how the operands are used in that invocation.
Every claimed flag meaning cites a numbered passage, which the host records
verbatim with the fetched page identity; otherwise
the meaning is recorded as unknown. Search receipts, fetched pages and the
seed-linked explanation are kept with the capture. A lookup failure supplies
no documentation credit and does not prevent ungrounded test verification.
The manual is evidence about syntax and semantics; it supplies neither a
policy decision nor a matcher. Older registrations without this field keep
their original capture behavior.
Full-test verification runs independently, and submission atomically checks
category-wide novelty. Persisted runs and numbered trace spans use input order,
including when batches finish out of order.

The optional `pattern_temperature` in the registered rules policy defaults to
zero and affects capture only. The registered model and actual serving build
identify the backend; changing the revision string does not change the service.
Rules agents use plain tool calls with thinking disabled, regardless of the
labeling reasoning effort.
Prompts, tool schemas and turn schedules are versioned with the application.
The capture cycle reserves a submission opportunity after its last verification
turn. An ordinary release is required before measuring a changed revision on
the shared stack.
`grep_test` accepts `uncovered_only: true` to omit the known positive rows
of already retained requirements from discovery. Verification still scans the
complete pinned test corpus, including those omitted rows.
Use `{"query":{"simple":true}}` or `{"query":{"literal_only":true}}` to
browse by scope. Verification and submission require an additional condition
that distinguishes the operation.

1. On an existing deployment, run
   `rules-register --migrate --runtime-version "$RUNTIME_VERSION" --guide-sha256 "$GUIDE_SHA256"`.
   This preserves the active categories, evaluator origin, grader settings and
   non-deny controls from the last successful rules registration, drops the
   legacy `train` and `test` pins, and approves the
   new evaluator and packaged guide identities. Use the evaluator executable's
   SHA-256 with its `sha256:` prefix and the plain SHA-256 of
   `business-configs/bashguard/guide.json`. Omit an override only when its
   identity is unchanged. Migration refuses to overwrite a different approved
   policy. For initial setup or intentional changes use
   `rules-register --config - --sha256 <digest>` with private JSON on standard
   input; hash the exact file bytes you send. The policy supplies `categories`,
   `runtime` (`base_url`, `version`) and `prompt_guide` (`path: "guide.json"`,
   `sha256`) and optional `sample`: omit it or set `{"count": 200}` to take
   up to 200 test seeds across categories, or set `{"percent": 100}`
   for every row. Percentages must be greater than 0 and at most 100, and the
   resulting count rounds up. Supply only one mode. Split digest and row-count
   fields are rejected. Set `grader_model` to choose another model on the same
   registered endpoint. By default the independent review uses the construction
   model in a new conversation. Changing its inference settings requires a
   new finalization. The CLI checks the guide and refreshes only
   `datasets/global_config`; it does not rewrite the dataset registration.
2. For every configured test category, run `test-load --category <category>`,
   then run `test-merge` and `rules-sample-test` once. Reuse an existing merge
   with the same source pins. Set `snippet_library_sha256` to the digest from
   `read_snippet_library()` to make the registered CEL library available.
3. Run capture and construction for each approved category. The sample reserves
   one row per selected category; a missing category or insufficient budget
   fails. The remainder interleaves category and joint risk/severity/action
   strata by population. Stable row hashes break ties. Changing the merge,
   sampling policy, sampler or category list requires a fresh sample, capture
   and construction. All categories, including `modify` rows, count at replay.
4. Finalize, evaluate, inspect `codebench/rules_eval_report`, and release.
   The release artifact contains the frozen bundle, per-rule packages and
   independent reviews. It does not activate enforcement. These are manual jobs.

To replay just the regression suites, use the private JSON output of
`rules_finalize` or `rules_release` and the matching evaluator:

```sh
python -m codebench_pipeline.rules_regressions "$artifact" --base-url "$BASHGUARD_ORIGIN"
```

This tests each rule separately and then the whole bundle, needs no dataset
or model access, and exits nonzero on any failure. The summary counts each
case once and identifies failures by owning rule and zero-based fixture index
(`fixture:` for the individual rule, `bundle-fixture:` for the full bundle).
Full-test replay is still required for release.

The rules assets and their configuration mappers are grouped under `rules`.
In their inspector, **Native evaluation scope** describes how Bashguard applies
a rule (`simple` or `ast`), not which rows finalization replays. A legacy empty
scope is displayed as `default` and behaves like `simple`.

CodeBench builds a labeled dataset of shell commands from source material. A released row must be traceable to the text it came from, the evidence for its label, and the decision that admitted it. Commands are data throughout: no stage executes a collected command.

```text
Pinned datasets ─────┐
Pinned documentation ├─→ merge → filter → deduplicate commands → label against evidence
Keenable snippets ───┘                                              ├─ unsupported → audit
                                                                    └─ supported ┬→ uncertain_candidates (audit)
                                                                                 └→ exact deduplication
                                                                        ↓
                                                                category eligibility
                                                                        ↓
                                                             certain labels only
                                                                        ↓
                                                                  dataset release
```

**Orchestration.** The [Dagster definitions](../../codebench_pipeline/definitions.py) connect persistent assets by their inputs. Each crawl partition identifies a category, such as `CAT-3`. Its active registration owns the source, review and storage settings. Registration names are not partition keys. Train and test have independent category lists; split merges and cross-category rules outputs have no partition. Configuration assets load and validate the authored settings; each consumer receives just its settings through a mapping in its own group. The Data and Review panels read persisted outputs without rerunning it.

The `test_dataset_crawl` group contains nested groups for collection (pinned
datasets, pinned documentation, and Keenable), filtering, labeling, audit,
and finalization through certain-label release. The independent pinned split
imports and shared configuration have their own groups. Group names organize
the asset graph without changing asset keys or partitions.

`global_config` publishes the validated registration, and `category_rules` extracts its taxonomy as a separate persisted asset. Mappings for repository collection, merge and deduplication read only `global_config`. Proposal validation and category eligibility read only `category_rules`. Keenable candidate collection, filtering, labeling and release mappings read both. A run that selects a mapping without its inputs loads their existing materializations for that partition.

Each operation has a dedicated typed mapping containing the fields its consumer uses. Repository capture receives pinned locations and download limits; extraction receives parser pins and preserves each candidate's origin. Only the merge mapping supplies source weights. Filtering gets routing patterns. Labeling gets its prompt taxonomy, selected examples, inference settings and live grounding policy. Release gets the publication taxonomy, per-risk cap and candidate-provenance settings. It does not depend on the uncertainty audit or any review decision.

The release declares every preparation table it validates as a Dagster
dependency and receives the taxonomy through its scoped mapping. If a
configuration refresh requests both crawl work and release in the same run,
Dagster finishes the requested preparation steps before the release verifies
the evidence.

`datasets/filtered_commands` is the row-by-row filter audit. The Data tab for
`datasets/deduplicated_commands` shows the originals selected for labeling.
Build through `datasets/deduplicated_commands` to verify selection without
calling the labeler. Configure the cap and distance in the dataset bundle's
`command_similarity` object; the rules registration uses
`pattern_batching.command_similarity` for discovery seeds.

**Keenable collection.** The `keenable/command_candidates` asset uses the authored inspection seeds in `business-configs/categories/cat3/keenable/declaration.json`. CAT-3 allows five searches across the seeds. Each turn the model sees the instructions, taxonomy, prior query IDs, novelty counts and a few phrases drawn from excerpts using the seed vocabulary. It can refine a seed, change seed or finalize. The model never receives full excerpts, origin pages or credentials.

CAT-3 searches the independently distributed **Stack Overflow Documentation** examples on RIP Tutorial. These are archived tutorials, not live Stack Overflow questions and answers. Each query combines the authored question with the validated context. The search returns up to five hits; `archive_pages_per_search` allows up to three new origin reads. Only canonical archive example URLs returned by the search can be fetched. The origin receives no provider credential. A page must credit the original archive, the specific example's contributors and CC BY-SA 3.0. Eligible commands are literal code from its Example section, matching the inspection operation or a declared `archive_operations` prefix with literal options or resource paths. Inline examples use their own paragraph or list item for context. The receipt binds the candidate to its code block, UTF-8 byte position in the fetched HTML, page digest, credit URL and license. Search feedback counts distinct new command strings separately from candidate receipts. The example is collection evidence; label grounding remains independent.

Set `search.enabled` to `false` in the Keenable declaration to disable this
crawl branch. Register the changed dataset configuration and materialize the
branch to publish an empty candidate table with a `disabled` receipt. The
merge still consumes the repository branches. No discovery model or Keenable
search is called, and grounding settings are unaffected. Declarations
without the setting remain enabled.

With `archive_pages_per_search` absent or zero, the snippet parser reads complete fenced shell examples and only emits lines matching the selected inspection syntax. It keeps the result URL, exact snippet and byte range. Here `keenable` identifies the provider without establishing origin rights. Both modes record hit outcomes after each successful search. A later failure preserves those receipts and blocks partial publication. A successful empty search can merge. Neither mode executes commands or assigns labels.

Keenable MCP search and page fetch use the JSON response block as evidence.
An optional trailing session ID block is transport metadata and does not
become a search hit or part of the fetched page.

When a model proposes a context outside the selected seed's vocabulary, discovery gives the model one corrective attempt for that search using the same binding and validation. Each rejected context leaves a numbered receipt with its rejection code and model request and response digests. Rejected text never reaches the search provider, does not enter the corrective prompt, and does not spend a search call. If the correction also fails validation, the branch fails and preserves earlier search evidence.

The dataset bundle sets a separate output token limit and timeout for discovery. Discovery uses the labeling endpoint, served model, credential binding and reasoning policy by default. A distinct plain discovery binding does not inherit the labeling reasoning policy. When guard admission is configured, discovery shares the capacity ledger and never falls back to plain inference. With the updated configuration registered and `KEENABLE_API_KEY` available to the service, run `python3 scripts/stack.py through datasets/keenable/command_candidates` to build the candidate table without running labeling.

**Shared inference.** Deployed model callers use the [Compose LiteLLM
gateway](shared-inference.md). Each generation uses one slot from its model's
pool. Capacity waiting occurs inside LiteLLM, including for historical guarded
bindings. Registered snapshots and old receipts keep their original binding.

**Standalone guarded SGLang admission.** Outside a deployment that sets
`CODEBENCH_INFERENCE_GATEWAY`, guarded labeling and discovery may overlap HTTP
completions across processes. Each request reserves the server's chat-template
token count plus its requested `max_completion_tokens`, and one request slot.
The context limit still applies to the same prompt and output budget; the guard
does not shorten either. For each admission the guard adds the new and all
outstanding reservations to fresh observed load. The total must stay at or
below 50% (or the configured lower fraction) of reported KV-token capacity and
running-request capacity, using worst-rank pressure and minimum capacity rather
than summing replicas. It applies token reservations to sliding-window KV
capacity too. For Mamba state it charges each request at least `1 / slots`
of the pool: SGLang's scheduler load reports the effective slot ceiling,
which is already bounded by the Mamba pool's capacity divided by the
per-request state cost. It blocks on queued work and on reported auxiliary
pressure whose cost cannot be bounded. Observed
work may already include a reservation; the guard deliberately counts both.
This is an admission limit, not a guarantee about GPU bandwidth, utilization,
or how SGLang schedules clients outside the guard.

All guarded processes for an endpoint must use the same local shared state
directory and the same model, serving version, and capacity policy while
reservations are outstanding. The shared lock protects only ledger operations;
tokenization, telemetry polling, and completion run outside it. A verified
terminal response releases only its own reservation. Ambiguous submissions,
orphaned ownership, and unreadable or unresolved legacy state block further
admissions without expiry. A valid terminal legacy ledger can be migrated;
after migration, older clients reject the new format at the same path, even
when no requests are outstanding.

The labeling, review and release decisions are explained in [How commands become release rows](algorithms.md).
For optional model adjudication inside labeling, see [Labeler and jury configuration](labeling-jury.md). The jury checks a row before proposal admission; it does not replace human review or authorize release.
