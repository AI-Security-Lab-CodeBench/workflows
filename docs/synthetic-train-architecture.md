# Proposal: CAT-3 synthetic training branch

The standalone [`synthetic_pilot`](../codebench_pipeline/synthetic_pilot.py)
already runs the pinned generator on approved CAT-3 inspection seeds and
records local validation artifacts. The [pinned split loader](architecture/split-loading.md)
already consumes prepared CSVs. This proposal covers the missing step between
them: a registered path to ground, label, and admit generated rows for training.

**Proposed decision:** add an independently selectable Dagster group, `synthetic_training`, for the CAT-3 partition. Run the pinned generator unchanged in **one asset**. Treat its output as candidates, label them with the existing documentation-grounded labeler, and publish a separate training artifact. The collected dataset remains the only output of the existing `dataset_release` path. Synthetic rows never satisfy its quotas, request human decisions, or authorize its publication.

```mermaid
flowchart TB
    subgraph C["Collected data (existing)"]
        direction TB
        sources["Existing datasets + documentation crawl"] --> merge["merged_command_candidates"]
        merge --> shared["Filter, ground, label and deduplicate"]
        shared --> review["Category eligibility and review policy"]
        review --> release["dataset_release"]
    end
    subgraph S["Synthetic training"]
        gen["synthetic_generation<br/>Unchanged vendor CLI"]
        filter["synthetic_filtered_commands"]
        docs["synthetic_labeling_documentation"]
        attempts["synthetic_labeling_attempts"]
        adm["synthetic_train_admission<br/>Decisions and exclusion reasons"]
        train["synthetic_train_dataset"]
        report["synthetic_quality_report"]
        gen --> filter --> docs --> attempts
        filter --> attempts
        attempts --> adm --> train
        gen --> adm
        gen --> report
        filter --> report
        attempts --> report
        adm --> report
    end
    inputs["Train seeds, generation config,<br/>taxonomy and pinned runtime"] --> gen
    protected["Protected split snapshot"] --> gen
    protected --> adm
    policy["Host CAT-3 policy and references"] --> filter
    policy --> docs
    policy --> attempts
    policy --> adm
```

Arrows show dependencies; the collected group is context, not a prerequisite. The synthetic assets reuse host **functions**, not collected materializations. Filtering retains every decision; only rows with `filter_decision=eligible` receive a labeling attempt. Admission projects supported annotations, while the report counts filter exclusions separately from failed labeling attempts. Both the training manifest and the report reference the same immutable admission snapshot, never whichever sibling output happens to be latest.

### What the generator needs

| Input | Contract for the first increment |
|---|---|
| Runtime | Package a revision of `code_guard_benchmark/generation-pipeline` with Python and Bash in the worker. From that directory run `python3 -m cgen run --config <resolved-config>`. Do not depend on the sibling checkout at runtime. |
| Train seed bank | A versioned JSONL with unique `seed_id`, `split: train`, CAT-3 `risk`, `family_id`, abstract `prompt`, `mechanism`, `source_kind: abstract_synthetic_spec` and `status: approved_for_generation`. Reject empty seed banks, unknown risks, held-out families and seeds with source commands or few-shot examples before inference. Never pass holdout contents into prompts. |
| Taxonomy and template | Derive the vendor's flat ID-to-display-name map for CAT-3 and CAT-3.1 through CAT-3.5 from `business-configs/categories/cat3/category.json`. The bundled taxonomy is CAT-6. Pin template bytes and version; derive allowed classes and severities from the host policy. |
| Run configuration | Start with `configs/openai_compatible.example.json`. Set `split`, `seeds_path`, `taxonomy_path`, `prompt.template`, `prompt.version`, `prompt.candidates_per_call`, `sampling` (including `seed` and `samples_per_seed`), `seeds.allowed_statuses`, `labels`, `clean`, `validate`, `dedup.against`, and `export.seed_column: seed_id`. Resolve paths relative to the config file. Allocate a private `output_dir/run_name` per attempt. Candidate counts are requests, not yield guarantees. |
| Model service | Configure `backend.provider`, `base_url`, pinned model identity, timeout, retries and `api_key_env` (name only). For guarded SGLang, reuse the [pilot's vendor bridge](../codebench_pipeline/synthetic_pilot_vendor.py) and verify that every request and retry uses the shared capacity ledger. A Dagster concurrency limit or one check before starting the process is insufficient. Fail closed on missing or stale metrics; use synthetic endpoints for QA. |
| Protected data | Pin the exclusion inventory by content: immutable command snapshots for vendor `dedup.against`, plus held-out family IDs for the host split checks. Before invoking the vendor, validate digest, format, declared row count, CSV `command` header or JSONL object schema, and a nonblank string command in every record. Validate the family inventory and count separately. A missing, malformed or unexpectedly empty input blocks generation. Only an explicitly declared, schema-valid zero-row inventory counts as empty; it cannot establish holdout independence. |

### Boundaries that matter

1. **Generation completeness.** Preserve the vendor manifest, validated records, CSV, provenance, warnings, rejection files, and report as a checksummed local bundle. Restrict raw response access and screen persisted evidence for secrets or personal data. Generated commands remain inert. A CLI exit of zero is insufficient: reconcile every expected `(seed_id, sample_idx)` with a successful non-dry-run receipt. Earlier failed retries may remain in history. A missing success, broken artifact join or unreadable input fails materialization; do not advance the current training pointer. A complete run yielding no admissible rows produces an explicit empty snapshot and reason counts.
2. **Blind labeling and stable identities.** Bind CSV rows to one-based provenance `row` and validated `record_id`; verify cardinality, uniqueness and command equality. Store each occurrence as `(generation snapshot, record_id) → candidate_id` in private lineage, with its real source position, seed, family, warnings and generator proposals. Derive the opaque candidate ID from the synthetic namespace and exact command bytes. Identical model inputs may share a judgment; preserve all occurrences for split checks, quotas and reporting. Derive `util` and eligible risk routes from the command using the host parser and current CAT-3 rules; never copy vendor `util`, description or seed risk into the candidate. Quarantine unroutable rows at filtering.

   The labeler serializes the entire `CandidateRecord`. Construct a separate model-facing record: empty context, stable synthetic source ID, neutral HTTP(S) reference and position derived solely from the opaque ID, and no vendor transformations. Keep run IDs, family hints, seed IDs and occurrence positions out of **all** fields and batch neighbors. Reuse `labeling_attempts_table` and its existing cache: changing snapshot membership alone must leave the serialized candidate unchanged; changed policy, routing or documentation must still invalidate the judgment.
3. **Admission and export.** Require a supported, machine-eligible CAT-3 label with candidate-specific documentation, configured risk, and `high` confidence for category, risk, severity **and** class. Reject unresolved `needs_review` even with four highs. A confident action class `ask` can enter training. Enforce protected split checks, conservative host exact deduplication and any configured train-only caps; report deficits instead of filling them. Vendor deduplication collapses whitespace even inside quotes: preserve its exclusions as vendor decisions, not proof of shell equivalence. Publish the nine fields `command, description, util, severity, category, risk, source, seed, class`; use host labels, `source=synthetic`, and the seed ID from lineage. Keep `human_reviewed=false` in the sidecar. Do not reuse the collected publisher unchanged: it writes the source ID and `seed="-"`.
4. **Quality and reuse.** Report generation call successes/failures, candidate counts at each stage, filter and label failures, vendor-to-host label changes, split/dedup exclusions, and admitted counts by risk, class and family. Show all four confidence distributions over **successfully labeled candidates before admission**, with counts, denominator and missing outcomes alongside. Generator agreement and model confidence are diagnostics, not accuracy. Measuring correctness requires an independent frozen calibration set. Hash the effective vendor config, model/runtime revision, seed, template, taxonomy, flags and exclusion contents for generation reuse. Only resume an owned attempt with the same host fingerprint: the vendor fingerprint alone omits some of these inputs. Bind labeling reuse to each candidate's evidence, documentation, model and policy. A labeling-only change must not regenerate commands.

### Acceptance evidence for implementation

Write a sanitized attempt receipt in the host evidence store **before raising a generation failure**. Link its immutable attempt ID and input fingerprint from the Dagster failure event. It records expected/successful/missing calls and artifact validation errors even though no downstream quality report materializes.

| Scenario to demonstrate | What the reviewer should see |
|---|---|
| Materialize an approved offline train family | Run the unchanged vendor CLI against a loopback fixture implementing its chat-completions contract. Return the benign command `terraform validate`, supply matching fixture documentation and an offline supported host-label response. Require **one admitted row**, linked to a validated record, seed and host label receipt. Train and report must cite the same admission snapshot. No collected release or queue materializes. The vendor's built-in `echo mock-*` responses are suitable only for the zero-route case. |
| Give the generator and labeler conflicting labels | The captured label request contains no generator answer or seed hint. The supported host correction reaches training; the discrepancy is visible in the report. An unresolved row, a low-confidence row and a protected overlap each have an exclusion reason. |
| Interrupt one generation call; separately exclude every row of a complete run | The partial attempt cannot publish. The complete zero-yield run publishes an empty snapshot with an explicit denominator; it never substitutes a prior nonempty result. |
| Repeat the same run, change labeling policy, then change a generation input | Unchanged inputs reuse receipts. A labeling-only change reuses generation. Changing a referenced taxonomy or exclusion file invalidates generation even when its path stays the same. The collected release retains its original authorization. |
| Add a neighboring seed; then supply a malformed protected CSV | A surviving unchanged candidate retains its original label receipt across generation snapshots. A populated CSV missing the `command` header fails preflight before any model call. Neither case can silently drop a protected record. |

**Evidence behind the proposal:** host `codebench_pipeline/dataset_branches.py` (current graph and key routing), `dataset_assets_annotations.py` (labeler inputs and row cache), `review_policy.py` (uncertainty), `dataset_export.py` (export defaults), and `release_admission.py` (collected publication authority). The vendor implementation is under `generation-pipeline/cgen/`. The acceptance criteria apply to a future registered branch; the standalone pilot does not publish a training snapshot.
