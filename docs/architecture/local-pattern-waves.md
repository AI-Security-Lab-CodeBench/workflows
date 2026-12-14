# Local pattern-capture trials

The local trial takes the same **test rows and masked seed batches** as capture.
Its product is a plain-language requirement, the reviewed decision, and evidence.
A regex is a retrieval experiment: construction does not inherit it as an executable specification.

With an exported snapshot, the complete trial takes one command:

```sh
python -m scripts.audit_pattern_waves --snapshot "$snapshot" --out "$private_trial" \
  --batch CAT-1/1 --batch CAT-5/1 --model "$model" --judge-model "$independent_model" --repair --confirm
```

1. Build the parser from the checkout (`go build -o /private/path/parser ./cmd/bashguard-http`
   from `bashguard/`). Run `python -m scripts.export_pattern_wave_snapshot` with `--parser`,
   `--csv`, the registered `--source-sha256` and `--test-digest`, one `--trace` per exported
   category, and `--out`. Use the immutable source revision, not a moving CSV. The exporter
   verifies the CSV bytes, reconstructs the category ordering, uses the native parser on
   loopback, and compares every exported seed ID, decision, masked excerpt, and call fact.
2. Run `python -m scripts.pattern_wave_trial --snapshot SNAPSHOT --out PRIVATE_DIR
   --batch CAT-N/1 --model PROVIDER/MODEL --judge-model PROVIDER/OTHER_MODEL`. Repeat
   `--batch` for more batches. `--workers` bounds concurrent work and `--attempts` limits
   per-pattern repairs. This uses stateless text generation through the local OpenCode
   client; the selected model provider receives the masked packet. No Dagster runs or
   production inference gateway are needed. Inputs, prompts, model replies and reports
   belong in private storage. Reusing an output directory replays identical requests.
3. Run `python -m scripts.audit_pattern_waves --snapshot SNAPSHOT --report PRIVATE_DIR/report.json
   --out AUDIT_DIR --judge-model PROVIDER/OTHER_MODEL --repair`. The judge sees each frozen
   claim and **all** visible test commands, in mixed order, without the row labels, probes or
   prior judgments. The host compares its semantic readings with the exact reviewed tuple.
   Claims whose probe found only their seeds also receive this screen by default; their
   **prose** can identify novel support. `--no-rescue-seed-only` gives a cheaper probe-only shortlist.
   `--confirm` freezes passes, changes row order and judge effort, and requires a second
   full screen. Only positive rows agreed on by both screens count toward confirmed support.
   Use `--order-seed` and `--judge-variant` to check judgment stability on frozen claims.

Discovery proposes independent patterns from a batch. When needed, a separate call reads
the whole command with locally available public manual excerpts and returns structured
parts, relationships, citations and unknowns. Each pattern gets a broad and a specific
Rust-regex probe; searches include the entire pinned test. The first review contrasts
observed matches with nearby broader matches. Repairs see only the relevant evidence.
Regex-matched rows with agreeing labels are provisional, not verified prose.

The full semantic screen is required for the handoff. A retained claim needs its original
witnesses, support outside its discovery batch (excluding exact seed-text duplicates),
an observed contrasting decision outside its scope, and no known contradictory in-scope
rows. The report lists uncertain and invisible rows separately. A failed claim can receive
one further revision using examples from its full screen; the new wording is frozen and
screened again. `requirements.json` includes up to three agreeing masked examples and the
checked contrast, with the parser's literal program, option and redirection facts. An
option in an example is not necessarily required. `report.json`, `audit.json` and the optional repair artifacts preserve evidence
and lineage. Do not equate this same-snapshot result with held-out performance or a deployable
rule. This path does not write to the deployed capture or construction assets.

### From a command form to a scored bundle

Specialize the claim into an agent-proposed `DiscoveryQuery`. For example, an exact
two-word subcommand and a flag anywhere within an invocation are different conditions.
Use `verify_requirement` on the entire pinned test, check the cited positive against
its receipt, and keep the query, decision, operation and masked witnesses together in
a `Requirement`. For a specialization of a previous claim, check that its support is a
subset of the agreed parent support. Report a single observed spelling as such.

The construction workbench checks a `DraftInput` against the requirement, native
CEL and synthetic positive and near-miss fixtures. A reply includes the matched and
missed witness IDs before the draft is retained. A requirement specifying adjacent
pipeline endpoints also gets whole-script boundary fixtures. To replay packages
without a Dagster run, export an array of `{requirement, packages}`; use an empty
package list for a known runtime gap. Use the original unmasked test `Corpus`
for scoring and a zero-temperature grader `ModelConfig`. Keep all files private:

```sh
python -m scripts.replay_command_rules --parser "$binary" --runtime-version "$pin" \
  --grader "$grader_config" --backend-revision "$grader_revision" \
  --drafts "$drafts" --test "$test_corpus" --out "$new_dir"
```

The same native finalizer recomputes support and rejects an implementation missing
even one required row. It grades the effective predicates independently and
replays the grader's variants and counterexamples. `packages.json` includes
these tests. Compare action confusion as well as exact-tuple precision and
coverage. This is a development replay, not an independent holdout or release.

The evaluation table and report include one-vs-rest precision, recall and
`hard_roc_auc` for each label. Rules return decisions, not probabilities:
a prediction of the selected class scores 1, and all other outcomes (including
abstentions and input errors) score 0. For this two-level score the tie-adjusted
ROC AUC equals `(recall + 1 − false positive rate) / 2`; it is undefined if
either class is absent. Overall precision and recall still require an exact
match on all four fields. The default report metric, `exact_match_ratio`, uses
matched rows only. Its complete-label numerator requires all four fields to
agree; each field numerator credits agreement on that field alone. Coverage is
the number of distinct rows with a rule prediction (correct or wrong) divided
by all rows in the cohort, including abstentions and errors. A nonempty cohort
with no predictions has zero coverage and an undefined exact match ratio.

The optional `non_deny_controls` registration field is a list of inert
synthetic Bash commands. During finalization the pinned parser checks these
inputs. Each deny candidate must abstain on every control before it can
contribute to its requirement's support. Ask rules are unaffected.
A malformed control fails finalization; a rule-level control failure is
recorded in the requirement ledger along with its fixture replay. Controls
are not discovery seeds, model inputs, or additional scored test rows.
Changing them requires a new freeze, and their digest is checked before
scoring. A pass on controls used to select rules is not an
independent evaluation.

### Registered construction snippets

The rules config accepts `snippet_library_sha256`. Compute the pin using
`python -c 'from codebench_pipeline.rules_registration_config import read_snippet_library; print(read_snippet_library().digest)'`.
The index and its named `.cel` files live in `business-configs/bashguard/snippets/`.
Registration verifies the complete library and snapshots it in `global_config`.
Only `map_rules_construction_config` supplies the source bodies to the agent
workbench. An older registration without the pin has no library. Finalization
and evaluation compare the pin; they never reread the checkout.

Construction searches by utility or operation, reads a helper's contract, then
uses `snip_<id>` in `preview` or `test_draft`. Scope must match. The workbench
binds the approved CEL body and its same-scope dependencies lexically; an
unknown dependency or cycle blocks registration. Guarded CEL compilation and the normal
cost, fixture and full-support checks apply to the expanded rule. Candidates
retain the helper IDs and frozen predicates contain the exact bodies. Add new
helpers as data, register a new pin, and rebuild construction before finalizing.
