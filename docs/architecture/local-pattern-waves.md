# Local pattern-capture trials

The local trial takes the same **train rows and masked seed batches** as capture.
Its product is a plain-language requirement, the reviewed decision, and evidence.
A regex is a retrieval experiment: construction does not inherit it as an executable specification.

With an exported snapshot, the complete trial takes one command:

```sh
python -m scripts.audit_pattern_waves --snapshot "$snapshot" --out "$private_trial" \
  --batch CAT-1/1 --batch CAT-5/1 --model "$model" --judge-model "$independent_model" --repair --confirm
```

1. Build the parser from the checkout (`go build -o /private/path/parser ./cmd/bashguard-http`
   from `bashguard/`). Run `python -m scripts.export_pattern_wave_snapshot` with `--parser`,
   `--csv`, the registered `--source-sha256` and `--train-digest`, one `--trace` per exported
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
   claim and **all** visible train commands, in mixed order, without the row labels, probes or
   prior judgments. The host compares its semantic readings with the exact reviewed tuple.
   Claims whose probe found only their seeds also receive this screen by default; their
   **prose** can identify novel support. `--no-rescue-seed-only` gives a cheaper probe-only shortlist.
   `--confirm` freezes passes, changes row order and judge effort, and requires a second
   full screen. Only positive rows agreed on by both screens count toward confirmed support.
   Use `--order-seed` and `--judge-variant` to check judgment stability on frozen claims.

Discovery proposes independent patterns from a batch. When needed, a separate call reads
the whole command with locally available public manual excerpts and returns structured
parts, relationships, citations and unknowns. Each pattern gets a broad and a specific
Rust-regex probe; searches include the entire pinned train. The first review contrasts
observed matches with nearby broader matches. Repairs see only the relevant evidence.
Regex-matched rows with agreeing labels are provisional, not verified prose.

The full semantic screen is required for the handoff. A retained claim needs its original
witnesses, support outside its discovery batch (excluding exact seed-text duplicates),
an observed contrasting decision outside its scope, and no known contradictory in-scope
rows. The report lists uncertain and invisible rows separately. A failed claim can receive
one further revision using examples from its full screen; the new wording is frozen and
screened again. `requirements.json` contains the retained prose, pinned row IDs and
decision. `report.json`, `audit.json` and the optional repair artifacts preserve evidence
and lineage. Do not equate this train-only result with held-out performance or a deployable
rule. This path does not write to the deployed capture or construction assets.
