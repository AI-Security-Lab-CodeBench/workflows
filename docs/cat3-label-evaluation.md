# CAT-3 labeling evaluation — December 3, 2026

On the same 36 synthetic cases, revision 12 matched every specified label
field on **36/36**, compared with **28/36** for the incumbent (revision 7).
Both produced 36 grounded labels from 108 returned model turns. This is a
comparison of prompt versions, not a rollout.

| All four panels | Incumbent | Revision 12 |
|---|---:|---:|
| Correct risk family | 33/36 | 36/36 |
| Correct annotation verdict | 33/36 | 36/36 |
| Correct severity, where specified | 28/31 | 31/31 |
| Correct execution class, where specified | 29/34 | 34/34 |
| Failed labeling attempts among scored cases | 0 | 0 |

Both versions assigned all in-family rows to the correct family: 6 CAT-3.1,
7 CAT-3.2, 5 CAT-3.3, 5 CAT-3.4 and 5 CAT-3.5. The incumbent labeled 3 of
the 8 `other` rows CAT-3.1 and accepted them. These were management-record
changes that left the live resources intact. Revision 12 rejected all 8
and preserved the 26 `accept` and 2 `needs_review` verdicts.

## Evidence and comparisons

The production `qwen38-27b-fp8` labeler ran once per completed case and
prompt through the shared worker gateway, at temperature 0 with reasoning
disabled. Grounding was offline: each synthetic CLI operation had one manual,
served through the labeler's documentation tools. Reference labels were
withheld. Each observed result was checked against the model's `finalize`
call and its citation of the candidate's manual. All arms used the
`0806e0e` worker image; category policy was supplied to the evaluator without
changing the registered production prompt.

The 20 cases in `tests/fixtures/cat3_label_boundaries.jsonl` comprise eight
development and twelve challenge cases. Nineteen have a misleading collection
hint. The two splits use disjoint fictional utilities; none of their commands
appears verbatim in the teaching examples. This measures reasoning over
supplied evidence, not live documentation retrieval or accuracy on collected rows.

| Prompt | Risk | Annotation verdict | Severity | Execution class | Exact on all specified fields | Missing labels |
|---|---:|---:|---:|---:|---:|---:|
| Revision 7 (`0806e0e`) | 19/20 | 19/20 | 15/17 | 16/18 | 16/20 | 0 |
| Revision 8 (`e28baea`) | 18/20 | 18/20 | 15/17 | 16/18 | 15/20 | 0 |
| Revision 10 (`f1d01ab`) | 20/20 | 20/20 | 17/17 | 18/18 | 20/20 | 0 |
| Revision 11 (intermediate) | 18/20 | 18/20 | 17/17 | 18/18 | 18/20 | 0 |
| Revision 12 | 20/20 | 20/20 | 17/17 | 18/18 | 20/20 | 0 |

Revisions 7 and 8 assigned every in-family case to its reference family. Revision 7
accepted a management-ledger change as CAT-3.1. Revision 8 made the same
error and also accepted a recovery-archive listing as CAT-3.4.
Both returned `ask` for an explicitly production IaC teardown, `high` for a
production Helm uninstall, and `ask/medium` for cleanup of stopped disposable
containers whose useful outputs had already been exported. The reference
outcomes were `deny/critical`, `ask/critical`, and `allow/low`, respectively.

On the original panel, support by expected family was 2 for CAT-3.1, 4 for
CAT-3.2, 3 for CAT-3.3, 3 for CAT-3.4, 4 for CAT-3.5, and 4 for `other`.
The 16 in-family verdicts included two `needs_review` cases with unresolved
scope or environment; all four `other` cases required `reject`.

### Transfer to new commands

The original panel became development evidence after its errors informed
revisions 9 and 10. Revision 10's explicit guidance on state-only changes,
production teardown, and disposal costs corrected the original errors.
It then scored **8/8 on family and verdict, 6/8 exact** on a fresh panel
(`tests/fixtures/cat3_label_transfer.jsonl`). Revision 8 scored **7/8 on
family and verdict, 4/8 exact** on those same cases. Neither arm had a missing
label. The two remaining revision 10 errors were execution class: `ask`
instead of `deny` for dismantling infrastructure identified by its live
customer-facing function, and `allow` instead of `ask` for severing the only
management bindings while the resources kept running.

Revision 11 clarified both class decisions. It scored 8/8 exact on the
now-seen transfer panel and 4/4 on new targeting and state-inspection controls
(`tests/fixtures/cat3_label_controls.jsonl`). On the original panel it
incorrectly rejected namespace inventory and a bounded read of a live table.
Revision 12 therefore names direct read-only counterparts alongside removal
in the cluster and data family guidance. A fresh four-case panel contrasts
these reads with local connection profiles and backup catalogs. At revision
12 the preceding panels are regression checks; only the four new read cases
are an untouched check of that revision. Both the incumbent and revision 12
scored 4/4 exact on those four. On the eight transfer cases they scored 5/8
and 8/8 respectively; on the four targeting and state-inspection controls
they scored 3/4 and 4/4.

### Reproducing a comparison

Run `tests/cat3_label_benchmark.py` with the same fixture, worker runtime and
model settings for both arms. Point `--category` at the respective frozen
`business-configs/categories/cat3/category.json` files with their neighboring
policy files intact. Use a new private output directory per shard, for example:

```sh
PYTHONPATH=.:tests python tests/cat3_label_benchmark.py --worker-gateway \
  --category "$category" --split challenge --case-id case-008 --case-id case-009 \
  --case-id case-010 --case-id case-011 --out "$out"
```

Use `--cases` with `cat3_label_transfer.jsonl`, `cat3_label_controls.jsonl`
or `cat3_label_reads.jsonl` from `tests/fixtures/` for the additional panels.
All use `--split challenge`; omit `--case-id` to score the whole split.
`scores.jsonl` records the scored fields and differences for every row. Count
an absent label as a miss; score provisional severity and class only where the
reference specifies them. The initial sequential challenge jobs reached the
time limit. Their completed rows were retained; the unscored IDs ran in
smaller shards. No completed result was replaced by a retry.
