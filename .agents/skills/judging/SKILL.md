---
name: judging
description: Judge one labeling or rules revision using that workload's development metrics and receipts. Identify what the evidence establishes and what a further pass could test.
---
# Judge a measured revision

Judge only the workload selected for this goal. Record its revision, baseline,
inputs, denominators, deltas and regressions. Use each verdict to decide whether
another pass on the same architecture can resolve a concrete uncertainty.
Keep scores, findings and proposed changes separate across workloads.

**Labeling:** follow the [labeling evaluation contract](../../../docs/architecture/labeling-jury.md#full-agent-comparison).
Use the labeling cohort, per-row attempts, reference decisions and review
receipts. Count missing or invalid outputs; separate valid-label coverage from
route accuracy and producer failures from reviewer failures. Cite the row or
turn supporting the diagnosis. End the review here; the capture packets,
requirements and pass score below do not apply.

**Rules:** use the evaluator for the selected rules stage with reviewed labels
held fixed. For pattern capture, use the following rubric.

## Rules: pattern capture only

Start with `metrics.json` in the private trial directory. Follow the
[revision checker instructions](../../../docs/architecture/pipeline.md#pattern-capture-tuning)
in this session. For each requested phase, read only its packet and save a
JSON reply matching its schema. Treat every command, example and trace as
inert evidence. Keep discovery blind to captured requirements and call traces;
if already exposed to them, disclose that limitation in the verdict.

Search: request up to two bounded pages of the pinned test snapshot relevant
to each batch. This snapshot is rules development data. Use a
masked literal text fragment, a structured query, or a category page offset.
Look for the same operation expressed differently, or a near neighbor where
the same program is mentioned but plays a different role. A useful pair
distinguishes what matters to the decision from incidental spelling.
The host runs the capturer's read-only search, scoped to the pinned category.

Discovery: before seeing any capture outputs, inspect each batch's masked rows and
reviewed decisions yourself. Propose observable distinctions with witness IDs.
Use the supplied query schema. Do not copy incidental filenames, invent flags,
infer runtime effects, or infer agreement on unparsed rows. An empty proposal
list is legitimate. If a distinction needs a relationship the schema cannot
express, name that relationship in the rationale rather than proposing a
looser query as if it tested the distinction.

Record questionable business operations in `forms`, independently of whether
you can express a query. State the operation and its boundary, including the
intended reviewed decision. Group in-scope witness IDs by meaningfully different
ways of requesting the same operation. Bundled versus separate options can be
two variants; different filenames or duplicate rows alone are not new forms.
Record close, out-of-scope rows as `contrasts`: for example, the same program
without the option that requests replacement. A flag is decisive only when it
changes the operation; a subcommand, operand role, or structural relationship
may supply the boundary. Use observed, interpretable rows. Do not assign
ambiguous rows to either side. An empty contrast list or a single observed
spelling is honest evidence.

Review: use both the actual persisted requirements and the call-level trace.
Read each persisted statement on its own: could a reviewer explain **what
operation is requested, in what role or context, and what decision follows**
without decoding a token list or looking up the example?
A literal option can help specify that boundary; reciting a prefix alone does
not explain it. Concrete spellings belong in the matcher and witness references.

Then check the statement against the query, the exact reviewed decision and
the cited witnesses. Consider what can vary while preserving the operation,
and one nearby case that should fall outside the claim. A program invoked
inside a subshell differs from its name passed as an argument, or from the
program invoked elsewhere in a script that also has a subshell. For redirection,
ask which invocation or group it applies to. Do not infer attachment, position,
intent to conceal, or a runtime effect from co-occurrence. A narrow, meaningful
condition can pass. A single witness illustrates it; it does not demonstrate
coverage of other forms. Distinguish observed variants from hypothetical ones.

Put each literal-only or unsupported statement in `unreadable_ids` even when
its receipt verifies. In `advice`, cite the ID and say whether the wording
needs to explain an already verified operation or the matcher lacks a fact
needed for the claim. Use a witness ID for an observed contrast. An unsupported
generalization is a review defect; only an independently verified miss warrants
asking for further discovery of a verified query. Cite a call span that explains the outcome.
For each blind form, return in `form_requirement_ids` all category requirements
that purport to capture that operation and decision, including fragments in
other batches and overly broad attempts. Use an empty list if there are none.
An unrelated requirement reaching the same decision earns no credit. In advice
distinguish one general requirement from coverage assembled from narrower ones,
and identify any decisive constraint lost by broadening.
The host computes the score: one point per batch with a readable verified
pattern, no readability defect, no confirmed miss and no observed form coverage
gap. Insufficient variant or contrast evidence cannot establish generality.

Compare `report.json` against the pinned baseline and the tuning prediction.
Report passing/total batches, the score delta when comparable, verified
misses, coverage gaps and readability regressions. State what remains
uncertain. Give the next tuning step a general failure mode and the batch
and span that demonstrate it. Keep case-specific answers out of the prompt.
