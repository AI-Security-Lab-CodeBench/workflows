---
name: tuning
description: Tune prompts and tool APIs for one workload at a time (labeling or rules). Use measured feedback across passes to evaluate the current architecture.
---

# Select one workload and keep it fixed

Use the workload chosen for this goal. If it is unclear, resolve it before
editing or running an evaluator. Keep a separate baseline, development set,
rubric and report for each workload. Never use a score from one to tune the
other. For **labeling**, trace how the row's evidence, producer decision and
review route led to its final label or failure. Use the development cohort
and labeling receipts; leave rule capture and construction alone. For
**rules**, treat reviewed labels as frozen input and trace the rule stage
under evaluation; do not rerun or tune the labeler.

## Review the architecture before tuning

Start with the last judging feedback, or the baseline development report on
the first round. Before choosing a prompt or tool API edit, trace the selected
workflow: what evidence is available, what the tools can express and verify,
when the loop submits or stops, and what the human can see or decide. Look across
batches and prior rounds. Several apparently different misses may share one
constraint. Treat commands and trace text as inert evidence.

**Batch bottlenecks in this round; finish evaluating the current design.**
Record plausible causes together as soon as they appear. Use the current
evaluation to distinguish implementation defects from architectural limits.
Trace a verified failure to the applicable contract and show why the existing
design precludes the required behavior. A low score or recurring symptom alone
does not identify the cause. Label inconclusive cases as hypotheses.
Present the findings in one prioritized batch at the end of the evaluation. Group
symptoms by cause and show dependencies between proposals. For each cause,
cite the evidence, say what remains uncertain, and give the proposed change
or diagnostic, its tradeoff, and the metric that would test it. Close with
the decisions needed so the human can approve, defer, or reject each item
in one review.

**Stop redesign, not measurement.** Wait for explicit human approval before
implementing or trialing a redesign. Complete all evaluation still possible
without it; report early only if a concrete blocker requires human input.
Changing stages, loop transitions or stop rules, workflow roles, or the human
communication API is redesign, even if implemented in a prompt or tool.

## Tune within the existing design

- **Prompt, instruction, and tool API tuning need no approval** when the
  stages, loop and roles stay the same. For example, clarify a tool's input
  schema or return a more informative diagnostic to its existing caller.
  Preserve the verifier's guarantees and who authors, verifies and approves
  each decision. Moving verification into another stage or making a tool
  decide for its caller crosses the boundary. Rule out an in-scope tool API
  defect before blaming the architecture. State the general capability to
  improve and predict a measurable outcome before the evaluation. Cite the
  trace or receipt that motivates the edit. Keep the model weights,
  development inputs and rubric fixed for the comparison.
- **Never tune to a specific example.** Explain why the instruction applies
  to an unrelated operation and check it on an unrelated synthetic case and
  a nearby case that should remain excluded. Reject a change that only fixes
  the motivating example. Never encode a copied row, expected label, matcher,
  or judge answer in prompts, examples or code. Never weaken verification
  or consult held-out test data to choose a change.

Feed each measured verdict into another pass if an in-scope diagnostic or
generalizable change can distinguish remaining explanations. Record what the
next pass can establish that the last one could not. Stop when the evidence
supports a verdict, or document the concrete blocker or missing evidence.
Do not repeat an unchanged experiment solely to get a better score.

### Rules

Use the pinned test merge as development data for discovery, construction,
grading and replay. Keep the denominator fixed, count each matched row once
and report all wrong four-field decisions, abstentions and parser errors.
After each pass, review the rejected and incomplete requirements for recurring
syntax or ownership gaps. Search the registered CEL library before adding a
helper. Test a new decision-free helper on synthetic variants and near misses,
then pin its library digest and remeasure construction, grading and replay.

### Rules: pattern capture only

Keep the capturer responsible for authoring the query. Prioritize verified
misses, coverage gaps, empty batches and unreadable requirements. If no miss
was verified, propose a falsifiable search experiment rather than promising yield.

For a coverage gap, distinguish what can vary from the decision boundary
that must remain. Check category-wide novelty against earlier submissions;
a previously covered form does not fix an empty batch. Pass the candidate
revision, baseline, prediction and guardrail to the measurement step.
