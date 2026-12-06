import { Plugin } from "@opencode/plugin"

const objective = `Implement the latest agreed plan end to end for exactly one workload.
Labeling and rules are always separate tuning goals. Use the selected workload's
instructions in AGENTS.md. Keep its inputs, edits, experiments, baselines, metrics
and verdict separate. Never run or tune the other workload to improve this one.
If the plan is missing, ambiguous or spans both without a selected workload,
ask which plan or workload to run before making changes.

1. Implement every agreed deliverable through the normal entry point and its
   downstream consumers within the selected workload. Run the affected E2E scenarios and required static
   checks. Fix implementation defects and rerun the affected checks.
2. Use the tuning skill: state a falsifiable hypothesis and predicted outcome
   before each diagnostic or generalizable prompt or tool API change.
   Both are in scope without approval if stages, loop and workflow roles stay
   the same. A change to the human communication API still needs approval.
   Re-run affected E2E and static checks after edits. Never tune to specific examples.
   Keep a record of possible bottlenecks;
   they are hypotheses to test, not a reason to end the evaluation.
3. Use the selected workload's evaluator and judging rubric. Complete each
   evaluation on pinned development inputs comparable to its own baseline;
   include failures in the denominator. Record the revision, hypothesis,
   measurements and verdict for each pass. Reserve held-out data for frozen evaluation.
4. For each suspected architectural limit, cite a reproducible failure and
   the batch, trace span or contract check that shows why the correctly
   implemented design cannot satisfy the requirement. Check competing causes:
   implementation defects, bad inputs, prompt or tool API errors and incomplete evidence.
   Fix confirmed implementation defects and re-evaluate the corrected revision.
   Repeat tune, measure and judge while a concrete in-scope test can resolve
   remaining uncertainty. There is no one-pass cap. Stop when evidence supports
   the agreed behavior on the evaluated scope, establishes a structural limit,
   or no authorized test can distinguish the remaining explanations. In that
   last case report an inconclusive verdict and the exact missing evidence.

Freeze unapproved redesigns, not the evaluation. Finish every authorized check
on the current design. Only stop early if a specific missing prerequisite or
human decision actually prevents further evaluation; show what you attempted,
what finished and exactly what remains unmeasured.

Report the workload, revisions, pinned inputs, E2E results, its baseline and
per-pass scores, denominators, deltas and regressions. Summarize what still goes wrong, distinguishing demonstrated
limits from open hypotheses. Present all architectural decisions together in
one prioritized batch for human approval. Do not implement or trial a redesign,
or start another tuning round to chase a threshold.`

export default Plugin.define({
  id: "codebench.tune-pass",
  async setup(ctx) {
    await ctx.command.transform((editor) => {
      editor.add({
        name: "tune-pass",
        description: "Tune one workload until evaluated: /tune-pass [labeling|rules] [focus].",
        async execute({ sessionID, prompt, delivery }) {
          const args = prompt.text.trim()
          const selection = /^(labeling|rules)(?:\s+|$)/i.exec(args)
          const workload = selection?.[1].toLowerCase()
          const scope = workload
            ? `Selected workload: ${workload} only.`
            : "Select the single workload established by the agreed plan."
          const focus = args.slice(selection?.[0].length ?? 0)
          await ctx.session.switchAgent({ sessionID, agent: "build" })
          await ctx.session.command({
            ...prompt,
            sessionID,
            name: "goal",
            text: `${scope}\n\n${objective}${focus ? `\n\nEvaluation focus: ${focus}` : ""}`,
            delivery,
          })
        },
      })
    })
  },
})
