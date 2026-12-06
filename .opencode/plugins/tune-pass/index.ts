import { Plugin } from "@opencode/plugin"

const objective = `Implement the latest agreed plan in this session end to end, then complete one
tuning and evaluation pass on that architecture. Invoking this goal authorizes
the architectural changes already in the plan. If the plan is missing, ask for it.

1. Implement every agreed deliverable through the normal entry point and its
   downstream consumers. Run the affected E2E scenarios and required static
   checks. Fix implementation defects and rerun the affected checks.
2. Use the tuning skill for a generalizable prompt or tool API change if warranted.
   Both are in scope without approval if stages, loop and workflow roles stay
   the same. A change to the human communication API still needs approval.
   Re-run affected E2E and static checks after edits. Never tune to specific examples.
   Keep a record of possible bottlenecks;
   they are hypotheses to test, not a reason to end the evaluation.
3. Run the revision checker for the final candidate and a comparable baseline
   on the same pinned development inputs and rubric. Use the judging skill.
   Complete every selected batch: answer search, discovery and review packets,
   resume the checker, and obtain its scored report. Intermediate metrics,
   a passing E2E, a threshold miss, or a request for judging replies is not
   completion. A completed failing evaluation is a valid result.
4. For each suspected architectural limit, cite a reproducible failure and
   the batch, trace span or contract check that shows why the correctly
   implemented design cannot satisfy the requirement. Check competing causes:
   implementation defects, bad inputs, prompt or tool API errors and incomplete evidence.
   Fix confirmed implementation defects and re-evaluate the corrected revision.
   If the evidence does not establish a structural limit, say so.

Freeze unapproved redesigns, not the evaluation. Finish every authorized check
on the current design. Only stop early if a specific missing prerequisite or
human decision actually prevents further evaluation; show what you attempted,
what finished and exactly what remains unmeasured.

Report the revision, pinned inputs, E2E results, baseline and candidate scores,
delta, passing/total batches, confirmed misses, coverage gaps and readability
regressions. Summarize what still goes wrong, distinguishing demonstrated
limits from open hypotheses. Present all architectural decisions together in
one prioritized batch for human approval. Do not implement or trial a redesign,
or start another tuning round to chase a threshold.`

export default Plugin.define({
  id: "codebench.tune-pass",
  async setup(ctx) {
    await ctx.command.transform((editor) => {
      editor.add({
        name: "tune-pass",
        description: "Start a goal to implement the agreed plan and finish its scored evaluation.",
        async execute({ sessionID, prompt, delivery }) {
          const focus = prompt.text.trim()
          await ctx.session.switchAgent({ sessionID, agent: "build" })
          await ctx.session.command({
            ...prompt,
            sessionID,
            name: "goal",
            text: focus ? `${objective}\n\nEvaluation focus: ${focus}` : objective,
            delivery,
          })
        },
      })
    })
  },
})
