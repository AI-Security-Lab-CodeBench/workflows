---
description: Implement the current session's agreed plan end to end, verify it, then run one tuning pass.
agent: build
subagent: false
---

Use the most recently agreed plan in this session as the implementation spec.
Invoking this command authorizes implementing that plan, including architectural
changes it already specifies. Optional evaluation focus: $ARGUMENTS

1. **Implement the full plan first.** Start from the current checkout and
   complete every agreed deliverable, including missing behavior and the
   connections between components. Exercise the flow through its normal entry
   point to the downstream result. Run the affected E2E scenarios and required
   static checks. Fix implementation defects and rerun the affected checks
   before tuning. If no agreed plan can be identified, ask which plan to use.
2. **Tune the verified implementation once.** Load the `tuning` skill. Use the
   E2E evidence and prior judging feedback to identify a generalizable
   instruction change, if warranted. Never encode the example that exposed
   the failure. Rerun affected checks after the change.
3. **Measure and judge.** Compare the resulting candidate with the
   baseline on the same pinned development inputs and rubric. Use the `judging`
   skill to interpret the metrics and traces. Finish when the evidence supports
   the implementation and no known in-scope defect remains, even if the quality
   target was missed. A passing test or high score alone does not establish
   that the flow is correct. Leave the judge's feedback for a later pass.

At any step, if progress requires an architectural decision outside the agreed
plan, stop before implementing or trialing it. Present all plausible bottlenecks
in one prioritized batch with evidence, uncertainties, and decisions needed.

On completion or an early stop, give the human:

- **Verdict and E2E evidence:** what was implemented, what passed or failed, and
  what could not be verified.
- **Metrics:** baseline, candidate and delta; include passing/total batches,
  verified misses, coverage gaps and readability regressions where applicable.
  Identify the revision and inputs. Mark unavailable measurements as unmeasured
  and explain why.
- **What is still going wrong:** summarize the main failure modes, their
  impact, and the evidence for each. Separate observed failures from suspected
  causes. End with one batch of architectural decisions if any need approval.
