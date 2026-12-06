---
description: Run one tuning pass within the approved architecture and report E2E results, quality metrics, and remaining failures.
subagent: false
---

Run one tuning pass in this session. Use the approved flow from the conversation
as the scope, narrowed by any focus supplied here: $ARGUMENTS

1. **Check the design first.** Load the `tuning` skill. Trace the flow end to
   end against its approved contracts and the last judging feedback. Distinguish
   an implementation defect (the design specifies the behavior, but the code
   diverges) from a design decision (the behavior or contract must change).
   If a design decision is needed, stop. Present all plausible architectural
   bottlenecks together now, prioritized, with evidence, uncertainties, and the
   decisions needed from the human. Do not select or trial a redesign.
2. **Implement and verify.** Fix demonstrated deviations from the approved
   design. Make a generalizable instruction change if warranted; never encode
   the example that exposed the failure. Run the affected E2E scenarios,
   including downstream consumers, and the required static checks. Correct
   implementation defects those checks expose and rerun them within this pass.
3. **Measure and judge once.** Compare the resulting candidate with the
   baseline on the same pinned development inputs and rubric. Use the `judging`
   skill to interpret the metrics and traces. Finish when the evidence supports
   the implementation and no known in-scope defect remains, even if the quality
   target was missed. A passing test or high score alone does not establish
   that the flow is correct. Leave the judge's feedback for a later pass.

On completion or an early stop, give the human:

- **Verdict and E2E evidence:** what was fixed, what passed or failed, and
  what could not be verified.
- **Metrics:** baseline, candidate and delta; include passing/total batches,
  verified misses, coverage gaps and readability regressions where applicable.
  Identify the revision and inputs. Mark unavailable measurements as unmeasured
  and explain why.
- **What is still going wrong:** summarize the main failure modes, their
  impact, and the evidence for each. Separate observed failures from suspected
  causes. End with one batch of architectural decisions if any need approval.
