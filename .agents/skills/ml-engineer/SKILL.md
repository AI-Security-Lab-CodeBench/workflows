---
name: ml-engineer
description: Design, implement, and review machine-learning systems and benchmarks. Use for dataset and label contracts, train/validation/test splits, leakage audits, baseline models, reproducible training, model and LLM evaluation, threshold selection, batch or online inference, and model monitoring or rollback.
license: MIT
---

# ML Engineer

Start from the decision the system will make and the evidence needed to trust
it. Find the existing data, training, scoring, and evaluation entry points.
Apply the parts of this workflow that the task needs and reuse the project's
tools.

## Define the task and data contract

- Name the prediction target, unit of prediction, downstream action, and the
  costly errors or cases that should abstain. Specify the metric and guardrails
  that would make a candidate worth adopting.
- Identify the label definition, source, and availability. Separate independently
  adjudicated labels from model-generated labels or proxy outcomes. Inspect
  coverage, ambiguity, conflicts, and missing values.
- Record the dataset and split identifiers, schema, and which inputs exist at
  inference time. Check timestamps for future information and metadata for
  proxies for the target, labeler, or split.

## Validate splits before fitting

- Choose splits that match the intended generalization. Keep related entities,
  source families, templates, or generated variants together when overlap would
  inflate scores. Use chronological splits when predicting future observations.
  Audit exact and near-duplicate overlap separately and document unresolved
  overlap and its impact.
- Reserve the final test set for evaluating a frozen candidate. Use validation or
  folds drawn only from training data for feature selection, early stopping,
  calibration, and threshold tuning. Fit learned preprocessing and perform
  resampling inside each training fold.
- If test results have already guided choices, report the contamination and
  obtain a fresh holdout before claiming independent performance.

## Train and evaluate

- Compare against a simple baseline and, when available, the incumbent on the
  same inputs. Write down the hypothesis and acceptance criteria before judging
  the candidate. Add complexity when error analysis shows what it could fix.
- Record the code revision, data and split versions, configuration, seed,
  dependency versions, and model or prompt version as applicable. Preserve
  preprocessing and report known nondeterminism.
- Report metrics at the intended decision threshold. For classification, include
  confusion counts and class or slice support; show how costly false positives,
  false negatives, and abstentions change. Report uncertainty at the appropriate
  sampling unit when it affects the decision. Flag small or empty slices and
  missing or non-finite gate metrics.
- Distinguish model errors from data errors, label disagreement, and system
  failures. For LLM or judge-based evaluations, version the prompt and rubric,
  track invalid and missing outputs, and check judge agreement against independent
  human judgments when making ground-truth claims.

## Package and operate when in scope

- Version the artifact and its input/output schema. Share or test parity between
  training and inference transforms. Verify failure handling, resource budgets,
  and latency or throughput through the normal inference path.
- For a rollout, define monitoring and rollback triggers before promotion. Track
  quality separately from drift and service health; account for delayed or
  incomplete labels. Name the known-good artifact and configuration to restore.

## CodeBench

- Read [Loading pinned train and test splits](../../../docs/architecture/split-loading.md)
  before consuming CodeBench data. The [rules workflow](../../../docs/architecture/pipeline.md#teaching-bashguard-rules)
  uses only `test/merged_rows` for development and replay. Report its results
  as same-snapshot measurements. For other workflows, use train for fitting
  and development validation and test for held-out scoring. A different file
  digest does not establish row- or family-level independence.
- Audit overlap across repeated command text, sources, seeds, and template
  families where present. Inspect label and provenance fields before using any
  as model inputs. Treat command strings as data. Use synthetic fixtures for
  code QA and keep collected rows and private review evidence out of Git.
- Load `dagster-expert` as well when the task involves Dagster definitions,
  materializations, or orchestration.

## References

- Adapted from [ECC's ML Engineering Workflow](https://github.com/affaan-m/ECC/blob/754b8dd76ca885b764ec22f476664377aa46b6cd/skills/mle-workflow/SKILL.md)
  under the [MIT license](LICENSE).
- [Google's Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)
  for baselines, training-serving skew, and operational evaluation.
- [scikit-learn's common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)
  and [cross-validation guide](https://scikit-learn.org/stable/modules/cross_validation.html)
  for preprocessing leakage, grouped validation, and temporal validation.
