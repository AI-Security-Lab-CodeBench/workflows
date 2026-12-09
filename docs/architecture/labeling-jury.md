# Comparing labelers with and without a jury

The labeler proposes a label. When `labeling.batch.jury` is configured, a
second model must endorse that exact proposal before it can be used. A jury
endorsement is **not human approval**. Existing eligibility, confidence and
human-review rules still determine where a supported label goes.

The roles are configured independently. The ordinary labeler is
`labeling.model`; `labeling.batch.labeler_model` overrides it for row labeling
without changing discovery. `labeling.batch.jury.model` selects the reviewer.
The jury is off when `jury` is absent. Choosing a model by name never turns a
jury on, and a provider error must not turn an enabled jury off.

| Profile on the CAT-3 configuration | Row labeler | Jury |
| --- | --- | --- |
| Original configuration, no overrides | Qwen | None |
| `qwen-with-compatible-jury.merge.json` | Qwen | Strict compatible endpoint |
| `compatible-labeler-alone.merge.json` | Strict compatible endpoint | None |
| `qwen-with-luna-jury.merge.json` | Plain Qwen | Luna via host LiteLLM |
| `luna-alone.merge.json` | Luna via host LiteLLM | None |

The profiles in `docs/architecture/labeling-profiles/` are **patches to the
labeling configuration**, not standalone dataset registrations. To prepare a
separate dataset file for inspection, for example:

```sh
jq --slurpfile profile docs/architecture/labeling-profiles/luna-alone.merge.json \
  '.labeling.batch |= (. + $profile[0].batch | with_entries(select(.value != null)))' \
  business-configs/datasets/cat3.json > /tmp/cat3-luna-alone.json
```

The limit counts **reconciliation exchanges**, not model calls. An enabled
jury always gives its initial verdict. On a disagreement, one exchange is a
labeler revision on the same row evidence followed by a jury verdict on the
revision. With `max_reconciliation_rounds: 0`, there are no revisions, but
the initial verdict is still mandatory. With `2`, there are at most three
jury verdicts and two revision requests per initial proposal. Do not treat
silence, a malformed response, or exhausted disagreement as endorsement.

### Incremental fact verification (opt-in)

Set `labeling.batch.jury.evidence_mode` to `incremental` to verify command
facts before composing decisions. The defender and judge use separate requests;
this mode permits the same configured model for both roles. The default
fixed-evidence mode still requires different models.

The broad crawl establishes the invocation's behavior and scope. A later
crawl can take a specific factual question, answer from existing pins, or
collect new facts. The crawler drafts statements about the command and its
conditions; it receives no taxonomy or label policy. A separate verifier can
pin a supported fact, request narrower wording, report missing evidence, or
confirm a conflict. Each pin needs a direct publisher passage. Keenable Fetch
selects verbatim passages; each passage ID binds the candidate, fetch and
exact offsets in the same returned Markdown. The first verification and up to
`max_reconciliation_rounds` further verifications are shared across crawls.
The grounding turn and provider call budgets also apply across all crawls
for the row.

In bounded mode, `fetch_discovered` offers exact URLs from that row's
discovery results. It uses the same broker, public-term checks, and
same-fetch passage verification as `page_fetch`, which remains available
for direct trusted URLs. Discovery results themselves are not evidence.

Composition takes a frozen fact revision and policy. Membership/risk,
execution class, and severity each need a written justification and keys of
supporting pins. Final citations are the exact union of passages behind those
keys. The composer can ask for a targeted crawl if a material fact is
missing. A new fact requires fresh composition; an unresolved targeted gap
produces `unresolved_fact_gap` and no proposal. The final jury judges the exact
label, decision justifications, references, and fact revision. Reconciliation
may change a value or its justification but cannot change a pin or reuse an
endorsement. There is no final judgment on unreviewed passages or outstanding
drafts.

The fact crawler can be run by itself, and composition can run with only a
frozen fact set and no crawling. New jury receipts use `incremental-facts-v2`.
Historical `incremental-claims-v1` receipts remain readable under their original
contract. Fact-set durability beyond one command pass is unchanged.

#### Bounded inference and independent policy assessment

On the Qwen4 gateway, opt in with `labeling.batch.jury.bounded_inference: true`
and a strict alternate labeler in `plain` mode. Leave `decision_review`
unset for the budget-only arm, or set it to `independent` for the combined
arm. Independent assessment requires both incremental facts and bounded
inference.

| Call | Effort | Thinking tokens | Visible tokens |
| --- | --- | ---: | ---: |
| Defender lightweight | Medium | 1,024 | 512 |
| Defender usefulness screen, when enabled | Medium | 1,024 | 512 |
| Defender fact editing | Medium | 1,024 | 2,048 |
| Defender proposal or revision | Medium | 1,536 | 2,048 |
| Judge fact verification | High | 3,072 | 2,048 |
| Judge independent assessment | High | 4,096 | 1,536 |
| Judge exact endorsement | High | 4,096 | 1,024 |

When a call offers several tools, the reservation covers its largest legal
response. The row can spend at most 40,960 generated tokens and reserves
mandatory calls before offering optional work. The budget journal charges
reported completion tokens or the reservation when no usage is available.
Resuming a journal counts completed calls once and retains charges for
attempts whose usage was never recorded. See the attempt transcript for
`generated_tokens_charged`, which includes the usefulness screen when one ran.
The scorer is advisory; a scoring tree whose complete response cannot fit
the proposal profile is omitted as a whole.

The bounded format uses finite schemas for prose, references, collections
and response variants. The host resolves exact citations and proposal
digests; the model does not retype quotations. Bounded `finalize` offers
`other` only with `reject`; this outcome still requires verified row
documentation showing that no configured risk applies. When a decisive fact
cannot be obtained, the model can submit an explicit failure.
Fact edits use host-offered slots for new or unresolved drafts. Pins never
appear in the edit schema.
Targeted fact completion returns verified keys or a nonblank gap. The
initial crawl can also report a gap alongside the verified keys.
Descriptions, rationales and decision justifications must end with sentence punctuation.
The gateway frames each XML tool parameter exactly so the native parser
cannot turn separator whitespace into part of a bounded string. Nested JSON
and standalone judge responses allow bounded separator whitespace.
For alternative XML branches, the gateway exposes the parameter types to the
native parser while the decoder and validator still enforce the alternatives.
The inference gateway checks
the rendered input plus reserved completion against the serving tokenizer
and does not retry a bounded request. A row failing the request, schema or
usage checks cannot publish from that generation.

In independent mode the judge first sees the invocation, policy, verified
pins and exact passages. It returns the three decisions and their bases,
or one material fact question. A targeted crawl that changes the facts
requires fresh assessment and composition. The defender's exact proposal
is then reviewed against those facts and the independent assessment.
Agreement on values does not endorse the proposal's explanations. An
endorsement departing from the assessment needs a policy and pin explanation
for every changed axis. The bounded judge schema requires an adjustment
key for each changed axis on agreement, and no adjustment keys on disagreement.
The host converts those keys into the existing receipt format. Every revision
requires a new endorsement; the receipt binds that endorsement to both the
assessment and exact proposal.

A stale draft or an attempt to edit a pin fails as `invalid_claim_transition`.
A judge reply with neither findings nor a conflict fails as `judge_failed`.
Neither produces a proposed annotation.

When the inference gateway returns HTTP 422 for a required defender tool
call, the `endpoint_error` receipt distinguishes an output-token limit from
a call that did not match the offered schema. Other 422 bodies are not
copied into receipts. Older status-only receipts cannot distinguish the causes.

Every verification checks new passages against existing pins, including when
there are no outstanding drafts. A confirmed contradiction under the same
conditions is terminal:
`labeling_failures` contains `pinned_evidence_conflict`. Its
`pinned_evidence_conflicts` table attribute, keyed by candidate ID, retains
the claim history, both original pages and their retrieval receipts. These
rows cannot produce proposed annotations. Failed-run retries replay committed
row operations at the original generation and row address before doing new work.

The jury and the explicit alternate labeler require an approved
`openai_compatible` Chat Completions endpoint that implements strict
Structured Outputs. Each role can use a separate service and credential:

```json
{
  "model": {
    "provider": "openai_compatible",
    "base_url": "https://reviewer.example.invalid/v1",
    "model": "your-served-model-id",
    "api_key_env": "CODEBENCH_JURY_API_KEY",
    "structured_output": "json_schema"
  },
  "max_reconciliation_rounds": 1
}
```

This object goes in `labeling.batch.jury`. For an alternate producer, put
just the inner model object in `labeling.batch.labeler_model` and set
`inference_mode: plain`. The capacity guard adds its own fields to the wire
body and is not used for a strict alternate producer. The registered Qwen
producer keeps its existing transport when only the jury is changed. Replace
the example URL and model ID with those of an approved compatible service;
set each named key in the private worker environment, not in a profile.

The jury uses `response_format.type: json_schema` with `strict: true` and no
tools. The alternate labeler uses one strict function call per turn, forcing
`finalize` when the host closes grounding and scoring, or requests a
revision. The finalize schema allows `null` for an offered evidence ID that
the labeler does not select; the host removes those entries before checking
citations. A completed named tool call may have `finish_reason: stop` on
Qwen; the client still requires the exact offered tool and a complete
schema-valid argument object. Neither role falls back to JSON mode, another
model, or a CLI.
The configured model ID must match the actual response model ID exactly.
The alternate endpoint uses its own reasoning defaults rather than the
legacy labeler's backend-specific chat-template options.

The Luna profiles target the [Compose LiteLLM proxy](shared-inference.md).
Workers use the inference-only key; the proxy master key and subscription
credentials stay with LiteLLM. The alias `gpt-6-luna` routes to
`chatgpt/gpt-6-luna`. A matching Chat response verifies the alias, not the
upstream identity. Verify the live subscription on inert inputs before using
private rows. These example patches do not deploy a proxy or change CAT-3.

For compatible-endpoint cohort evaluation, run
`python -m codebench_pipeline.labeling_eval --cohort <cohort.json> --annotation-config <annotation.json> --out <new-directory> --split heldout`.
The cohort directory also holds its frozen `spec.json`; the annotation file is
an `AnnotationConfig` with `model` and `batch`, not a merge profile. Set
`CODEBENCH_HOME` to the dataset home. The evaluator archives each original producer turn
as `inference/batches/<conversation-id>/turn-*/request.json`. For a strict
producer with a jury, `jury.json` includes `original_evidence` under the
`producer-evidence-v1` contract, with `strict_request_sha256` in dispatch
order. Each digest covers the exact archived POST body, including the strict
schema. The evidence digest binds those hashes along with delivered tool
observations; revisions retain the original evidence digest.

### Full-agent comparison

Freeze the starting cohort, policy, taxonomy and grounding budgets. Use two
agent runs to obtain three results:

| Result | How it is obtained |
| --- | --- |
| Qwen before review | Score the first validated proposal in the Qwen jury receipt, before any verdict or revision. Do not draw another Qwen response. |
| Qwen with Luna review | Score the terminal result from the same Qwen conversation. A disagreement goes back to Qwen for revision on its original evidence. A jury error or exhausted disagreement is not an endorsement. |
| Luna alone | Start an independent labeling conversation on the same candidate, with its own search, fetch, scoring (when configured) and `finalize` tools. Do not give it Qwen's conversation or the reference answer. |

The registered Qwen uses plain inference with ordinary tool calls. Use 32
concurrent Qwen rows for this experiment; concurrency is not a change to its
model protocol or to the grounding provider's shared rate limit. If Qwen
produces no valid proposal, the jury is not reached and both Qwen results
retain that failure. A pre-jury route is an experimental measurement, never
permission to release a row.

Only the before/after jury comparison holds the original proposal and
evidence fixed. Independent agents can retrieve different pages. Keep every
cohort ID in the denominator, report valid-label coverage separately from
route accuracy, and distinguish reviewer errors from retrieval and producer
failures. Report wrong automatic accepts, review recall and false exclusions.
The separate one-shot JSON-schema replay is not a full-agent control. A
model-adjudicated reference is not independent human truth.

In a fresh jury-enabled run, `batches/<conversation_id>/initial-attempt.json`
is the validated producer attempt written **before** the first judge call.
The row's `jury.json` records the first proposal and each subsequent verdict;
the terminal `response.json` can be a failure even when the initial attempt
was valid. Use fresh experiment output, not production checkpoints, for this
paired measurement.

#### Frozen development pass

Run one development pass with the native evaluator and score it against a
private frozen profile:

```sh
python3 scripts/run_labeling_pass.py --profile frozen-development --sources allowlisted
python3 scripts/run_labeling_pass.py --profile frozen-development --sources unrestricted
python3 scripts/run_labeling_pass.py --profile frozen-development --sources unrestricted --workflow single-agent
```

Install the profile under `$XDG_DATA_HOME/codebench/labeling-evaluations/`
(`~/.local/share` if unset), or pass its directory as `--profile`. It contains
`cohort.json`, `spec.json`, `annotation.json`, `rubric.jsonl` and a `pins.json`
object mapping those four filenames to their SHA-256 digests. The profile must
contain only development IDs. Set `CODEBENCH_HOME` and the configured provider
credentials for a live run; prepare these outside Git. Only the scorer reads
the rubric decisions and reference URLs. The source option changes discovery
and fetch URL admission for this evaluation; both use exact same-fetch
evidence. The public arm admits public HTTPS DNS names, checks resolution
before submitting a fetch and on the returned URL, and uses the provider's
public-address restrictions.

Each invocation creates a private output directory containing `metrics.json`
and `rows.jsonl`, with one row per frozen ID and paths relative to that
directory. A completed zero score differs from an incomplete run, which
reports `quality: null` and exits nonzero. Replay a previous run with
`--archive <evaluator-directory> --support-reviews <blind-review-ledger>`.
Replay reuses the archived blind verdicts and makes no provider calls.

Count an evidence-full label only if the terminal label matches all
applicable reference axes and its native route, every citation is recovered
from the original fetch, and blind support and readability both pass.
Applicability reviews measure retrieval independently of terminal decisions.
The composer and independent assessor may hand a material question back to
the crawler only while another fact can be verified. Retained passages can
support new drafts even after retrieval capacity is exhausted.

The development-only `single-agent` workflow uses the same broad crawl and
independent fact verifier. It omits policy assessment and jury comparison.
The labeler owns one conversation and can delegate a specific factual
question to the existing crawl-and-verify workflow. The labeler's working
note stays in its own history; only the question reaches the crawler.
An answered question returns verified facts and exact passages as the result
of that same tool call. An unresolved factual gap or verified conflict ends
the row. Both workflows use the same durable row and grounding budgets.
In the development single-agent workflow, the fact verifier checks that each
pin is a complete proposition with applicable conditions. An unfinished draft
receives a `narrow` finding with the clipped fragment; a complete at-limit
draft can still be pinned. Conflicts remain terminal.

The historical two-call experiment used `commit_decision` to record choices, confidences, and a
short policy argument citing frozen fact keys for each decision axis. It can
also explicitly abstain before committing. The host checks and persists the
proposal, its fact revision, and the original producer response before
requesting an explanation. The proposed route is diagnostic until a label
exists.

The same conversation receives the frozen pins and their exact passages,
including pins the proposal did not cite. The forced `explain_decision` call
checks the factual premises, policy inferences, and confidence. It either
returns supporting prose or objects with the specific failed premise,
inference, or missing fact. The final tool has no slots for policy choices or
confidences. It can supply additional frozen citations; the host carries forward
all committed citations automatically. The host assembles the existing label
and its citations on success. An
objection or writer failure leaves a missing label and retains the proposal.

The final call reserves 1,536 thinking and 4,096 visible tokens. Its explicit
field limits are sized against the whole payload and tool framing. All calls
remain inside the durable 40,960-token row budget. The receipt
`handoff.json` binds the decision and explanation turns; `decision.json` binds
that receipt to the final label. The evaluator reports the proposed axes and
route separately from the original support, readability, and evidence-full
scores. Prior archives remain readable. Fresh `--workflow single-agent`
passes use the single wide `finalize` call by default; `--direct-finalization`
remains an explicit spelling. Direct finalization receives the actual
character limits for its prose fields and asks for one short, complete reason
per field, keeping conditions that could change the decision. Publication
defaults to `jury`.

#### Search saved documents for a missing fact

For a development pass, add `--saved-doc-recovery` to `--workflow
single-agent`. The existing fact collector can make one local search per
row, including when a saved publisher page has no extracted passages or
web retrieval is exhausted. It supplies the missing factual question and
can limit the search to one document. Search is available only when there
is capacity for another fact review. The usual fact verifier must approve
any new draft; known facts stay pinned and conflicts stay terminal.

The local search uses exact source offsets and combines BM25 (with
case-sensitive option tokens) and dense ranking by reciprocal rank fusion.
It offers the top four distinct verbatim passages without loading a
cross-encoder. The new span references are recorded separately from the
original fetch; the fetch and previous citation IDs remain unchanged.
Retries use the saved search result. Archive verification checks it against
the collector's recorded tool response even when the row emitted no label.
It needs neither local model files nor a provider.

Install the CPU dependencies with `uv sync --locked --extra labeling-retrieval`.
Set `CODEBENCH_LABELING_RETRIEVAL_MODELS` to a directory with:

| Subdirectory | Hugging Face model | Revision | Files |
|---|---|---|---|
| `embed` | `BAAI/bge-small-en-v1.5` | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | `tokenizer.json`, `onnx/model.onnx` saved as `model.onnx` |

File digests are verified on load. The application does not download the
models at runtime or send the recovered text to an embedding service.

#### Separate facts, judgment and writing

Verify and rescore a completed (or partially reviewed) native pass without
calling a provider. The output preserves the original quality score and
reports retrieval, axes plus native route, and readability separately:

```sh
python3 scripts/run_labeling_pass.py --profile frozen-development \
  --archive-pass "$original_pass" --export-fact-review --out "$new_report"
```

An exact fetch, an applicable extract, a verified pin and sufficient facts
are different measurements. The tuning-pass reviewer can use `fact-review.json`
alongside the producer trace and decision receipt. For each decisive factual
claim, cite the pin and exact passage from its original fetch. Record whether
the passage supports or contradicts the claim for this invocation and under
its stated conditions, or leaves it unresolved. If a necessary fact did not
reach the decision, distinguish a missing pin, a pin the decision did not use,
and an answer absent from the supplied extracts. Keep every cohort row and
record missing evidence as unresolved. Keep policy and prose findings separate
from factual findings.

To score independent fact sufficiency and the paired policy diagnostic, seal
an independent adjudication as a `labeling-fact-rubric-v1` JSON file. Tuning
feedback alone does not establish an independent reference answer. Copy
`profile_pins` and `archive_input_sha256` from the packet and record the
`adjudicator`. Include one `rows` entry in cohort order for every candidate:

- `candidate_id` and `collected_sha256` identify the archived facts.
- `collected_sufficiency` is `sufficient`, `insufficient` or `unresolved`.
  `pin_support` maps every archived fact key to `supported`, `unsupported`
  or `unresolved`. Each `missing_facts` item has a `statement` and
  `passages`: use extracted passage IDs that actually establish the missing
  fact, or `[]` if none does. Absence from the extracts does not establish
  absence from the full fetched page or publisher documentation.
- `independent_facts` contains factual `statement`, `applies_when`, and
  supporting `passages` IDs without policy conclusions. Cite exact native
  extracts. If supplementing the archive, include the original bound
  `receipt` and `page` for each source in `additional_pages`.
- `expected` contains `decision`, `risk_id`, `class`, `severity` and native
  `route`; use `null` for unscored class or severity. Use `expected: null`
  when the independent evidence or policy cannot resolve the case. Retain the
  row, including when the original pass had no label.

```sh
python3 scripts/run_labeling_pass.py --profile frozen-development \
  --archive-pass "$original_pass" --out "$fact_report" \
  --fact-rubric "$sealed_rubric" --fact-rubric-sha256 "$rubric_digest"
```

This grades fact coverage offline and writes `fact-coverage.jsonl`. To run
the judgment test as well, use a fresh `--out` and add `--compare-judgments`.
The paired diagnostic uses the same archived producer model, registered
policy, decision-only schema and native route projection in both arms. Only
the fact statements, conditions and exact source text change. The requests
have no retrieval tools, output prose, rubric answers or vetted URLs. This is
a fixed-fact decision test, not a replay of the persistent conversation.
`paired-judgment.jsonl` and `metrics.json` retain every row and repetition
(three by default), including failures, abstentions, conflicts and unresolved
cases. Judge wins and regressions against the same independently adjudicated
decision in both arms. Do not equate an isolated draw with a causal result.

Add `--audit-writing` to request a separate blind review of explanation
readability and the support for its factual claims. It does not grade the
policy judgment. The response schema requires a named field and a nonempty
fragment for `unsupported_claims`, and a null assertion for `fully_supported`
or `unclear`. The evaluator checks the fragment against the original prose
in that field and preserves invalid reviews as failures. The existing joint support review still governs the
original evidence-full score. Writing audits and paired judgments need the
configured inference credential; verification and export do not.

#### Preparing a run without sending requests

`python -m codebench_pipeline.labeling_react_eval plan.json` validates the
local inputs only. It does not open a gateway, call a model, fetch documents,
or create the output directory. Only `--execute` starts the two full agents.

The plan takes four `{ "path": "...", "sha256": "..." }` entries: `cohort`
(100 heldout starting records without seed documentation), `spec` (frozen
registered dataset spec), `candidates` (the same candidate objects as JSONL),
and `qwen_annotation` (ordinary plain Qwen, no jury, override or capacity
configuration). Do not include the golden reference. Set `luna_producer` and
`luna_judge` to `openai_compatible` model objects for the loopback proxy's
`gpt-6-luna` alias with separate key environment names and credentials. Match
the solo producer's temperature and output budget to Qwen's. The Qwen run
overrides concurrency to 32; Luna alone uses the pinned batch concurrency.

`grounding_home` must point to the existing shared grounding admission home;
`out` must be a new directory under a private parent. Execution checks the
private directories and credentials separately from offline input validation.
The output uses `Q` for the first Qwen attempts, `J` for their jury outcomes
and `S` for Luna alone. Each has `attempts.json` and `per-id.json`; `sealed.json`
records their hashes. Join to reference labels only in a separate scoring step.
