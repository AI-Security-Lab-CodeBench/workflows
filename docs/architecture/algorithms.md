# How commands become release rows

**Category scoring checklist.** A category can define a decision tree under
`rules.scoring_tree` in its `category.json`. The category author owns the
questions, answer options, abstention rules and score contributions. Changing
them does not require changing the labeler. CAT-3 ships its scorer disabled.
To compare a revision, enable it in an isolated category configuration and
keep the same rows, documentation and model settings in both evaluation arms.

When enabled, `score_tree` takes a single `answers` object with one required
field per category question. Qwen selects an option for every question and
cites offered passages where required. It does not choose a branch, predict
a score, or submit a row ID. The host binds the call to the current row and
resolves each passage reference. It checks abstention rules first, then adds
the points from matching criteria separately for risk family, severity and
action class. Each point-bearing premise must be an evidence-required factual
answer: citing a passage for “unknown” does not turn it into a fact. The host
verifies the passage was offered for this row, not that it entails the choice;
interpreting the passage is Qwen's job. Missing axes and tied winners yield
no recommendation. The points are authored policy weights, **not** probabilities
that Qwen's answers are correct. For CAT-3, a no-fit requires evidence that
rules out membership for the full invocation. If a passage accounts for only
one effect and an unresolved effect could change membership, the answer is
ambiguous; if no passage applies, the answer is missing evidence. The tool
cannot approve an operation, supply missing evidence or set label confidence.
Qwen submits the actual label separately through `finalize`. Even after an
abstention or when disagreeing with the hint, it must independently ground
that label. If newly fetched passages change the evidence available after
scoring, the next request marks the old advice stale. The receipt preserves
the original result and records whether the final decision agreed with
current advice, disagreed, or had no applicable score. An abstention is never
a rejection. Native eligibility and review checks still apply.

**Collection and filtering.** The dataset branch extracts examples from pinned corpora. The documentation branch captures material within a pinned scope to extract candidate commands. Both check origin and usage rights. The Keenable branch extracts examples from returned search snippets, records their provenance and makes no claims about origin rights. At the merge, records keep their branch identities, so the same source identifier in two branches cannot conflate their evidence. The filter examines shell structure and command positions to select candidates for labeling; a match alone does not establish risk.

**Restarting repository capture.** A completed file is the checkpoint: the worker stores its verified bytes by Git blob ID on the dataset volume. If capture stops, rerun the stage on the same volume. It verifies and reuses completed files, downloads unfinished files from the beginning, and retains the failed attempt’s evidence. A checksum without the bytes is not a completed file. A corrupt checkpoint fails verification; a partial collection is never published as a complete table. There is no separate download database to restore.

Capture workers reuse HTTP connections. A pinned GET gets at most four attempts for transient network failures, interrupted transfers, or HTTP 408, 429, 500, 502, 503 and 504. Delays grow exponentially with jitter, with a ten-second maximum wait between attempts. Certificate failures, redirects and integrity mismatches are not reasons to retry. If attempts are exhausted, the stage fails rather than silently dropping the file.

**Labeling.** Within each source-trust tier, each candidate gets its own ReAct conversation. `row_concurrency` bounds active conversations (default 8, range 1–64). Each grounding iteration lets the model request multiple `query` or `page_fetch` actions through Keenable MCP and returns all observations before the next model invocation. At most five retrievals run concurrently across rows. Search and fetch share a 10 calls/sec budget per configured organization; keys from the same organization share that budget and its rate-limit cooldown. Bounded retries happen inside the provider, not as additional model turns. Provider incidents are retained separately from the evidence offered to the model. Neither concurrency nor rate is a per-row call budget. The stage has no documentation-capture input. Only fetched pages from configured trusted origins, not collected snippets or example documentation, can support a label.

`maximum_grounding_turns` limits complete model/action/observation iterations (default 5). Mixed finalize and retrieval responses run retrievals and ignore finalize. Malformed nonterminal responses consume an iteration, even if no tool runs. A valid standalone finalize can finish a row early; an unfinished row gets one separate finalize-only invocation after the limit. Zero skips directly to that invocation. Transcripts record `grounding_iterations` and `tool_wave_sizes`, including zero-action rounds. The `started_monotonic_ns` and `finished_monotonic_ns` intervals measure peak active rows within one process. Neither overlapping row intervals nor multi-action requests prove concurrent provider calls.

`risk_candidates` records command-pattern hints, not the allowed answers. An otherwise eligible collected command can have no hints. The model can select any risk defined in the active category. If fetched documentation establishes that none fits, the model returns `reject` with `risk_id: other`. That outcome is an auditable judgment, not a new publishable family. Ambiguous membership calls for review; missing documentation remains an evidence failure. Neither case establishes `other`.

The host validates every row's identity, taxonomy, candidate-assigned evidence, exact quotes and cited URLs. Transcripts, provider receipts and fetched evidence are retained. Only completed successful row conversations are resumable within a matching failed-step retry lineage; changed inputs or a fresh materialization start a new pass. The scheduler credits distinct eligible all-high labels to their resolved family, up to 250 each. A full hinted family does not justify deferral while another family is open; `other` earns no credit.

**Deduplication and eligibility.** Only supported annotations reach deduplication. It collapses proven exact equivalents while retaining links to the original evidence. Different operands, quoting, context or conflicting labels can change the meaning; similarity alone never authorizes a merge. Category eligibility then removes rejected, out-of-category and low category-confidence rows before human review.

**Review and release.** An eligible row can bypass human review only when its label requires no resolution and all four judgments (category, risk, severity and class) have high confidence. Uncertainty or a label requiring resolution goes to a durable review queue. PostgreSQL holds the queue and decisions while reviewers work; no compute worker waits for a person. Decisions can be reused when the original values under review match. Permission to release is separate: it belongs to the current snapshot. An empty queue can complete automatically; a nonempty queue needs terminal decisions and explicit completion. Both paths produce the same release, applying coverage caps after eligibility and approval and reporting shortfalls without padding.
