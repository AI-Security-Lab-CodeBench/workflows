# CodeBench pipeline architecture

For independent category-partitioned imports that do not run collection or labeling,
see [Loading pinned train and test splits](split-loading.md).

CodeBench builds a labeled dataset of shell commands from source material. A released row must be traceable to the text it came from, the evidence for its label, and the decision that admitted it. Commands are data throughout: no stage executes a collected command.

```text
Pinned datasets ─────┐
Pinned documentation ├─→ merge candidates → filter → label against evidence
Keenable snippets ───┘                                   ├─ unsupported → audit
                                                        └─ supported → exact deduplication
                                                                        ↓
                                                                category eligibility
                                                                        ↓
                                                           resolve required review
                                                                        ↓
                                                                  dataset release
```

**Orchestration.** The [Dagster definitions](../../codebench_pipeline/definitions.py) connect persistent assets by their inputs. A partition identifies the dataset being built. Configuration assets load and validate the authored settings; each consumer receives just its settings through a mapping in its own group. The graph declares what depends on what. Dagster selects and runs the work, and the Data and Review panels read persisted outputs without rerunning it.

`global_config` publishes the validated registration, and `category_rules` extracts its taxonomy as a separate persisted asset. Mappings for repository collection, merge and deduplication read only `global_config`. Proposal validation and category eligibility read only `category_rules`. Keenable candidate collection, filtering, labeling, review queue and release mappings read both. A run that selects a mapping without its inputs loads their existing materializations for that partition.

Each operation has a dedicated typed mapping containing the fields its consumer uses. Repository capture receives pinned locations and download limits; extraction receives parser pins and preserves each candidate's origin. Only the merge mapping supplies source weights. Filtering gets routing patterns. Labeling gets its prompt taxonomy, selected examples, inference settings and live grounding policy, without source-acquisition declarations or taxonomy version metadata. Review receives label validation rules, editable columns and the publication cap that binds its completion snapshot; the cap does not select review rows. Release applies the cap and receives publication taxonomy and candidate-provenance settings. Human decisions take their dataset identity from the partition and their authorization from the completed review snapshot, so they have no configuration mapping.

**Keenable collection.** The `keenable/command_candidates` asset uses the authored inspection seeds in `business-configs/categories/cat3/keenable/declaration.json`. CAT-3 allows up to five searches across the seeds. Each turn the model sees the authored instructions, active risk definitions and guidance, severity definitions, prior query IDs, novelty counts, and a few short phrases drawn from excerpts using the seed vocabulary. It can author a new context phrase for the same seed, choose another seed, or finalize. The asset validates the phrase and adds it to the fixed benign search topic. The model never receives full excerpts, page URLs, or credentials.

The parser reads complete fenced shell examples as text and only emits literal lines that match the selected seed's allowed command syntax. It keeps the returned page URL, exact snippet and byte range for accepted spans. Each completed search records parsed candidates and hit outcomes in the attempt evidence as it runs. A later failure keeps earlier evidence and blocks publication of a partial table. A successful empty search can merge. The source type is `web_page`, and the `keenable` value identifies the snippet provider without establishing origin rights. The branch does not fetch origin pages, execute commands, or assign labels. The seed's risk family describes the type of harmful operation the benign example contrasts with; downstream labeling still checks the command and its actual impact against separate applicable documentation.

The dataset bundle sets a separate output token limit and timeout for discovery. Discovery uses the effective labeling endpoint, model, credentials and transport. When guard admission is configured, discovery shares the capacity ledger and never falls back to plain inference. With the updated configuration registered and `KEENABLE_API_KEY` available to the service, run `python3 scripts/stack.py through datasets/keenable/command_candidates` to build the candidate table without running labeling.

**Guarded SGLang admission.** Guarded labeling and discovery may overlap HTTP
completions across processes. Each request reserves the server's chat-template
token count plus its requested `max_completion_tokens`, and one request slot.
The context limit still applies to the same prompt and output budget; the guard
does not shorten either. For each admission the guard adds the new and all
outstanding reservations to fresh observed load. The total must stay at or
below 50% (or the configured lower fraction) of reported KV-token capacity and
running-request capacity, using worst-rank pressure and minimum capacity rather
than summing replicas. It applies token reservations to sliding-window KV
capacity too. For Mamba state it charges each request at least `1 / slots`
of the pool: SGLang's scheduler load reports the effective slot ceiling,
which is already bounded by the Mamba pool's capacity divided by the
per-request state cost. It blocks on queued work and on reported auxiliary
pressure whose cost cannot be bounded. Observed
work may already include a reservation; the guard deliberately counts both.
This is an admission limit, not a guarantee about GPU bandwidth, utilization,
or how SGLang schedules clients outside the guard.

All guarded processes for an endpoint must use the same local shared state
directory and the same model, serving version, and capacity policy while
reservations are outstanding. The shared lock protects only ledger operations;
tokenization, telemetry polling, and completion run outside it. A verified
terminal response releases only its own reservation. Ambiguous submissions,
orphaned ownership, and unreadable or unresolved legacy state block further
admissions without expiry. A valid terminal legacy ledger can be migrated;
after migration, older clients reject the new format at the same path, even
when no requests are outstanding.

The labeling, review and release decisions are explained in [How commands become release rows](algorithms.md).
