# CodeBench workflows

## Operate the stack

One **shared** `codebench` Compose project serves the baseline pipeline. On the
development host it runs on the `codebench-rootless-docker.service` user daemon,
not necessarily the CLI's `default` engine. An empty `docker ps` on the default
socket is **not** evidence that the deployment is absent. Connect read-only first:

```sh
systemctl --user is-active codebench-rootless-docker.service
export DOCKER_HOST="unix://${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/codebench-docker.sock"
unset DOCKER_CONTEXT
python3 scripts/stack.py status
deployment_env=$(docker inspect -f '{{index .Config.Labels "com.docker.compose.project.environment_file"}}' codebench-webserver-1)
docker inspect -f '{{index .Config.Labels "com.docker.compose.project.working_dir"}} {{.Config.Image}}' codebench-webserver-1
python3 scripts/stack.py --env-file "$deployment_env" stages
```

Use the release and env-file paths recorded on the **running** container; do
not copy credentials, print the env file, or assume the current checkout's
`.env` describes the deployment. Keep `DOCKER_HOST` in the shell running all
stack commands. Do not switch the user's global Docker context, use `sudo
docker`, or create another project if the socket or a service is unavailable.
Check the user service and report the mismatch. Other sessions share the
workers, ports, volumes, database, and object store. Use `stack.py e2e` with its
disposable database for verification; do not reset volumes, stop the stack,
enable sensors, or roll out a candidate to test it. Changes to a checkout are
not automatically present in the running image.

Use `python3 scripts/stack.py`; `--help` lists commands. For installation,
credentials or a fresh development cutover, see [README](README.md). Never start a replacement
stack, adopt unmarked volumes, or reset shared data to get past a failed check.

Fix problems in the existing Compose setup using its supported configuration.
For example, correcting a worker's Compose `dns` setting is a repair. Adding a
DNS proxy, patching the container runtime, or creating a host service is new
infrastructure. If a fix requires new infrastructure, explain why and get explicit
approval before building or testing it, even as a temporary local workaround.

| Intent | Command from the checkout |
| --- | --- |
| Inspect without starting anything | `python3 scripts/stack.py status` |
| Start missing services without recreation | `python3 scripts/stack.py up` |
| List the deployed stages | `python3 scripts/stack.py stages` |
| Build through a stage, not beyond it | `python3 scripts/stack.py through datasets/filtered_commands` |
| Roll out published code and prepare without labeling | `python3 scripts/stack.py prepare` |
| Enable automation, including labeling | `python3 scripts/stack.py unsynced` (never under a no-labeling hold) |

Build from a clean, published checkout. Keep code in the image, state on named
volumes and real settings in ignored env files. No host source mounts, socket
mounts, host networking, or machine paths in tracked configuration. Never log
resolved secret-bearing config. Leave the shared stack running after work.

For additional Keenable organizations, put numbered `KEENABLE_API_KEY_N` entries
in the private pipeline env file; use the same `KEENABLE_ORG`/`KEENABLE_ORG_N` label
only for keys that share an organization's quota.

### Run parallel experiments

Use `python3 scripts/stack.py --env-file "$deployment_env" experiment --slot <slot>
--image codebench/app:<full-published-sha> --select <dagster-selection>`
and `--partition` for partitioned selections. Use `rules-1` through `rules-3`
for rules and `labeling-1` through `labeling-3` for labeling. These six slots
start workers on demand in the same deployment. An occupied slot rejects the
launch; use another free slot or wait. Do not remove a busy worker. Record the
image with the experiment and use it for subsequent selections and retries.

Experiment revisions may be published on separate branches and built from clean
checkouts without changing `master` or the baseline image. Never use `prepare`
or restart the webserver, daemon, or shared inference gateway to deploy an
experiment. Worker count does not change model capacity or provider quotas.

Materialize the common upstream assets once, then select only the downstream
work that differs. Reuse an existing materialization when its inputs, mapped
settings and producer are compatible. Slots share storage: coordinate writes
to the same asset and partition, including unpartitioned outputs, and do not
replace a shared input while another experiment depends on it.

### Roll out a reader fix without changing pipeline state

- Publish from the intended repository identity. A temporary clone inherits
  neither the checkout's local SSH command nor its author settings. Check
  `git var GIT_AUTHOR_IDENT` before committing and `git show -s --format=fuller`
  before pushing. Use the authorized `CodeBench-workflows` SSH configuration;
  do not copy private keys or change global Git settings. Verify the commit
  on `origin/master` before building.
- Build the clean published revision with an immutable `codebench/app:<sha>`
  tag. If the rootless builder cannot fetch dependencies, the existing cached
  packaging engine can **build and save the image only**. Load it into the
  rootless engine and compare `docker image inspect -f '{{.Id}}'` on both
  engines. Never start Compose services on the packaging engine.
- From the recorded release directory, use `docker compose -p codebench
  --env-file "$deployment_env"` on the production engine. Run `exec -T webserver
  python -m codebench_pipeline.dataset_cli check-idle` before replacing workers.
  Set only `CODEBENCH_APP_IMAGE` in the private deployment env file, then run
  `up --no-build --no-deps --force-recreate --wait webserver daemon` with the
  same Compose prefix. Confirm both containers use the verified image. Do not
  use `prepare` or `unsynced` for this rollout: they also change pipeline state.

### Verify the reader, not just the materialization

Open `/assets/<asset-key>?view=data` **without** a `partition` parameter.
Confirm the Data tab discovers the persisted partition, selects it, and shows
the expected total and actual row cells (or the empty-table state for a known
zero-row output). For split merges, check **both** `train/merged_rows` and
`test/merged_rows`. Record the partition and counts; keep row contents out of Git.

If storage has rows but the tab says “No persisted partitions,” inspect the
page's same-origin `POST /codebench/api/artifacts/partitions` response. An empty
list is a discovery problem, not proof that the data is gone. Check the exact
asset key, partition shape and producing I/O manager in `DatasetArtifactCatalog`
before rematerializing anything. Cover discovery **and** a row query in the
affected synthetic E2E: a Parquet read or an asset-group screenshot tests neither.

## Verify a change

- Run **only affected E2E scenarios**, including affected downstream consumers:
  `python3 scripts/stack.py e2e tests/e2e/<file>.py::<test>`. The CLI creates and
  removes a disposable review database. Add a focused case if nothing catches
  the regression; for a prose-only change, say why no E2E applies.
- **Five minutes wall clock per test run, including setup and cleanup.** A
  timeout is a failure. Reserve the full suite and its repairs for weekly
  maintenance; split slow jobs rather than skipping coverage.
- **Lint and strict types are mandatory** for changed code. Use `make static-checks`
  for the pipeline and the frontend linter and strict TypeScript check for UI
  changes. Verify deploy changes with synthetic settings and actual service
  connectivity. Do not use real providers, credentials or review data for QA.

## Work on master

- Keep local `master` and `origin/master` in sync. Fetch at the start of work
  and before publishing. Fast-forward when possible; if both sides have new
  commits, integrate them while preserving unrelated edits and published history.
- Commit each verified, scoped checkpoint directly to `master` as soon as it
  is ready, and push it to `origin/master` immediately. Routine pushes to
  `origin/master` are authorized without asking again. Verify both refs point
  to the same commit after the push. No force-push or AI attribution.

## Tune labeling and rules separately

One `/tune-pass` goal owns **either labeling or rules**, throughout every pass.
Use `/tune-pass labeling` or `/tune-pass rules`, optionally followed by a focus.
With no selector, use the single workload in the agreed plan. If both are
requested without an order, ask which to run first. Keep other-workload inputs
frozen: a questionable upstream label in a rules run is a finding to report,
not permission to relabel. A labeling run never rebuilds or scores rules.

- **Labeling:** implement and evaluate the labeler and its review flow on the
  pinned labeling development cohort (`codebench_pipeline.labeling_eval
  --split development` for the cohort evaluator). Follow the [labeling evaluation
  contract](docs/architecture/labeling-jury.md#full-agent-comparison). Report
  valid-label coverage and route accuracy separately, wrong automatic accepts,
  false exclusions and producer/reviewer failures. Keep all cohort IDs in the
  denominator. Don't use pattern-capture packets or their pass score.
- **Rules:** keep reviewed labels and train inputs fixed. Evaluate the rule
  stage named in the plan with its own evaluator. For pattern capture, use
  the steps below; labeler or jury metrics cannot establish rule quality.

For either workload, use the tuning and judging skills in the active session.
Repeat tune → measure → judge while a concrete in-scope test could resolve an
open question about the current architecture. Record each pass against the
workload's own baseline. Stop with evidence of correct behavior or a
demonstrated limit, or state why further authorized evaluation cannot resolve
the question. A pass count or a missed threshold is not a stopping rule.

For a read-only second opinion, use `/review-pass [labeling|rules] [focus]`.
It switches the current session to Plan at `xhigh` and leaves it in Plan afterward.
Supply the run or report, baseline and candidate revisions, and proposed
architecture change if they are not already in the session. The reviewer
compares the traces, metrics and measured diff, then recommends what to check
next. Running that check is a separate action.

### Enhance pattern capture

Run these steps in the active session, without delegating to subagents:

1. **Tune.** Use the [tuning skill](.agents/skills/tuning/SKILL.md) to review
   the whole capture architecture before choosing a prompt or tool API edit. If the
   evidence suggests bottlenecks, track **all of them together** and finish
   evaluating the current architecture. Wait for explicit approval before
   trialing or implementing a redesign. Generalizable prompt and tool API
   tuning need no approval when stages, loop and workflow roles stay the same.
   Changes to the human communication API still require approval.
2. **Measure.** Collect the candidate's development metrics with the
   [revision checker](docs/architecture/pipeline.md#pattern-capture-tuning).
   Compare the same pinned inputs and rubric as the baseline.
3. **Judge.** Use the [judging skill](.agents/skills/judging/SKILL.md) to
   interpret those metrics, verify coverage and review the trace. Record the
   verdict, regressions, and evidence-backed feedback for the next tuning step.
   Deliver one prioritized batch of architectural findings and decisions,
   separating demonstrated limits from suspected causes. A suspected limit
   does not justify leaving an executable evaluation unfinished.

## Pattern discovery belongs to the capturer

- Command semantics belong in registered CEL snippets. Never add utility-specific
  option grammars, Go recognizers, logical-tree fields, or constructor prompt
  recipes to implement a learned condition. Search the snippet library first.
  Add or compose a tested, decision-free snippet when a command is missing.
  A new native primitive must be command-independent and exercised by at
  least two unrelated utilities. A benchmark miss does not justify an exception.

- The capturer must infer each business operation, its decision boundary and
  its proposed matcher from evidence. The host may select masked rows, expose
  generic syntax and argument relationships, search, and verify proposals.
  Never put a command-specific recognizer, a menu of business forms, a
  precomputed proposal, or a judge's answer in the capture path or prompt.
  Having the model confirm or submit a host-written hypothesis is not discovery.
- A judge miss is an evaluation case, not an implementation specification for
  that command. Tune general capabilities and use unrelated synthetic commands
  to test them. Keep held-out cases and private evidence out of code. Demonstrate
  authorship with the model's proposal in the call trace, then verify its receipt.
  Isolate any matching logic needed solely to replay old records from all
  model-facing schemas and tools.

## Change the pipeline

- Use the canonical implementation. Read [orchestration](docs/architecture/pipeline.md)
  or [algorithms](docs/architecture/algorithms.md) for the affected contract;
  update a guide when that contract changes. For Dagster work, read
  [Dagster Expert](.agents/skills/dagster-expert/SKILL.md). Use native scheduling,
  selection and retries; custom orchestration needs explicit approval.
- Only configuration assets read local policy. Pass scoped settings, data and
  resources through declared dependencies. Treat collected commands as inert
  data; never execute them. Execute only reviewed, hash-pinned configuration ETL.
- Preserve original evidence and receipts. Label each row from its own fetched
  documentation. Respect the shared provider limit across rows.
  Grounding is limited to 10 calls/sec per organization across searches and
  fetches; additional keys for that organization do not increase its limit.
  Deduplicate only proven exact matches; apply eligibility before review and
  caps after approval. An empty queue needs no human decision. A nonempty queue
  requires real decisions and completion for the current snapshot.
- Publish code, tests, guides and CAT-3 config only. Keep CAT-2, collected data,
  secrets and review records out of Git. Read local `strategy/` guidance; never
  edit or stage it.
