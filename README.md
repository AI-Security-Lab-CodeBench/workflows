# CodeBench workflows

See [pipeline orchestration](docs/architecture/pipeline.md), [how commands become release rows](docs/architecture/algorithms.md), and [how to configure a labeler with or without a model jury](docs/architecture/labeling-jury.md).

In Dagster, open the **rules** asset group to follow capture through release.
Rules use `test/merged_rows` for both development and scoring. The results
measure this snapshot, not performance on unseen data. The manual `rules-release`
job requires at least 5% coverage and zero wrong matches. It preserves each
rule's independent quality review and replayable regression tests.
The `codebench/rules_eval` Data tab contains the raw metrics. On the
`codebench/rules_eval_report` materialization, **Open interactive report** opens
the standalone charts; its Data tab also records the browser path, storage URI,
and SHA-256. The report is served from the registered dataset store without
making the bucket public.

## Run the single Compose stack

Use the `codebench` project on the designated Docker Engine. The webserver and
daemon run the **same application image**; the native UI, pipeline and business
configuration are built into it. PostgreSQL, MinIO and the pinned Bashguard
evaluator run in the same project.
There are no source checkouts or Docker sockets mounted into the containers.

For a **fresh installation**, start from a clean checkout of the intended commit:

Load the retained evaluator image onto the designated engine first, or build it
using the [Bashguard packaging instructions](bashguard/HTTP.md#offline-image-packaging-and-replay).
Set `CODEBENCH_BASHGUARD_IMAGE` to that image in `.env`. The rules registration
pins the expected executable digest separately; changing a Compose image is
not authorization to use a new evaluator for an existing experiment.

```sh
cp .env.example .env
cp .env.pipeline.example .env.pipeline
cp .env.litellm.example .env.litellm
chmod 600 .env .env.pipeline .env.litellm
# Set database passwords in .env and the upstream URL, Qwen cap and proxy keys in .env.litellm.
# Copy only the inference key (CODEBENCH_LITELLM_API_KEY) into .env.pipeline.
# Put provider keys (including any numbered keys) in .env.pipeline.
docker compose --env-file .env -f compose.yaml config --quiet
python3 scripts/stack.py up
```

`.env` configures Compose. `CODEBENCH_PIPELINE_ENV_FILE` selects the raw
service env file passed to the webserver and daemon. Do not put the PostgreSQL
administrator password in that file. Do not print an expanded Compose config
with real credentials. A Docker administrator can inspect service environments.
Use a Docker context for a remote engine, not a hard-coded host or socket.
Use `python3 scripts/stack.py --env-file /path/to/settings.env up` for a
different deployment file. `status` is read-only and works without env files.
`up` starts missing services without replacing running ones. For an intentional
application update, drain runs and use `prepare` from the clean published
checkout. It recreates the workers after the idle check, updates ingress if
needed, and prepares through command deduplication with build automation stopped.
Both commands bring up the production services before building or starting
MLflow. If MLflow fails to build or become healthy, the command reports the
failure without stopping Dagster or the UI.
Run `python3 scripts/stack.py --help` for stage selection and targeted E2E.

**Git publication:** use `deploy/git-publication.compose.yaml` as the second
Compose file when deploying the publisher-enabled webserver and daemon. In
the private deployment settings, set `CODEBENCH_GIT_MOUNT` to a directory
containing the project SSH `identity` and pinned GitHub `known_hosts`, and
set `CODEBENCH_GIT_AUTHOR_NAME` and `CODEBENCH_GIT_AUTHOR_EMAIL`. The directory
is mounted read-only and the worker (container UID 1000) must be able to read
both files. Keep the key and its host path outside the repository and image.

The independent settings are in `business-configs/publication/rules.json`
and `business-configs/publication/dataset.json`. Materialize the corresponding
policy assets (`datasets/rules_publication_policy` and
`datasets/dataset_publication_policy`) after rollout or a policy update. Start
`release_publication_requests` in Dagster to publish future successful
releases automatically. The `publish_rules` and partitioned `publish_category`
jobs refresh their mapping and attempt publication from the persisted release;
they can also be used to retry a refused or interrupted push. Inspect their
materialization metadata for the exact remote commits.

**Parallel experiments:** build each published experiment revision as
`codebench/app:<full Git SHA>` on the designated engine. From a checkout with
the experiment CLI, run these independently once their upstream assets exist:

```sh
python3 scripts/stack.py --env-file "$deployment_env" experiment --slot rules-1 \
  --image "codebench/app:$rules_sha" --partition CAT-3 \
  --select 'datasets/map_patterns_capture_config,codebench/patterns_capture'
python3 scripts/stack.py --env-file "$deployment_env" experiment --slot labeling-1 \
  --image "codebench/app:$labeling_sha" --partition CAT-3 \
  --select 'datasets/map_labeling_attempts_config,datasets/reranked_commands,datasets/labeling_attempts'
```

Each command claims one of three slots in its pool, materializes only its
Dagster selection, and releases the slot on exit. Both use the shared
Dagster instance and persisted inputs. A slot controls concurrent execution;
it does not namespace an asset's outputs. Reserve the same asset/partition
for one writer at a time. To verify two images against synthetic inputs,
use `stack.py e2e tests/deployment/test_parallel_experiments.py::test_parallel_experiments
--image codebench/app:<labeling-sha> --peer-image codebench/app:<rules-sha>`.

The UI is published on the **Docker host's loopback**, port `3041`; use a
loopback-only tunnel when the engine is remote. PostgreSQL, MinIO and the
pipeline communicate over service DNS on an internal bridge. Webserver and daemon
also have ordinary outbound bridge access. PostgreSQL and MinIO do not.
Workers send inference to `http://litellm:4000/v1` on the internal bridge.
LiteLLM also publishes TCP `4000` on all IPv4 interfaces of the Docker host.
Use `http://<docker-host>:4000/v1` with model `qwen4-35b-a3b-fp8` and the
inference bearer key. The listener uses plaintext HTTP; restrict network access
to trusted clients. Only LiteLLM receives the upstream address, port and
credential through `CODEBENCH_LITELLM_ENV_FILE`. Configure
authentication or network access on the Qwen server itself to prevent direct
access from network peers. External lookups use `CODEBENCH_DNS_SERVER`
(default `1.1.1.1`). See [shared inference](docs/architecture/shared-inference.md)
for capacity measurement and rollout.

**MLflow tracking:** open `http://127.0.0.1:5000` on the Docker host (or
use a loopback-only tunnel to a remote host). Ingress publishes this port
alongside the existing UI on `3041`; MLflow itself is only on the internal
bridge and has no outbound bridge access. The webserver and daemon use
`MLFLOW_TRACKING_URI=http://mlflow:5000` over the internal bridge. No MLflow
credentials or extra `.env` settings are required. This server has no login;
keep port `5000` loopback-only and give access only to trusted users.

Compose builds `codebench/mlflow:3.18.0-isolated-v1` from the official
digest-pinned base in `deploy/mlflow.Dockerfile`. `stack.py up` builds the
wrapper when the local image is missing; to build just the wrapper from a clean
published release, run `docker compose --env-file .env build mlflow` against
the designated engine. Build `ingress` as well when rolling out the MLflow
listener (`codebench/ingress:isolated-v2`). SQLite metadata and server-proxied artifacts
live together in the separate `codebench_mlflow-data` volume. They survive
container replacement and are independent of the review database, MinIO and
dataset data. Include this volume in backups and do not remove it during
routine stack maintenance.

**Replacing a development installation:** start with empty project volumes and
rematerialize CAT-3; no historical data import is required. Drain any active
runs before retiring the old stack. Keep operator credentials and unrelated
data separate from the disposable dataset. `up` refuses to adopt unmarked
containers or volumes and never deletes them, including an unmarked volume
already using the reserved `codebench_mlflow-data` name. On the new stack
`prepare` runs through command deduplication; it does not start labeling.
