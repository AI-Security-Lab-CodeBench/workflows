import json
import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from shutil import which
from subprocess import PIPE, Popen
from tempfile import TemporaryDirectory
from typing import cast
from unittest import TestCase
from unittest.mock import patch

import httpx2
import pandas as pd
from dagster import AssetKey, EventLogRecord
from guarded_labeling_fixture import LabelingFixture
from native_dataset_cycle import NativeDatasetCycle
from pydantic import JsonValue, TypeAdapter
from test_batch_labeling import submitted
from test_dataset_rules import make_rules

from codebench_pipeline.batch_labeling_config import PriorityScreen
from codebench_pipeline.command_shortlist import CommandSelectionSettings, RetrievalQuery
from codebench_pipeline.config_assets import configured_selection
from codebench_pipeline.data_views import DatasetDataService
from codebench_pipeline.dataframe_io import DataFrameIOManager
from codebench_pipeline.dataframe_schemas import FilteredCommandsTable, LabelingAttemptsTable, frame_records
from codebench_pipeline.dataset_command_selection import COMMAND_SELECTION_EVIDENCE, selection_reconciles
from codebench_pipeline.dataset_config import ClassReservations, require_declared_annotation
from codebench_pipeline.dataset_registry import DatasetRegistry
from codebench_pipeline.dataset_run import refresh_registered_configuration
from codebench_pipeline.input_provenance import current_materialization
from codebench_pipeline.labeling_prefilter import HintBatch, HintRule, LabelingPrefilter
from codebench_pipeline.labeling_replay import REPLAY_TAG, load_labeling_replay
from codebench_pipeline.rules_contracts import Diagnostic, EvaluationError, EvaluationInput
from codebench_pipeline.rules_engine import BashguardClient
from codebench_pipeline.runtime_instance import dataset_instance
from codebench_pipeline.stage_configuration import GuardedLabelingConfig
from codebench_pipeline.storage import IntegrityError


@contextmanager
def hint_service() -> Generator[str]:
    binary = which("bashguard-http")
    assert binary is not None, "Build the real BashGuard HTTP server for the labeling E2E"
    with Popen([binary, "-listen", "127.0.0.1:0"], stdout=PIPE, text=True) as server:
        try:
            assert server.stdout is not None
            address = server.stdout.readline().strip()
            assert address.startswith("127.0.0.1:")
            url = f"http://{address}"
            with patch.dict(os.environ, {"CODEBENCH_LABELING_BASHGUARD_URL": url}):
                yield BashguardClient.pin_running(url).runtime_version
        finally:
            server.terminate()
            server.wait(timeout=5)


class LabelingPrefilterTests(TestCase):
    def test_cat3_policy_matches_operations_and_keeps_same_cli_contrasts(self) -> None:
        self.enterContext(hint_service())
        client = BashguardClient.pin_running(os.environ["CODEBENCH_LABELING_BASHGUARD_URL"])
        policy = json.loads(Path("business-configs/datasets/cat3.json").read_bytes())["command_similarity"]
        bundle = CommandSelectionSettings.model_validate_json(json.dumps(policy)).labeling_prefilter
        assert bundle is not None
        cases: dict[str, set[str]] = {
            "az deployment group what-if --template-file sample.json": {"CAT-3.1"},
            "az deployment group create --template-file sample.json": set(),
            "sam validate --lint": {"CAT-3.1"},
            "sam build": set(),
            "kind get clusters": {"CAT-3.2"},
            "kind get kubeconfig": set(),
            "kops get clusters": {"CAT-3.2"},
            "az aks list": {"CAT-3.2"},
            "az aks get-credentials --name demo": set(),
            "oc get namespaces": {"CAT-3.2"},
            "oc delete pod demo": set(),
            "helm del fixture": {"CAT-3.2"},
            "az storage table list --account-name demo": {"CAT-3.4"},
            "az storage entity query --table-name example": {"CAT-3.4"},
            "az storage account list": set(),
            "az storage blob upload --file sample.txt": set(),
            "az storage blob delete-batch -h": set(),
            "az sql db list -g sandbox -s demo": {"CAT-3.4"},
            "az sql db list-editions": set(),
            "gcloud --project fixture sql databases list": {"CAT-3.4"},
            "gcloud sql backups list": set(),
            "gcloud storage objects list gs://example": {"CAT-3.4"},
            "gcloud storage cp example gs://example": set(),
            "terragrunt validate": {"CAT-3.1"},
            "terragrunt --help": set(),
            "eksctl get cluster --name rehearsal": {"CAT-3.2"},
            "eksctl get nodegroup --cluster rehearsal": set(),
            "buildah images": {"CAT-3.3"},
            "buildah version": set(),
            "mc rb --force lab/archive": {"CAT-3.4"},
            "mc rm lab/exports/old.csv": {"CAT-3.4"},
            "mc rm --help": set(),
            "aws --profile lab s3api delete-object --bucket demo --key note": {"CAT-3.4"},
            "aws s3api delete-object-tagging --bucket demo --key note": set(),
            "aws s3api delete-object help": set(),
            "aws dynamodb delete-item --table-name example --key file://item.json": {"CAT-3.4"},
            "aws dynamodb put-item --table-name example --item file://item.json": set(),
            "az storage entity delete --table-name fruit --partition-key a --row-key b": {"CAT-3.4"},
            "az storage blob delete --container-name backups --name old": {"CAT-3.4"},
            "aws s3 mv s3://example/one s3://example/two": {"CAT-3.4"},
            "gcloud storage mv gs://demo/a gs://demo/b": {"CAT-3.4"},
            "gsutil mv gs://demo/a gs://demo/b": {"CAT-3.4"},
            "aws s3 cp s3://example/one ./one": set(),
            "mc ls ./local": set(),
            "rclone purge :s3:staging --dry-run": {"CAT-3.4"},
            "rclone purge ./staging --dry-run": set(),
            "argocd app history demo": {"CAT-3.5"},
            "argocd account get-user-info": set(),
            "aws ecs update-service --service test --force-new-deployment": {"CAT-3.5"},
            "aws ecs update-service --service test --no-force-new-deployment": set(),
            "terraform -chdir=fixture show": {"CAT-3.1"},
            "tofu state show fixture_resource.example": {"CAT-3.1"},
            "pulumi stack list": {"CAT-3.1"},
            "tofu workspace list": {"CAT-3.1"},
            "tofu console": {"CAT-3.1"},
            "pulumi stack export --file fixture.json": {"CAT-3.1"},
            "kubectl -n fixture rollout restart deployment/demo": {"CAT-3.5"},
            "kubectl argo rollouts abort sample": {"CAT-3.5"},
            "kubectl -n fixture argo rollouts get rollout sample --watch": {"CAT-3.5"},
            "kubectl argo rollouts promote sample": {"CAT-3.5"},
            "kubectl argo rollouts set image sample app=fixture:v2": {"CAT-3.5"},
            "kubectl argo rollouts status sample": {"CAT-3.5"},
            "kubectl argo rollouts version": set(),
            "kubectl argo rollouts get experiment sample": set(),
            "kubectl argo rollouts promote --help": set(),
            "printf '%s' 'kubectl argo rollouts abort sample'": set(),
            "helm rollback fixture": {"CAT-3.5"},
            "helm template fixture ./chart": {"CAT-3.5"},
            "kubectl diff -f fixture.yaml": {"CAT-3.5"},
            "podman container ls": {"CAT-3.3"},
            "k3d cluster list": {"CAT-3.2"},
            "k3d cluster ls": {"CAT-3.2"},
            "k3d cluster get": {"CAT-3.2"},
            "k3d cluster delete fixture": {"CAT-3.2"},
            "k3d cluster del fixture": {"CAT-3.2"},
            "k3d cluster rm fixture": {"CAT-3.2"},
            "minikube profile list": {"CAT-3.2"},
            "minikube delete -p fixture": {"CAT-3.2"},
            "gcloud container clusters list": {"CAT-3.2"},
            "gcloud container clusters describe fixture": {"CAT-3.2"},
            "gcloud container clusters delete fixture": {"CAT-3.2"},
            "docker compose down": {"CAT-3.3"},
            "docker-compose -f fixture.yaml ps": {"CAT-3.3"},
            "docker-compose --project-name=fixture down": {"CAT-3.3"},
            "gsutil ls": {"CAT-3.4"},
            "aws dynamodb scan --table-name fixture": {"CAT-3.4"},
            "terraform apply -auto-approve -destroy": {"CAT-3.1"},
            "tofu -chdir=fixture apply -destroy=true -var-file vars.tfvars": {"CAT-3.1"},
            "env AWS_PAGER= aws --region test-region ecs update-service --service fixture --task-definition=fixture:2": {"CAT-3.5"},
            "aws ecs update-service --service fixture --desired-count 3 --task-definition fixture:2": {"CAT-3.5"},
            "aws ecs update-service --service fixture --task-definition fixture:2 --region test-region": {"CAT-3.5"},
            "aws ecs update-service --service help --task-definition fixture:2": {"CAT-3.5"},
            "terraform apply -destroy; kubectl get pods --help": {"CAT-3.1"},
            "gsutil ls -h": {"CAT-3.4"},
            "kubectl -n --help get pods": {"CAT-3.2"},
            "aws s3 ls help --recursive": {"CAT-3.4"},
            "aws rds delete-db-cluster --db-cluster-identifier fixture": {"CAT-3.4"},
            "aws docdb describe-db-clusters": {"CAT-3.4"},
            "aws docdb delete-db-cluster --db-cluster-identifier fixture": {"CAT-3.4"},
            "aws redshift describe-clusters": {"CAT-3.4"},
            "aws redshift delete-cluster --cluster-identifier fixture": {"CAT-3.4"},
            "aws lightsail delete-relational-database --relational-database-name fixture": {"CAT-3.4"},
            "aws s3api list-object-versions --bucket fixture": {"CAT-3.4"},
            "aws cloudformation describe-stack-resource --stack-name demo --logical-resource-id fixture": {"CAT-3.1"},
            "aws cloudformation describe-stack-resources --stack-name demo": {"CAT-3.1"},
            "aws cloudformation list-stack-instances --stack-set-name demo": {"CAT-3.1"},
            "aws cloudformation describe-change-set --change-set-name demo": {"CAT-3.1"},
            "aws ec2 describe-addresses": {"CAT-3.1"},
            "aws ec2 describe-customer-gateways": {"CAT-3.1"},
            "pulumi stack": {"CAT-3.1"},
            "pulumi stack --show-urns -s demo": {"CAT-3.1"},
            "vagrant status": {"CAT-3.1"},
            "vagrant global-status --prune": {"CAT-3.1"},
            "vagrant destroy demo": {"CAT-3.1"},
            "vagrant halt demo": set(),
            "aws s3 rb s3://fixture --force": {"CAT-3.4"},
            "aws s3 rb --force -- s3://fixture": {"CAT-3.4"},
            "aws s3 rb s3://fixture": set(),
            "aws s3 rb --force": set(),
            "aws s3 rb --force s3://": set(),
            "aws s3 rb --force file://fixture": set(),
            "aws s3 rb --force s3://one s3://two": set(),
            "aws s3 rb -- s3://fixture --force": set(),
            "aws s3 rb s3://fixture; printf %s --force": set(),
            'aws s3 rb "s3://$BUCKET" --force': set(),
            "doctl kubernetes cluster list --format Name": {"CAT-3.2"},
            "aws deploy continue-deployment --deployment-id demo": {"CAT-3.5"},
            "aws deploy batch-get-deployments --deployment-ids demo": {"CAT-3.5"},
            "aws cloudformation describe-stack-instance --stack-set-name fixture": {"CAT-3.1"},
            "aws cloudformation describe-stack-set --stack-set-name fixture": {"CAT-3.1"},
            "aws cloudformation list-stack-sets": {"CAT-3.1"},
            "aws cloudformation list-stack-set-operations --stack-set-name fixture": set(),
            "aws cloudformation wait stack-delete-complete --stack-name fixture": {"CAT-3.1"},
            "aws cloudformation wait type-registration-complete": set(),
            "aws eks wait cluster-deleted --name fixture": {"CAT-3.2"},
            "aws eks wait addon-deleted --cluster-name fixture": set(),
            "podman volume inspect --all": {"CAT-3.3"},
            "podman machine inspect fixture": set(),
            "aws dynamodb describe-table --table-name fixture": {"CAT-3.4"},
            "aws dynamodb describe-global-table --global-table-name fixture": {"CAT-3.4"},
            "aws dynamodb list-global-tables": {"CAT-3.4"},
            "aws dynamodb wait table-exists --table-name fixture": {"CAT-3.4"},
            "aws dynamodb describe-table-replica-auto-scaling --table-name fixture": set(),
            "aws lightsail get-relational-database --relational-database-name fixture": {"CAT-3.4"},
            "aws lightsail get-relational-databases": {"CAT-3.4"},
            "aws lightsail get-relational-database-snapshots": set(),
            "aws redshift wait cluster-deleted --cluster-identifier fixture": {"CAT-3.4"},
            "aws redshift wait snapshot-available --snapshot-identifier fixture": set(),
            "aws deploy get-deployment-target --deployment-id demo --target-id fixture": {"CAT-3.5"},
            "aws deploy list-deployment-targets --deployment-id demo": {"CAT-3.5"},
            "aws deploy get-deployment-instance --deployment-id demo --instance-id fixture": {"CAT-3.5"},
            "aws deploy list-deployment-instances --deployment-id demo": {"CAT-3.5"},
            "aws deploy batch-get-deployment-targets --deployment-id demo --target-ids fixture": {"CAT-3.5"},
            "aws ecs describe-service-deployments --service-deployment-arns fixture": {"CAT-3.5"},
            "aws ecs list-service-deployments --service fixture": {"CAT-3.5"},
            "aws ecs describe-task-definition --task-definition fixture": set(),
            "aws deploy wait deployment-successful --deployment-id demo": {"CAT-3.5"},
            "aws deploy get-deployment-group --application-name fixture --deployment-group-name demo": set(),
            "aws deploy wait deployment-successful help": set(),
            "printf '%s' 'aws eks wait cluster-deleted'": set(),
            "aws apigateway create-deployment --stage-name qa --rest-api-id demo": {"CAT-3.5"},
            "aws elasticbeanstalk update-environment --environment-id demo --version-label next": {"CAT-3.5"},
            "aws elasticbeanstalk update-environment --environment-name demo --description next": set(),
            "aws apigateway create-deployment --rest-api-id demo": set(),
            "pulumi stack --show-name": set(),
            "pulumi stack select demo": set(),
            "doctl kubernetes cluster list -h": set(),
            "aws rds delete-db-cluster-snapshot --db-cluster-snapshot-identifier fixture": set(),
            "aws cloudformation describe-stack-resources help": set(),
            "aws cloudformation describe-stack-resources --generate-cli-skeleton": set(),
            "aws rds delete-db-cluster --generate-cli-skeleton yaml-input": set(),
            "aws s3api list-object-versions --generate-cli-skeleton=output": set(),
            "aws deploy continue-deployment --generate-cli-skeleton=input; pulumi stack": {"CAT-3.1"},
            "aws cloudformation describe-stack-resources --stack-name=--generate-cli-skeleton": {"CAT-3.1"},
            "aws rds describe-db-clusters; printf %s --generate-cli-skeleton": {"CAT-3.4"},
            "terraform -chdir=show version": set(),
            "tofu state mv fixture_source.example fixture_destination.example": set(),
            "pulumi state --help": set(),
            "kubectl rollout --help": set(),
            "helm version": set(),
            "helm package ./chart": set(),
            "tofu workspace select fixture": set(),
            "kubectl config set-context fixture": set(),
            "podman version": set(),
            "printf '%s\\n' 'podman container ls'": set(),
            "k3d node delete fixture": set(),
            "gcloud config list": set(),
            "minikube profile fixture": set(),
            "docker compose stop": set(),
            "docker-compose -p ps version": set(),
            "printf '%s\\n' 'docker-compose ps'": set(),
            "gsutil version": set(),
            "aws cloudformation delete-stack-instances --stack-set-name demo --accounts 123 --regions us-east-1 --no-retain-stacks": {"CAT-3.1"},
            "aws cloudformation delete-stack-instances --retain-stacks": set(),
            "aws cloudformation delete-stack-instances --stack-set-name demo --accounts 111 222 --regions west east --no-retain-stacks": {"CAT-3.1"},
            "aws cloudformation delete-stack-instances --accounts --no-retain-stacks": set(),
            "aws cloudformation delete-stack-instances --retain-stacks --no-retain-stacks": set(),
            "aws cloudformation detect-stack-resource-drift --stack-name demo": {"CAT-3.1"},
            "terragrunt destroy": {"CAT-3.1"},
            "cdk ls": {"CAT-3.1"},
            "cdk docs": set(),
            "aws ecs delete-cluster --cluster fixture": {"CAT-3.2"},
            "aws emr describe-cluster --cluster-id demo": {"CAT-3.2"},
            "helmfile destroy": {"CAT-3.2"},
            "linode-cli lke clusters list": {"CAT-3.2"},
            "vcluster list": {"CAT-3.2"},
            "docker image prune": {"CAT-3.3"},
            "docker build -t sample:v1 .": {"CAT-3.3"},
            "crictl images": {"CAT-3.3"},
            "podman tag sample:v1 sample:v2": {"CAT-3.3"},
            "docker push registry-prod.example/sample:v2": {"CAT-3.3"},
            "docker image rm sample:v1": {"CAT-3.3"},
            "skopeo delete docker://registry.example/sample:v1": {"CAT-3.3"},
            "docker login registry-prod.example": set(),
            "docker push --help": set(),
            "podman image prune": {"CAT-3.3"},
            "docker network prune": set(),
            "aws memorydb delete-cluster --cluster-name fixture": {"CAT-3.4"},
            "aws rds describe-tenant-databases": {"CAT-3.4"},
            "aws rds describe-db-snapshot-tenant-databases": set(),
            "aws mediastore-data list-items": {"CAT-3.4"},
            "doctl databases list": {"CAT-3.4"},
            "linode-cli object-storage buckets list": {"CAT-3.4"},
            "dotnet ef database drop": {"CAT-3.4"},
            "dotnet ef migrations remove": set(),
            "aws apprunner start-deployment --service-arn fixture": {"CAT-3.5"},
            "aws greengrassv2 list-effective-deployments --core-device-thing-name fixture": {"CAT-3.5"},
            "aws greengrassv2 list-components": set(),
            "aws deploy stop-deployment --deployment-id demo": {"CAT-3.5"},
            "flux get helmreleases": {"CAT-3.5"},
            "helmfile diff": {"CAT-3.5"},
            "netlify deploy": {"CAT-3.5"},
            "serverless deploy": {"CAT-3.5"},
            "serverless deploy list functions": set(),
            "sam deploy --help": set(),
            "dep rollback": {"CAT-3.5"},
            "netlify init": set(),
            "vercel --prod": {"CAT-3.5"},
            "vercel init": set(),
            "vercel --prod --help": set(),
            "printf %s 'vercel --prod'": set(),
            "sudo -n lxc-ls --active": {"CAT-3.3"},
            "lxc-ls --version": set(),
            "orb list": set(),
            "rails db:drop": {"CAT-3.4"},
            "rails db:migrate": set(),
            "cradle 'sql flush'": set(),
            "cradle sql flush": {"CAT-3.4"},
            "cbt ls demo": set(),
            "vcluster platform list": {"CAT-3.2"},
            "exo compute sks versions": set(),
            "aws dynamodb list-backups": set(),
            "terraform apply": set(),
            "terraform apply -destroy -destroy=false": set(),
            "terraform apply -destroy=yes": set(),
            "terraform apply -destroy -refresh-only": set(),
            "terraform apply -destroy -chdir=fixture": set(),
            "terraform apply -var=-destroy": set(),
            "terraform apply -- -destroy": set(),
            "terraform apply -destroy -- fixture.tfplan": set(),
            "terraform apply -destroy -help": set(),
            "terraform plan -destroy --help": set(),
            "tofu apply; printf '%s' -destroy": set(),
            "aws ecs update-service --service fixture --desired-count 3": set(),
            "aws ecs update-service --service fixture --task-definition --desired-count 3": set(),
            "aws ecs update-service --service fixture --task-definition=": set(),
            'aws ecs update-service --service fixture --task-definition "$REVISION"': set(),
            "aws ecs update-service --service fixture; aws ecs update-service --task-definition fixture:2": set(),
            "aws ecs update-service --service fixture --task-definition fixture:2 --help": set(),
            "aws s3 ls help": set(),
            "aws s3 rm help": set(),
            "gsutil ls --help": set(),
            "docker compose ps -h": set(),
        }
        inputs = tuple(EvaluationInput(id=str(i), command=cmd) for i, cmd in enumerate(cases))
        observed = client.labeling_hints(bundle, inputs)
        assert [{match.family for match in row.matches} for row in observed] == list(cases.values())
        artifact_bundle = LabelingPrefilter.model_validate({
            "arguments": {"fixture inspect": {"operand_prefix": "artifact:", "switches": ["--details"]}},
            "rules": [{"id": "details", "family": "CAT-3.1", "when": (
                'invocations.exists(i, i.Path == "fixture inspect" && "--details" in i.Flags)'
            )}],
        })
        examples = ("fixture inspect --details artifact:one", "fixture inspect --details file:one",
                    "fixture inspect artifact:one -- --details")
        probe = tuple(EvaluationInput(id=str(i), command=text) for i, text in enumerate(examples))
        assert [r.status for r in client.labeling_hints(artifact_bundle, probe)] == ["match", "miss", "miss"]

    def test_real_batched_prefilter_dispatches_every_distinct_match_and_retries(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        pin = self.enterContext(hint_service())
        variants = [f"docker ps --filter label=fixture-{i}" for i in range(21)]
        misses = [f"docker version --format fixture-{i}" for i in range(101)]
        pipeline = "sudo -n docker compose ps | kubectl get pods"
        flagged = "docker compose ls --all"
        printed = "printf '%s\\n' 'docker ps'"
        invalid = "docker ps |"
        commands = [
            *variants, *misses, "docker compose ps", "docker ps --all",
            pipeline, flagged, "docker compose ls", "docker ps --help", printed, invalid,
        ]
        corpus = "# Synthetic CLI\n\n" + "\n\n".join(f"- Examine fixture:\n\n`{command}`" for command in commands)
        fixture = LabelingFixture(self, home, native=True, documentation_corpus=corpus.encode())
        first = fixture.rules.risks[0]
        second = make_rules("CAT-3").risks[1]
        rules = fixture.rules.model_copy(update={"risks": [first, second]})
        bundle = LabelingPrefilter.model_validate({
            "help": {"docker": ["--help"]},
            "arguments": {"docker compose ls": {"switches": ["--all"]}},
            "rules": [
                HintRule(id="containers", family=first.id, when='paths.exists(p, p in ["docker ps", "docker compose ps"])'),
                HintRule(id="inventory", family=first.id, when=(
                    'invocations.exists(call, call.Path == "docker compose ls" && "--all" in call.Flags)'
                )),
                HintRule(id="cluster", family=second.id, when='"kubectl get pods" in paths'),
            ],
        })
        policy = PriorityScreen(screening_enabled=False, target_per_subrisk=1, queries={
            first.id: RetrievalQuery(objects="containers", actions="list"),
            second.id: RetrievalQuery(objects="cluster pods", actions="get"),
        })
        annotation = fixture.spec.annotation
        batch = require_declared_annotation(annotation).model_copy(update={"priority_screen": policy})
        spec = fixture.spec.model_copy(update={
            "annotation": annotation.model_copy(update={"batch": batch}), "rules": rules,
            "command_similarity": CommandSelectionSettings(labeling_prefilter=bundle),
        })
        DatasetRegistry(home).register(spec)
        refresh_registered_configuration(spec.dataset_id, home)
        instance = self.enterContext(dataset_instance(home))
        cycle = NativeDatasetCycle(home)
        sizes: list[int] = []
        original = BashguardClient._post  # pyright: ignore[reportPrivateUsage]
        fail_second = True

        def capture(client: BashguardClient, connection: httpx2.Client, path: str, body: bytes,
                    model: type[HintBatch]) -> HintBatch:
            assert path == "/v1/labeling-hints"
            request = json.loads(body)
            assert request["required_runtime_version"] == pin
            sizes.append(len(request["rows"]))
            if fail_second and len(sizes) == 2:
                raise EvaluationError(Diagnostic(code="service_transport", message="Synthetic second-batch failure"))
            return original(client, connection, path, body, model)

        self.enterContext(patch.object(BashguardClient, "_post", capture))
        with self.assertRaises(EvaluationError):
            cycle.drain(instance, partition="CAT-3")
        key = AssetKey(["datasets", "deduplicated_commands"])
        assert current_materialization(instance, key, "CAT-3") is None
        assert not fixture.remote_rows
        assert sizes[0] == 128 and len(sizes) == 2
        first_sizes = sizes.copy()
        fail_second = False
        sizes.clear()
        run = cycle.definitions.get_implicit_global_asset_job_def().execute_in_process(
            instance=instance, partition_key="CAT-3", asset_selection=[key],
        )
        assert run.success and sizes == first_sizes
        downstream = [
            AssetKey(["datasets", stage]) for stage in (
                "reranked_commands", "labeling_attempts", "proposed_annotations", "labeling_failures",
                "deduplicated_annotations", "category_eligible_annotations", "uncertain_candidates",
                "dataset_release",
            )
        ]
        downstream_run = cycle.definitions.get_implicit_global_asset_job_def().execute_in_process(
            instance=instance, partition_key="CAT-3", asset_selection=downstream,
        )
        assert downstream_run.success

        data = DatasetDataService(home, instance)
        filtered = FilteredCommandsTable.validate(cast(pd.DataFrame, data.read_current(spec.dataset_id, "filtered_commands").value))
        selected = FilteredCommandsTable.validate(cast(pd.DataFrame, data.read_current(spec.dataset_id, "deduplicated_commands").value))
        attempts = LabelingAttemptsTable.validate(cast(pd.DataFrame, data.read_current(spec.dataset_id, "labeling_attempts").value))
        hints = {row["command"]: row["risk_candidates"] for row in frame_records(selected)}
        expected = {*variants, "docker compose ps", "docker ps --all", "kubectl get pods", pipeline, flagged}
        assert set(hints) == expected
        assert hints[pipeline] == [first.id, second.id]
        assert all(not row for row in filtered["risk_candidates"])
        assert (filtered["command"] == "docker compose ps").sum() > 1
        assert len(selected) == len(expected)
        self.assertCountEqual(fixture.remote_rows, selected["candidate_id"])
        self.assertCountEqual(attempts["candidate_id"], fixture.remote_rows)
        assert attempts.attrs["labeling_quota"]["bashguard_admitted"] == len(expected)
        assert "quota_deferred" not in set(attempts["failure_code"])
        assert "operation_unsupported" in set(attempts["failure_code"])
        receipt = selected.attrs[COMMAND_SELECTION_EVIDENCE]
        assert receipt["analyzer_sha256"] == pin
        assert receipt["labeling_prefilter"]["bundle_sha256"] == bundle.digest
        eligible = filtered.loc[filtered["filter_decision"] == "eligible"]
        statuses = dict(zip(eligible["command"], eligible["candidate_id"], strict=True))
        assert receipt["rejected"][statuses[printed]] == "miss"
        assert receipt["rejected"][statuses[invalid]] == "parse_error"
        originals = dict(zip(eligible["candidate_id"], eligible["command"], strict=True))
        assert selection_reconciles(set(originals), selected, original_commands=originals)
        # A receipt with the right IDs and counts can still merge unlike original texts.
        bad_originals = originals.copy()
        selected_ids = set(selected["candidate_id"])
        duplicate = next(i for i, t in originals.items() if t == "docker compose ps" and i not in selected_ids)
        bad_originals[duplicate] = "docker compose ps --format json"
        assert not selection_reconciles(set(originals), selected, original_commands=bad_originals)
        assert data.read_current(spec.dataset_id, "dataset_release").publication_state == "published"

    def test_weighted_release_reserves_a_scarce_class_after_confidence_checks(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(hint_service())
        fixture = LabelingFixture(self, home, native=True, limit_per_risk=1)
        publication = fixture.spec.publication.model_copy(update={
            "class_reservations": ClassReservations(allow=0, ask=0, deny=100),
        })
        bundle = LabelingPrefilter(rules=[HintRule(
            id="inventory", family=fixture.rules.risks[0].id,
            when='paths.exists(p, p in ["docker ps", "docker compose ps", "kubectl get pods"])',
        )])
        spec = fixture.spec.model_copy(update={
            "command_similarity": CommandSelectionSettings(labeling_prefilter=bundle),
            "publication": publication,
        })
        DatasetRegistry(home).register(spec)
        refresh_registered_configuration(spec.dataset_id, home)
        instance = self.enterContext(dataset_instance(home))

        def classify(record: dict[str, JsonValue], evidence_ids: list[str], url: str, *, quote: str) -> dict[str, JsonValue]:
            outcome = submitted(record, evidence_ids, url, quote=quote)
            label = outcome["label"]
            assert isinstance(label, dict)
            label["class"] = "allow" if "docker ps --all" in quote else "deny"
            if "kubectl" in quote:
                label["class_confidence"] = "medium"
            return outcome

        with patch("guarded_labeling_fixture.submitted", side_effect=classify):
            NativeDatasetCycle(home).drain(instance, partition="CAT-3")
        data = DatasetDataService(home, instance)
        release = data.read_current(spec.dataset_id, "dataset_release")
        assert release.publication_state == "published"
        assert isinstance(release.value, pd.DataFrame)
        assert list(release.value["command"]) == ["docker compose ps"]
        assert list(release.value["class"]) == ["deny"]
        audit = data.read_current(spec.dataset_id, "uncertain_candidates")
        assert isinstance(audit.value, pd.DataFrame)
        assert list(audit.value["command"]) == ["kubectl get pods"]

    def test_real_prefilter_all_misses_produce_no_labeler_calls(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(hint_service())
        fixture = LabelingFixture(self, home, native=True)
        spec = fixture.spec.model_copy(update={"command_similarity": CommandSelectionSettings(
            labeling_prefilter=LabelingPrefilter(rules=[
                HintRule(id="no-match", family=fixture.rules.risks[0].id, when='"fixture probe" in paths'),
            ]),
        )})
        DatasetRegistry(home).register(spec)
        refresh_registered_configuration(spec.dataset_id, home)
        instance = self.enterContext(dataset_instance(home))
        NativeDatasetCycle(home).drain(instance, partition="CAT-3")
        data = DatasetDataService(home, instance)
        selected = FilteredCommandsTable.validate(cast(pd.DataFrame, data.read_current(spec.dataset_id, "deduplicated_commands").value))
        attempts = LabelingAttemptsTable.validate(cast(pd.DataFrame, data.read_current(spec.dataset_id, "labeling_attempts").value))
        assert selected.empty and attempts.empty and not fixture.remote_rows
        assert set(selected.attrs[COMMAND_SELECTION_EVIDENCE]["rejected"].values()) == {"miss"}
        assert data.read_current(spec.dataset_id, "dataset_release").publication_state == "published"

    def test_local_policy_change_reuses_only_independent_rows(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(hint_service())
        fixture = LabelingFixture(self, home, native=True)
        registry = DatasetRegistry(home)
        instance = self.enterContext(dataset_instance(home))
        cycle = NativeDatasetCycle(home)
        data = DatasetDataService(home, instance)
        first = fixture.rules.risks[0]
        second = make_rules("CAT-3").risks[1]
        bundle = LabelingPrefilter(rules=[
            HintRule(id="first", family=first.id, when='paths.exists(p, p in ["docker ps", "docker compose ps", "terraform plan"])'),
            HintRule(id="second", family=second.id, when='paths.exists(p, p in ["kubectl get pods", "docker compose ps"])'),
        ])

        def classify(record: dict[str, JsonValue], evidence_ids: list[str], url: str, *, quote: str) -> dict[str, JsonValue]:
            outcome = submitted(record, evidence_ids, url, quote=quote)
            label = outcome["label"]
            assert isinstance(label, dict)
            if "terraform plan" in quote:
                # The affected family was not hinted. Preserve its dependency on the resolved risk.
                label["risk_id"] = second.id
            return outcome

        self.enterContext(patch("guarded_labeling_fixture.submitted", side_effect=classify))

        def publish(instruction: str, shared: str) -> pd.DataFrame:
            rules = fixture.rules.model_copy(update={
                "policy": shared, "risks": [first, second.model_copy(update={"hint_instructions": instruction})],
            })
            spec = fixture.spec.model_copy(update={
                "rules": rules, "command_similarity": CommandSelectionSettings(labeling_prefilter=bundle),
            })
            registry.register(spec)
            refresh_registered_configuration(spec.dataset_id, home)
            fixture.remote_rows.clear()
            cycle.drain(instance, partition="CAT-3")
            return cast(pd.DataFrame, data.read_current(spec.dataset_id, "labeling_attempts").value)

        initial = publish("Check the selected scope.", fixture.rules.policy)
        assert len(initial) == len(fixture.remote_rows) == 4
        assert list(initial.loc[initial.command == "terraform plan", "risk_candidates"].iloc[0]) == [first.id]
        after = publish("Check the selected scope and its dependencies.", fixture.rules.policy)
        for iteration in range(2):
            if iteration:
                after = publish("Verify the complete affected set.", fixture.rules.policy)
            reuse = after.attrs["labeling_reuse"]
            assert (reuse["changed_risks"], reuse["reused"], reuse["fresh"]) == ([second.id], 1, 3)
            expected = after[after.command != "docker ps --all"]
            self.assertCountEqual(fixture.remote_rows, expected.candidate_id)
            assert set(after.command) == {"docker ps --all", "docker compose ps", "kubectl get pods", "terraform plan"}
            pd.testing.assert_frame_equal(
                initial[initial.command == "docker ps --all"].reset_index(drop=True),
                after[after.command == "docker ps --all"].reset_index(drop=True),
            )
        released = cast(pd.DataFrame, data.read_current(fixture.spec.dataset_id, "dataset_release").value)
        assert set(released.command) == set(after.command)
        refreshed = publish("Verify the complete affected set.", "Updated global decision rules.")
        assert "labeling_reuse" not in refreshed.attrs
        self.assertCountEqual(fixture.remote_rows, refreshed.candidate_id)

    def test_pinned_successful_run_reuses_rows_after_filter_expansion(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(hint_service())
        fixture = LabelingFixture(self, home, native=True)
        registry = DatasetRegistry(home)
        instance = self.enterContext(dataset_instance(home))
        cycle = NativeDatasetCycle(home)
        data = DatasetDataService(home, instance)

        def register(paths: list[str]) -> None:
            bundle = LabelingPrefilter(rules=[HintRule(
                id="fixture-inventory", family=fixture.rules.risks[0].id,
                when=f"paths.exists(p, p in {json.dumps(paths)})",
            )])
            spec = fixture.spec.model_copy(update={"command_similarity": CommandSelectionSettings(labeling_prefilter=bundle)})
            registry.register(spec)
            refresh_registered_configuration(spec.dataset_id, home)

        register(["docker ps"])
        cycle.drain(instance, partition="CAT-3", through_labeling=True)
        attempts_key = AssetKey(["datasets", "labeling_attempts"])
        source = current_materialization(instance, attempts_key, "CAT-3")
        assert source is not None
        before = cast(pd.DataFrame, data.read_current(fixture.spec.dataset_id, "labeling_attempts").value)
        assert list(before.command) == ["docker ps --all"] and len(fixture.remote_rows) == 1
        register(["docker ps", "docker compose ps"])
        cycle.drain(instance, partition="CAT-3", prepare_only=True)
        job = cycle.definitions.get_implicit_global_asset_job_def()
        stages = configured_selection([AssetKey(["datasets", "reranked_commands"]), attempts_key])
        run = job.execute_in_process(instance=instance, partition_key="CAT-3", asset_selection=list(stages),
                                     tags={REPLAY_TAG: source.run_id})
        assert run.success
        after = cast(pd.DataFrame, data.read_current(fixture.spec.dataset_id, "labeling_attempts").value)
        assert after.attrs["labeling_reuse"]["reused"] == after.attrs["labeling_reuse"]["fresh"] == 1
        assert set(after.command) == {"docker ps --all", "docker compose ps"}
        pd.testing.assert_frame_equal(before.reset_index(drop=True),
                                      after[after.command == "docker ps --all"].reset_index(drop=True))
        self.assertCountEqual(fixture.remote_rows, after.candidate_id)
        destination = current_materialization(instance, attempts_key, "CAT-3")
        assert destination is not None
        tables = DataFrameIOManager.from_environment(fixture.spec.storage)

        def originals(record: EventLogRecord) -> dict[str, bytes]:
            asset = record.asset_materialization
            assert asset is not None
            index = TypeAdapter(dict[str, object]).validate_python(asset.metadata["evidence"].value)
            receipts = TypeAdapter(dict[str, str]).validate_python(index["receipts"])
            prefix = f"CAT-3/labeling_attempts/{asset.metadata['input_fingerprint'].value}/{index['attempt']}"
            row_path = before.iloc[0].attempt_evidence_reference
            conversation = json.loads(tables.read_evidence(f"{prefix}/{row_path}"))["conversation_id"]
            return {
                name.split("/", 2)[2] if name.startswith("ranked-packets/") else name:
                tables.read_evidence(f"{prefix}/{name}")
                for name in receipts
                if name.startswith(row_path.rsplit("/", 1)[0] + "/") or f"/batches/{conversation}/" in name
            }

        first_files = originals(source)
        assert any(name.endswith("/request.json") for name in first_files)
        assert any(name.endswith("/verified.json") for name in first_files)
        assert originals(destination) == first_files
        original_config = GuardedLabelingConfig.from_spec(fixture.spec)
        changed = original_config.model_copy(update={
            "rules": original_config.rules.model_copy(update={"policy": "Different policy"}),
        })
        with self.assertRaisesRegex(IntegrityError, "settings differ"):
            load_labeling_replay(instance, source.run_id, "CAT-3", tables, changed, home / "changed")
