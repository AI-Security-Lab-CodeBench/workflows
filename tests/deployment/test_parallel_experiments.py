"""Host-side E2E: Docker is the boundary under test; never mount its socket into a worker."""

import signal
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from types import FrameType
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.stack import experiment_worker, materialize_selection  # noqa: E402


def output(*args: str) -> str:
    return subprocess.check_output(args, text=True, timeout=10).strip()


def expect_ready(worker: subprocess.Popen[str], marker: str) -> None:
    assert worker.stdout is not None
    for line in worker.stdout:
        if line.strip() == marker:
            return
    raise AssertionError(f"Experiment worker exited before {marker}")


def test_parallel_experiments(labeling_image: str, rules_image: str) -> None:
    prefix = f"codebench-e2e-{uuid4().hex}"
    volume = f"{prefix}-datasets"
    database = f"{prefix}-db"
    image_ids = [output("docker", "image", "inspect", "-f", "{{.Id}}", img)
                 for img in (labeling_image, rules_image)]
    assert image_ids[0] != image_ids[1], "Select two different app image IDs"
    baseline = ("docker", "inspect", "-f", "{{.Id}} {{.State.StartedAt}}", "codebench-webserver-1", "codebench-daemon-1")
    original = output(*baseline)
    with TemporaryDirectory() as directory:
        config = Path(directory) / "compose.yaml"
        # The only reachable peer is the disposable fixture database.
        config.write_text(f"""services:
  webserver:
    image: ${{CODEBENCH_APP_IMAGE:?}}
    labels:
      io.codebench.runtime: isolated-v1
    environment:
      PYTHONPATH: .:tests:tests/e2e
      PYTHONWARNINGS: ignore
      CODEBENCH_REVIEW_DATABASE_URL: host={database} dbname=codebench user=codebench_review password=fixture
    volumes:
      - scratch:/var/lib/codebench/datasets
volumes:
  scratch:
    external: true
    name: {volume}
networks:
  default:
    external: true
    name: {prefix}
""")
        compose = ["docker", "compose", "-p", "codebench", "--env-file", "/dev/null", "-f", str(config)]
        label = experiment_worker(compose, "labeling-1", labeling_image,
                                  ["python", "-u", "-c", Path(__file__).with_name("labeling_worker.py").read_text()],
                                  prefix=prefix)
        sample = materialize_selection("datasets/map_rules_train_sample_config,codebench/rules_train_sample")
        capture = materialize_selection("datasets/map_patterns_capture_config,codebench/patterns_capture", "CAT-3")
        serve = ["python", "-c", Path(__file__).with_name("rules_worker.py").read_text()]
        output("docker", "network", "create", "--internal", prefix)
        try:
            output("docker", "volume", "create", volume)
            output("docker", "run", "--pull", "never", "--rm", "-d", "--name", database, "--network", prefix,
                   "--tmpfs", "/var/lib/postgresql/data", "-e", "POSTGRES_DB=codebench",
                   "-e", "POSTGRES_PASSWORD=fixture-admin", "-e", "CODEBENCH_REVIEW_DATABASE_PASSWORD=fixture",
                   "codebench/review-db:isolated-v1")
            for _ in range(30):
                if subprocess.run(["docker", "exec", database, "pg_isready", "-h", "127.0.0.1"],
                                  capture_output=True, timeout=5).returncode == 0:
                    break
                sleep(0.5)
            else:
                raise RuntimeError("Disposable review database did not start")
            with subprocess.Popen(label, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as labeling:
                assert labeling.stdout and labeling.stdin
                try:
                    expect_ready(labeling, "LABELING_IN_FLIGHT")
                    container = f"{prefix}-labeling-1"
                    identity = output("docker", "inspect", "-f", "{{.Id}} {{.Image}}", container)
                    assert identity.split()[1] == image_ids[0]
                    busy = subprocess.run(experiment_worker(compose, "labeling-1", rules_image, ["true"], prefix=prefix),
                                          capture_output=True, text=True, timeout=15)
                    assert busy.returncode and "already in use" in busy.stderr, busy.stderr
                    subprocess.run(experiment_worker(compose, "rules-1", rules_image, sample, prefix=prefix),
                                   check=True, timeout=90)
                    rules = experiment_worker(compose, "rules-1", rules_image, serve + capture, prefix=prefix)
                    with subprocess.Popen(rules, stdout=subprocess.PIPE, text=True) as peer:
                        try:
                            expect_ready(peer, "RULES_WORKER_READY")
                            assert output("docker", "inspect", "-f", "{{.Image}}", f"{prefix}-rules-1") == image_ids[1]
                            peer.communicate(timeout=90)
                            assert peer.returncode == 0, "Rules capture failed"
                        finally:
                            if peer.poll() is None:
                                peer.kill()
                    assert output("docker", "inspect", "-f", "{{.Id}} {{.Image}}", container) == identity
                    print(f"Labeling {labeling_image} stayed active while rules {rules_image} ran and exited.")
                    report, _ = labeling.communicate("resume\n", timeout=60)
                    print(report)
                    assert labeling.returncode == 0 and "PASS base=" in report
                    assert output(*baseline) == original, "Baseline webserver or daemon restarted"
                finally:
                    if labeling.poll() is None:
                        subprocess.run(["docker", "rm", "-f", f"{prefix}-labeling-1"], capture_output=True, timeout=10)
                        labeling.kill()
        finally:
            for name in (f"{prefix}-rules-1", f"{prefix}-labeling-1", database):
                subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=10)
            output("docker", "network", "rm", prefix)
            output("docker", "volume", "rm", volume)


if __name__ == "__main__":
    def deadline(_signal: int, _frame: FrameType | None) -> None:
        raise TimeoutError("Parallel experiment E2E exceeded its execution budget")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(235)
    test_parallel_experiments(*sys.argv[1:])
