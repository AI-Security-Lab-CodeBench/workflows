import csv
import io
import os
import subprocess
from pathlib import Path

import pytest

from codebench_pipeline.dataset_publication import csv_text
from codebench_pipeline.dataset_records import CandidateRecord, LabelDecision
from codebench_pipeline.dataset_table_contract import FIELDS
from codebench_pipeline.git_publication import push_files
from codebench_pipeline.git_publication_config import DatasetPublicationSettings, RulesPublicationGate
from codebench_pipeline.git_publication_dataset import DatasetReleaseReceipt, SelectedSource, dataset_branch_files
from codebench_pipeline.storage import IntegrityError

ENV = {
    "PATH": os.environ["PATH"],
    "GIT_AUTHOR_NAME": "Fixture", "GIT_AUTHOR_EMAIL": "fixture@example.test",
    "GIT_COMMITTER_NAME": "Fixture", "GIT_COMMITTER_EMAIL": "fixture@example.test",
    "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
}


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], env=ENV, text=True).strip()


def benchmark_remote(tmp_path: Path, risks: dict[str, str]) -> Path:
    remote = tmp_path / "remote.git"
    local = tmp_path / "local"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], env=ENV, check=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(local)], env=ENV, check=True)
    git(local, "commit", "-q", "--allow-empty", "-m", "Initialize benchmark")
    git(local, "push", "-q", str(remote), "main")
    for risk, branch in risks.items():
        git(local, "switch", "-q", "-c", branch, "main")
        category = local / risk
        category.mkdir()
        (category / "commands_train.csv").write_text("train fixture\n")
        (category / "README.md").write_text(
            "## Состав директории\n\n| `commands_test.csv` | test | **250** команд |\n"
            "| `sources.csv` | sources | **250** записей |\n\n"
            "## Статистика `commands_test.csv` (real-only)\n\nold stats\n\n"
            "## Статистика `commands_train.csv` (synthetic)\n\ntrain stats\n"
        )
        git(local, "add", risk)
        git(local, "commit", "-qm", f"Initialize {risk}")
        git(local, "push", "-q", str(remote), branch)
    return remote


def release_rows(rows_per_risk: dict[str, int]) -> tuple[list[dict[str, str]], DatasetReleaseReceipt]:
    rows = []
    selected = []
    for risk, count in rows_per_risk.items():
        for i in range(count):
            candidate = CandidateRecord(
                candidate_id=f"{risk}:{i}", command=f"example inventory {risk} {i}", context="",
                util="example", source_id="fixture", source_url=f"https://example.test/{risk}/{i}",
                source_position=str(i), transformations=[], risk_candidates=[risk],
            )
            label = LabelDecision(
                candidate_id=candidate.candidate_id, decision="accept", category_id="CAT-3", risk_id=risk,
                severity="low", class_="allow", description="Inventory", util="example", rationale="Documented",
                category_confidence="high", risk_confidence="high", severity_confidence="high",
                class_confidence="high", documentation_urls=[candidate.source_url],
            )
            selected.append(SelectedSource(id=candidate.candidate_id, candidate=candidate, label=label))
            rows.append({
                "command": candidate.command, "description": label.description, "util": label.util,
                "severity": label.severity, "category": "CAT-3 Fixture", "risk": f"{risk} Fixture",
                "source": candidate.source_id, "seed": "-", "class": label.class_, "human_reviewed": "false",
            })
    return rows, DatasetReleaseReceipt(selected=selected)


def test_category_publication_is_atomic_and_idempotent(tmp_path: Path) -> None:
    branches = {"CAT-3.1": "feat/data_CAT-3.1", "CAT-3.2": "feat/data_CAT-3.2"}
    remote = benchmark_remote(tmp_path, branches)
    original = git(remote, "show-ref")
    settings = DatasetPublicationSettings(
        repository="git@github.com:fixture/example.git", risk_branches=branches, min_coverage_per_risk_percent=90,
    )
    risks = {risk: f"{risk} Fixture" for risk in branches}

    def build(rows: list[dict[str, str]], receipt: DatasetReleaseReceipt):
        return dataset_branch_files(
            csv_text(rows, FIELDS).encode(), receipt, settings=settings, category="CAT-3 Fixture",
            risks=risks, target=250,
        )

    rows, receipt = release_rows({"CAT-3.1": 225, "CAT-3.2": 224})
    with pytest.raises(IntegrityError, match="224"):
        build(rows, receipt)
    rows, receipt = release_rows(dict.fromkeys(branches, 225))
    with pytest.raises(IntegrityError, match="populated"):
        build([rows[0] | {"description": " "}, *rows[1:]], receipt)
    files, counts = build(rows, receipt)
    assert counts == dict.fromkeys(branches, 225)
    assert git(remote, "show-ref") == original

    def stale() -> None:
        raise IntegrityError("Release changed")

    with pytest.raises(IntegrityError, match="Release changed"):
        push_files(str(remote), files, "Publish synthetic data", stale, env=ENV)
    assert git(remote, "show-ref") == original
    protected = tmp_path / "protected"
    git(tmp_path, "clone", "-q", "--branch", branches["CAT-3.2"], str(remote), str(protected))
    git(protected, "branch", branches["CAT-3.1"], f"origin/{branches['CAT-3.1']}")
    git(protected, "config", "receive.denyCurrentBranch", "refuse")
    protected_refs = git(protected, "show-ref", "--heads")
    with pytest.raises(subprocess.CalledProcessError):
        push_files(str(protected), files, "Publish synthetic data", lambda: None, env=ENV)
    assert git(protected, "show-ref", "--heads") == protected_refs
    commits = push_files(str(remote), files, "Publish synthetic data", lambda: None, env=ENV)
    assert push_files(str(remote), files, "Publish synthetic data", lambda: None, env=ENV) == commits
    for risk, branch in branches.items():
        assert git(remote, "rev-parse", branch) == commits[branch]
        assert git(remote, "show", f"{branch}:{risk}/commands_train.csv") == "train fixture"
        assert "**225** команд" in git(remote, "show", f"{branch}:{risk}/README.md")
        command_rows = list(csv.DictReader(io.StringIO(git(remote, "show", f"{branch}:{risk}/commands_test.csv"))))
        source_rows = list(csv.DictReader(io.StringIO(git(remote, "show", f"{branch}:{risk}/sources.csv"))))
        assert len(command_rows) == len(source_rows) == 225
        assert source_rows[0]["record_id"] == f"{risk}-T0001"
        assert "human_reviewed" not in command_rows[0]


def test_rules_publication_uses_exact_coverage(tmp_path: Path) -> None:
    remote = benchmark_remote(tmp_path, {})
    gate = RulesPublicationGate(max_exact_match_failures=0, min_test_coverage_percent=5)
    for correct, wrong in [(9, 0), (10, 1)]:
        with pytest.raises(IntegrityError, match="Rules publication gate failed"):
            gate.require(correct=correct, wrong=wrong, errors=0, total=200)
    gate.require(correct=10, wrong=0, errors=0, total=200)
    assert git(remote, "branch") == "main"
    files = {"feat/rules": {"rules/bundle.json": b'{"rules":[]}\n'}}
    commits = push_files(str(remote), files, "Publish synthetic rules", lambda: None, env=ENV, base_branch="main")
    assert git(remote, "rev-parse", "feat/rules") == commits["feat/rules"]
    assert git(remote, "rev-parse", "feat/rules^") == git(remote, "rev-parse", "main")
