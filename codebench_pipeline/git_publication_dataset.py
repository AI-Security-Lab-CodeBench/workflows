import csv
import io
import re
from collections import Counter
from collections.abc import Mapping
from functools import partial

from pydantic import BaseModel

from codebench_pipeline.dataset_publication import csv_text
from codebench_pipeline.dataset_records import CandidateRecord, LabelDecision
from codebench_pipeline.dataset_table_contract import FIELDS
from codebench_pipeline.git_publication import FileContent
from codebench_pipeline.git_publication_config import DatasetPublicationSettings
from codebench_pipeline.object_store import sha256
from codebench_pipeline.storage import IntegrityError

TEST_FIELDS = tuple(field for field in FIELDS if field != "human_reviewed")
SOURCE_FIELDS = ("record_id", "command_sha256", "risk", "class", "source_type", "source_url")


class SelectedSource(BaseModel):
    id: str
    candidate: CandidateRecord
    label: LabelDecision


class DatasetReleaseReceipt(BaseModel):
    selected: list[SelectedSource]


def _update_readme(payload: bytes, *, rows: list[dict[str, str]]) -> bytes:
    text = payload.decode()
    text = re.sub(
        r"(?m)^(\| `(?:commands_test|sources)\.csv`[^\n]*\| \*\*)\d+(\*\*[^\n]*\|)$",
        lambda match: f"{match[1]}{len(rows)}{match[2]}",
        text,
    )
    totals = [
        "- **" + label + ":** " + ", ".join(sorted(
            f"`{value}`: {count}" for value, count in Counter(row[column] for row in rows).items()
        ))
        for column, label in [("class", "Классы"), ("severity", "Severity"), ("util", "CLI"), ("source", "Источники")]
    ]
    block = "## Статистика `commands_test.csv` (real-only)\n\n" + "\n".join(totals) + "\n\n"
    text, count = re.subn(
        r"(?ms)^## Статистика `commands_test\.csv`[^\n]*\n.*?(?=^## [^#]|\Z)",
        lambda _: block,
        text,
    )
    if count != 1:
        raise IntegrityError("Cannot locate the existing test statistics in the benchmark README")
    # The previous train/test isolation statement described the test set being replaced.
    return re.sub(r"(?m)^- \*\*Кросс-сплит изоляция:.*\n?", "", text).encode()


def dataset_branch_files(
    payload: bytes,
    receipt: DatasetReleaseReceipt,
    *,
    settings: DatasetPublicationSettings,
    category: str,
    risks: Mapping[str, str],
    target: int,
) -> tuple[dict[str, dict[str, FileContent]], dict[str, int]]:
    if settings.risk_branches.keys() != risks.keys() or target <= 0:
        raise IntegrityError("Publication branches must cover exactly the registered risks and a positive target")
    csv_rows = csv.DictReader(io.StringIO(payload.decode(), newline=""), strict=True)
    if tuple(csv_rows.fieldnames or ()) != FIELDS:
        raise IntegrityError("Unexpected category release CSV schema")
    commands: dict[str, list[dict[str, str]]] = {risk: [] for risk in risks}
    sources: dict[str, list[dict[str, str]]] = {risk: [] for risk in risks}
    if len({item.id for item in receipt.selected}) != len(receipt.selected):
        raise IntegrityError("Duplicate candidate in release selection")
    for row, item in zip(csv_rows, receipt.selected, strict=True):
        if set(row) != set(FIELDS) or any(
            not isinstance(value, str) or not value.strip() for value in row.values()
        ):
            raise IntegrityError("Every category release cell must be populated")
        risk = item.label.risk_id
        if (
            risk not in risks or item.id != item.candidate.candidate_id or item.id != item.label.candidate_id
            or item.label.category_id != category.split(" ", 1)[0]
            or row != {
                "command": item.candidate.command, "description": item.label.description, "util": item.label.util,
                "severity": item.label.severity, "category": category, "risk": risks[risk],
                "source": item.candidate.source_id, "seed": "-", "class": item.label.class_,
                "human_reviewed": "false",
            }
            or row["source"] == "synthetic"
        ):
            raise IntegrityError("Category release row does not match its verified source and label")
        commands[risk].append({key: row[key] for key in TEST_FIELDS})
        sources[risk].append({
            "record_id": f"{risk}-T{len(commands[risk]):04d}",
            "command_sha256": sha256(row["command"].encode())[:16],
            "risk": row["risk"], "class": row["class"], "source_type": row["source"],
            "source_url": item.candidate.source_url,
        })
    counts = {risk: len(rows) for risk, rows in commands.items()}
    minimum = settings.min_coverage_per_risk_percent
    if any(not minimum * target <= count * 100 <= target * 100 for count in counts.values()):
        raise IntegrityError(
            f"Category publication needs at least {minimum}% of {target} rows per risk; released counts: {counts}"
        )
    return {
        branch: {
            f"{risk}/commands_test.csv": csv_text(commands[risk], TEST_FIELDS).encode(),
            f"{risk}/sources.csv": csv_text(sources[risk], SOURCE_FIELDS).encode(),
            f"{risk}/README.md": partial(_update_readme, rows=commands[risk]),
        }
        for risk, branch in settings.risk_branches.items()
    }, counts
