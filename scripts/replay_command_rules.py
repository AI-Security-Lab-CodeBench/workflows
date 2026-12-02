"""Replay local construction drafts through the production finalizer and optional holdout scorer."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from pydantic import TypeAdapter

from codebench_pipeline.rules_contracts import Package
from codebench_pipeline.rules_corpus import Corpus
from codebench_pipeline.rules_engine import BashguardClient, evaluate_corpus, freeze_learned_bundle
from codebench_pipeline.rules_finalization import finalize_requirement_packages
from codebench_pipeline.rules_metrics import TrainFingerprint, score_holdout
from codebench_pipeline.rules_patterns import Requirement
from codebench_pipeline.typed_config import ConfigArtifact
from scripts.pattern_wave_trial import atomic


class CommandDrafts(ConfigArtifact):
    requirement: Requirement
    packages: tuple[Package, ...]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parser", required=True, type=Path)
    parser.add_argument("--runtime-version", required=True)
    parser.add_argument("--train", required=True, type=Path, help="Pinned Corpus export, including source URLs.")
    parser.add_argument("--drafts", required=True, type=Path, help="JSON array of {requirement, packages}.")
    parser.add_argument("--test", type=Path, help="Optional separate pinned test Corpus export.")
    parser.add_argument("--out", required=True, type=Path, help="New private output directory.")
    args = parser.parse_args()
    os.umask(0o077)
    binary = args.parser.resolve()
    if "sha256:" + hashlib.sha256(binary.read_bytes()).hexdigest() != args.runtime_version:
        parser.error("Parser bytes differ from --runtime-version")
    train = Corpus.model_validate_json(args.train.read_bytes())
    drafts = TypeAdapter(tuple[CommandDrafts, ...]).validate_json(args.drafts.read_bytes())
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    process = subprocess.Popen([binary, "-listen", "127.0.0.1:0"], stdout=subprocess.PIPE, text=True)
    try:
        assert process.stdout is not None
        client = BashguardClient("http://" + process.stdout.readline().strip(), args.runtime_version)
        final = finalize_requirement_packages(client, train, tuple((d.requirement, d.packages) for d in drafts))
        atomic(args.out / "finalization.json", final.evidence.model_dump_json().encode())
        if not final.can_freeze:
            raise ValueError("Bundle failed combined replay; see finalization.json")
        bundle = freeze_learned_bundle(final.packages)
        atomic(args.out / "bundle.json", bundle.model_dump_json().encode())
        print(f"Frozen: {len(bundle.rules)} rules; {final.evidence.combined.bundle_sha256}")
        if args.test:
            test = Corpus.model_validate_json(args.test.read_bytes())
            if test.split != "test" or test.digest == train.digest:
                raise ValueError("Expected a distinct pinned test corpus")
            receipt = evaluate_corpus(client, bundle, test)
            metrics = score_holdout(receipt, TrainFingerprint.from_corpus(train))
            atomic(args.out / "heldout.json", metrics.model_dump_json().encode())
            print(json.dumps(metrics.overall.model_dump()))
    finally:
        process.terminate()
        process.wait()


if __name__ == "__main__":
    main()
