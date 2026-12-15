"""Replay the portable tests in an exported rules finalization or release."""

import argparse
import json
from pathlib import Path

from codebench_pipeline.rules_artifacts import FinalizedRules
from codebench_pipeline.rules_contracts import EvaluationError
from codebench_pipeline.rules_engine import BashguardClient, bundle_fixture_failures, evaluate_fixtures
from codebench_pipeline.rules_registration_config import RulesRuntime
from codebench_pipeline.storage import IntegrityError


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path, help="Private JSON output of rules_finalize or rules_release.")
    parser.add_argument("--base-url", required=True, help="HTTP origin of the pinned Bashguard evaluator.")
    args = parser.parse_args(argv)
    try:
        artifact = FinalizedRules.model_validate_json(Path(args.artifact).read_bytes())
        runtime = RulesRuntime(base_url=args.base_url, version=artifact.pins.runtime_version)
    except (OSError, ValueError, IntegrityError):
        parser.error("Expected a readable, graded rules artifact and a valid Bashguard origin.")
    if not artifact.packages:
        parser.error("This artifact has no rules to test.")
    client = BashguardClient(runtime.base_url, runtime.version)
    failures: dict[str, list[str]] = {}
    cases = 0
    try:
        for package in artifact.packages:
            results = evaluate_fixtures(client, package)
            cases += len(results)
            failed = [row.id for row in results if not row.passed]
            if failed:
                failures[package.rule.id] = failed
        for owner, failed in bundle_fixture_failures(client, artifact.packages).items():
            failures.setdefault(owner, []).extend(failed)
    except EvaluationError as exc:
        parser.exit(1, f"Evaluator rejected the suite: {exc.diagnostic.code}\n")
    print(json.dumps({
        "bundle_sha256": artifact.bundle_sha256, "rules": len(artifact.packages), "cases": cases, "failures": failures,
    }))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
