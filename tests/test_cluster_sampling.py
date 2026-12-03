from unittest import TestCase

from pydantic import JsonValue, ValidationError

from codebench_pipeline.batch_labeling_config import ClusterSample
from codebench_pipeline.command_screening import cluster_sample_positions


class ClusterSamplingTests(TestCase):
    def test_round_robin_is_seeded_and_independent_of_input_order(self) -> None:
        rows: list[dict[str, JsonValue]] = [
            {"candidate_id": f"{family}/{prefix}/{i}", "priority_family": family, "operation_prefix": prefix,
             "filter_decision": "eligible"}
            for family, prefix in [("A", "inspect"), ("B", "inspect"), ("unassigned", "")]
            for i in range(10)
        ]
        settings = ClusterSample(limit=7, seed=10)
        sample = cluster_sample_positions(rows, settings)
        self.assertEqual(list(sample.values()), list(range(1, 8)))
        self.assertEqual(sample, cluster_sample_positions(rows[::-1], settings))
        self.assertNotEqual(sample, cluster_sample_positions(rows, ClusterSample(limit=7, seed=11)))
        self.assertEqual(len({identity.rsplit("/", 1)[0] for identity in list(sample)[:3]}), 3)
        self.assertEqual(set(cluster_sample_positions(rows, ClusterSample(limit=200))), {str(row["candidate_id"]) for row in rows})
        limited = cluster_sample_positions(rows, ClusterSample(limit=200, per_cluster=1))
        self.assertEqual(len(limited), 3)
        self.assertEqual(cluster_sample_positions([], settings), {})
        self.assertEqual(cluster_sample_positions([{**row, "filter_decision": "needs_review"} for row in rows], settings), {})
        with self.assertRaises(ValidationError):
            ClusterSample(limit=0)
        with self.assertRaises(ValidationError):
            ClusterSample(limit=200, per_cluster=0)
