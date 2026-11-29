import unittest
from aicrypto.pattern_discovery import discover_feature_interactions


class DeepPatternDiscoveryTests(unittest.TestCase):
    def make_samples(self, count=600):
        rows = []
        for i in range(count):
            a = float((i % 30) / 30.0)
            b = float(((i * 7) % 31) / 31.0)
            # A repeatable nonlinear interaction: both high -> positive outcomes.
            ret = 0.012 if a > 0.66 and b > 0.66 else -0.004
            ret += ((i % 5) - 2) * 0.0002
            ts = 1_700_000_000 + i * 1000
            rows.append({"signal_id": str(i), "entry_ts": ts, "closed_ts": ts + 100,
                         "x": [a, b, float(i % 11)], "net_return": ret})
        return rows

    def test_discovers_repeated_pair_interaction_without_using_future_rows(self):
        report = discover_feature_interactions(
            self.make_samples(), ["rsi", "volume_z", "trend"], max_features=3,
            min_total_samples=120, min_train=20, min_validation=8, min_test=12
        )
        self.assertEqual(report["validation"], "chronological_60_20_20_purged")
        self.assertGreaterEqual(report["train_samples"], 20)
        self.assertGreaterEqual(report["test_samples"], 12)
        self.assertEqual(report["status"], "validated")
        self.assertGreaterEqual(len(report["winning_patterns"]), 1)
        for pattern in report["validated_patterns"]:
            self.assertEqual(pattern["status"], "validated_out_of_sample")
            self.assertGreaterEqual(pattern["samples"], 12)

    def test_insufficient_history_is_safe(self):
        report = discover_feature_interactions(
            self.make_samples(30), ["a", "b", "c"], min_total_samples=120
        )
        self.assertEqual(report["status"], "insufficient_history")
        self.assertEqual(report["validated_patterns"], [])


if __name__ == "__main__":
    unittest.main()
