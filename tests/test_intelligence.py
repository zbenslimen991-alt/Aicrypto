import unittest
import numpy as np

from aicrypto.intelligence import (
    build_ai_intelligence, model_drift, risk_monitor, strategy_arena,
    validate_mutations,
)


class IntelligenceTests(unittest.TestCase):
    def setUp(self):
        self.registry = [
            {"id": "alpha_5_raw", "base": "alpha", "window": 5, "transform": "raw"},
            {"id": "beta_5_raw", "base": "beta", "window": 5, "transform": "raw"},
        ]
        self.samples = []
        rng = np.random.default_rng(22)
        for i in range(300):
            label = i % 2
            alpha = (1.0 if label else -1.0) + float(rng.normal(0, 0.15))
            beta = float(rng.normal(0, 0.1))
            self.samples.append({
                "signal_id": f"s-{i}", "closed_ts": i + 1,
                "x": [alpha, beta], "label": label,
                "net_return": 0.02 if label else -0.015
            })

    def test_risk_monitor_reports_finite_metrics(self):
        result = risk_monitor(self.samples)
        self.assertEqual(result["closed_samples"], 300)
        self.assertGreater(result["profit_factor"], 1.0)
        self.assertTrue(np.isfinite(result["max_drawdown"]))

    def test_drift_detector_flags_shifted_feature(self):
        rows = []
        for i in range(300):
            rows.append({"closed_ts": i, "x": [0.0 if i < 250 else 4.0, 1.0]})
        result = model_drift(rows, self.registry)
        self.assertEqual(result["status"], "drift_detected")
        self.assertEqual(result["drifted_features"][0]["feature"], "alpha_5_raw")

    def test_genetic_candidate_requires_walk_forward_evidence(self):
        candidate = {
            "id": "mutation-alpha-difference-beta",
            "base": "alpha", "other": "beta", "window": 5,
            "operation": "difference", "transform": "raw",
            "status": "candidate"
        }
        result = validate_mutations(self.registry, [candidate], self.samples)
        self.assertEqual(result[0]["status"], "validated_candidate")
        self.assertEqual(result[0]["walk_forward"]["status"], "passed")
        self.assertEqual(len(result[0]["walk_forward"]["folds"]), 3)

    def test_strategy_arena_does_not_invent_missing_labels(self):
        result = strategy_arena(self.samples)
        self.assertEqual(result["status"], "awaiting_strategy_labels")
        attributed = [{**self.samples[0], "strategy": "TREND"},
                      {**self.samples[1], "strategy_tags": ["HAMMER"]}]
        names = {row["strategy"] for row in strategy_arena(attributed)["strategies"]}
        self.assertEqual(names, {"TREND", "HAMMER"})

    def test_ai_report_contains_all_diagnostic_tracks(self):
        report = build_ai_intelligence(self.samples, self.registry, {}, [])
        self.assertIn("risk_monitor", report)
        self.assertIn("model_drift", report)
        self.assertIn("strategy_arena", report)
        self.assertIn("genetic_evolution", report)
        self.assertIn("model_diagnostics", report)


if __name__ == "__main__":
    unittest.main()
