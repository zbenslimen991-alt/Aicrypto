import unittest
import numpy as np

from aicrypto.training import ModelTournament


class TournamentTests(unittest.TestCase):
    def test_time_split_and_report_are_generated(self):
        rng = np.random.default_rng(12)
        rows = []
        for i in range(150):
            x = rng.normal(size=8).astype(float)
            label = int(x[0] + .25*x[1] > 0)
            ret = .012 if label else -.009
            rows.append({"x": x.tolist(), "label": label, "net_return": ret,
                         "signal_id": str(i)})
        report, artifact = ModelTournament(8, layers=2, width=4).run(rows)
        self.assertEqual(report["validation"], "chronological_60_20_20")
        self.assertEqual(report["train_samples"], 90)
        self.assertEqual(report["tune_samples"], 30)
        self.assertEqual(report["test_samples"], 30)
        self.assertIn("gbm", report["auc"])
        self.assertIn("nn", report["auc"])
        self.assertIn("ens", report["auc"])
        self.assertIn("gate_auc", report)
        self.assertIn("explainability", report)
        self.assertIsInstance(report["accepted"], bool)
        if not report["accepted"]:
            self.assertEqual(artifact, {})

    def test_small_dataset_is_not_accepted(self):
        rows = [{"x": [float(i), 1.0], "label": i % 2, "net_return": .01}
                for i in range(40)]
        report, artifact = ModelTournament(2, layers=2, width=3).run(rows)
        self.assertFalse(report["accepted"])
        self.assertEqual(report["reason"], "need_at_least_100_valid_closed_signals")
        self.assertEqual(artifact, {})


if __name__ == "__main__":
    unittest.main()
