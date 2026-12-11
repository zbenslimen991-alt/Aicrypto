import unittest
import numpy as np

from aicrypto.model import DeepSignalModel


class DeepModelTests(unittest.TestCase):
    def test_closed_samples_with_old_and_news_enriched_vectors_train(self):
        model = DeepSignalModel(input_size=10, layers=3, width=4)
        samples = [
            {"x": np.arange(8, dtype=np.float32).tolist(), "label": 1},
            {"x": np.arange(10, dtype=np.float32).tolist(), "label": 0},
            {"x": (np.arange(10, dtype=np.float32) * -1).tolist(), "label": 1},
        ]
        result = model.train_closed_samples(samples, epochs=1)
        self.assertEqual(result["trained"], 3)
        self.assertTrue(0.0 <= model.predict(samples[0]["x"]) <= 1.0)
        self.assertEqual(model.scaler_count, 3)

    def test_weighted_training_keeps_all_closed_samples(self):
        model = DeepSignalModel(input_size=3, layers=2, width=4)
        samples = [
            {"x": [1.0, 0.0, 0.0], "label": 0},
            {"x": [0.0, 1.0, 0.0], "label": 0},
            {"x": [0.0, 0.0, 1.0], "label": 1},
        ]
        result = model.train_closed_samples(samples, epochs=1,
                                            sample_weights=[0.75, 0.75, 1.5])
        self.assertEqual(result["trained"], 3)
        self.assertEqual(result["samples"], 3)
        self.assertEqual(model.scaler_count, 3)

    def test_scaler_history_is_merged_across_training_cycles(self):
        model = DeepSignalModel(input_size=2, layers=2, width=3)
        model.train_closed_samples([
            {"x": [0.0, 10.0], "label": 0},
            {"x": [2.0, 12.0], "label": 1},
        ])
        first_mean = model.mu.copy()
        model.train_closed_samples([
            {"x": [100.0, 110.0], "label": 0},
            {"x": [102.0, 112.0], "label": 1},
        ])
        self.assertEqual(model.scaler_count, 4)
        np.testing.assert_allclose(model.mu, [[51.0, 61.0]], atol=1e-5)
        self.assertFalse(np.array_equal(first_mean, model.mu))

    def test_model_weights_and_scaler_round_trip(self):
        first = DeepSignalModel(input_size=12, layers=2, width=5)
        first.train_closed_samples([
            {"x": [0.1] * 12, "label": 1},
            {"x": [-0.1] * 12, "label": 0},
        ])
        state = first.state_dict()
        second = DeepSignalModel(input_size=12, layers=2, width=5)
        self.assertTrue(second.load_state_dict(state))
        self.assertAlmostEqual(first.predict([0.2] * 12), second.predict([0.2] * 12), places=7)
        self.assertEqual(second.scaler_count, first.scaler_count)
        np.testing.assert_allclose(second.scaler_m2, first.scaler_m2)

    def test_rejects_wrong_architecture_and_invalid_labels(self):
        model = DeepSignalModel(input_size=3, layers=2, width=4)
        bad_arch = model.state_dict()
        bad_arch["layers"] = 3
        self.assertFalse(model.load_state_dict(bad_arch))
        result = model.train_closed_samples([
            {"x": [1, 2, 3], "label": 2},
            {"x": [2, 3, 4], "label": float("nan")},
        ])
        self.assertEqual(result["trained"], 0)
        self.assertEqual(result["reason"], "insufficient_valid_closed_signals")


if __name__ == "__main__":
    unittest.main()
