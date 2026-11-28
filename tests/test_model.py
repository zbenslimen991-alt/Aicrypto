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

    def test_model_weights_round_trip(self):
        first = DeepSignalModel(input_size=12, layers=2, width=5)
        first.train_closed_samples([
            {"x": [0.1] * 12, "label": 1},
            {"x": [-0.1] * 12, "label": 0},
        ])
        state = first.state_dict()
        second = DeepSignalModel(input_size=12, layers=2, width=5)
        self.assertTrue(second.load_state_dict(state))
        self.assertAlmostEqual(first.predict([0.2] * 12), second.predict([0.2] * 12), places=7)


if __name__ == "__main__":
    unittest.main()
