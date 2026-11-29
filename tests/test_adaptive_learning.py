import unittest
from aicrypto.adaptive_learning import build_adaptive_learning


class AdaptiveLearningTests(unittest.TestCase):
    def test_detects_recent_strategy_degradation(self):
        rows = []
        for i in range(80):
            ret = 0.01 if i < 50 else -0.01
            ts = 1_700_000_000 + i * 1000
            rows.append({"signal_id": str(i), "entry_ts": ts, "closed_ts": ts + 100,
                         "net_return": ret, "strategy_tags": ["PULLBACK"],
                         "timeframe": "1H", "market_regime": "bullish_trend"})
        report = build_adaptive_learning(rows, min_recent=20, min_baseline=30,
                                         recent_window=30, baseline_window=40)
        self.assertEqual(report["status"], "observed")
        self.assertEqual(report["cohort_results"][0]["status"], "performance_degraded")
        self.assertLess(report["cohort_results"][0]["advisory_weight"], 1.0)
        self.assertEqual(report["policy"], "advisory_only_no_signal_or_champion_gating")

    def test_every_closed_sample_is_counted_beyond_recent_and_baseline_windows(self):
        rows=[]
        for i in range(250):
            ts=1_700_000_000+i*1000
            rows.append({"signal_id":str(i),"entry_ts":ts,"closed_ts":ts+100,
                         "net_return":0.002 if i%2 else -0.001,
                         "strategy_tags":["PULLBACK"],"timeframe":"1H",
                         "market_regime":"range"})
        report=build_adaptive_learning(rows,recent_window=30,baseline_window=90,
                                       min_recent=20,min_baseline=30)
        self.assertEqual(report["input_samples"],250)
        self.assertEqual(report["valid_unique_samples"],250)
        self.assertEqual(report["samples_in_cohorts"],250)

    def test_handles_insufficient_history(self):
        report = build_adaptive_learning([])
        self.assertEqual(report["status"], "insufficient_history")
        self.assertEqual(report["cohort_results"], [])


if __name__ == "__main__":
    unittest.main()
