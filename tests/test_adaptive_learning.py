import unittest
from aicrypto.adaptive_learning import (build_adaptive_learning, build_entry_learning,
    entry_learning_adjustment, strategy_learning_adjustment)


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

    def test_legacy_samples_without_strategy_tags_are_not_dropped(self):
        rows=[]
        for i in range(40):
            ts=1_700_000_000+i*1000
            rows.append({"signal_id":str(i),"entry_ts":ts,"closed_ts":ts+100,
                         "net_return":0.002 if i%2 else -0.001,
                         "strategy_selected":"PULLBACK","timeframe":"1H",
                         "market_regime":"range"})
        report=build_adaptive_learning(rows,min_recent=10,min_baseline=10,
                                       recent_window=10,baseline_window=20)
        self.assertEqual(report["valid_unique_samples"],40)
        self.assertEqual(report["samples_in_cohorts"],40)
        self.assertEqual(report["cohorts"],1)
        self.assertEqual(report["cohort_results"][0]["strategy"],"PULLBACK")

    def test_unclassified_legacy_samples_remain_visible(self):
        rows=[{"signal_id":str(i),"entry_ts":1700000000+i*1000,
               "closed_ts":1700000100+i*1000,"net_return":0.001}
              for i in range(5)]
        report=build_adaptive_learning(rows)
        self.assertEqual(report["valid_unique_samples"],5)
        self.assertEqual(report["samples_in_cohorts"],5)
        self.assertEqual(report["samples_without_strategy"],5)
        self.assertEqual(report["cohort_results"][0]["strategy"],"UNCLASSIFIED")


    def test_strategy_learning_adjustment_uses_validated_cohort_for_ranking(self):
        report={"cohort_results":[{
            "strategy":"BREAKOUT","timeframe":"1H","market_regime":"trend",
            "status":"performance_improved","advisory_weight":1.15,
            "recent":{"samples":30},"baseline":{"samples":90}}]}
        result=strategy_learning_adjustment(report,["BREAKOUT"],"1H","trend")
        self.assertTrue(result["applied"])
        self.assertEqual(result["score_multiplier"],1.10)
        self.assertEqual(result["matched_cohorts"][0]["strategy"],"BREAKOUT")

    def test_strategy_learning_does_not_apply_with_insufficient_history(self):
        report={"cohort_results":[{
            "strategy":"BREAKOUT","timeframe":"1H","market_regime":"trend",
            "status":"collecting_history","advisory_weight":1.0,
            "recent":{"samples":5},"baseline":{"samples":0}}]}
        result=strategy_learning_adjustment(report,["BREAKOUT"],"1H","trend")
        self.assertFalse(result["applied"])
        self.assertEqual(result["score_multiplier"],1.0)

    def test_strategy_learning_matches_timeframe_and_regime(self):
        report={"cohort_results":[{
            "strategy":"BREAKOUT","timeframe":"4H","market_regime":"range",
            "status":"performance_degraded","advisory_weight":0.85,
            "recent":{"samples":30},"baseline":{"samples":90}}]}
        result=strategy_learning_adjustment(report,["BREAKOUT"],"1H","trend")
        self.assertFalse(result["applied"])
        self.assertEqual(result["score_multiplier"],1.0)

    def test_handles_insufficient_history(self):
        report = build_adaptive_learning([])
        self.assertEqual(report["status"], "insufficient_history")
        self.assertEqual(report["cohort_results"], [])


    def test_learns_repeated_stop_loss_by_symbol_timeframe_and_entry_region(self):
        rows=[]
        for i in range(10):
            rows.append({"signal_id":f"btc-{i}","symbol":"BTC-USDT","timeframe":"1H",
                         "entry_region":"high","exit_reason":"STOP_LOSS" if i<8 else "TAKE_PROFIT",
                         "net_return":-0.02 if i<8 else 0.05})
        report=build_entry_learning(rows,min_cohort=8)
        region=next(x for x in report["cohorts"] if x["entry_region"]=="high")
        self.assertEqual(region["status"],"repeated_stop_loss_area")
        self.assertEqual(region["samples"],10)
        self.assertEqual(region["stop_loss_hits"],8)
        adjustment=entry_learning_adjustment(report,"BTC-USDT","1H","high")
        self.assertTrue(adjustment["applied"])
        self.assertLess(adjustment["score_multiplier"],1.0)
        self.assertGreater(adjustment["pullback_multiplier"],1.0)

    def test_does_not_penalize_small_or_non_degraded_cohorts(self):
        rows=[]
        for i in range(7):
            rows.append({"signal_id":str(i),"symbol":"ETH-USDT","timeframe":"5m",
                         "entry_region":"middle","exit_reason":"STOP_LOSS","net_return":-0.01})
        report=build_entry_learning(rows,min_cohort=8)
        adjustment=entry_learning_adjustment(report,"ETH-USDT","5m","middle")
        self.assertFalse(adjustment["applied"])
        self.assertEqual(adjustment["score_multiplier"],1.0)

    def test_loss_cohort_adjustments_are_bounded(self):
        rows=[]
        for i in range(40):
            rows.append({"signal_id":str(i),"symbol":"XRP-USDT","timeframe":"15m",
                         "entry_region":"high","exit_reason":"STOP_LOSS","net_return":-0.03})
        report=build_entry_learning(rows,min_cohort=8)
        adjustment=entry_learning_adjustment(report,"XRP-USDT","15m","high")
        self.assertGreaterEqual(adjustment["score_multiplier"],0.78)
        self.assertLessEqual(adjustment["pullback_multiplier"],1.50)


if __name__ == "__main__":
    unittest.main()
