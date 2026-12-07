import unittest

from aicrypto.champion_monitor import build_champion_performance_monitor


class ChampionPerformanceMonitorTests(unittest.TestCase):
    def make_signal(self, index, *, model_id="champion-a", symbol="BTC-USDT",
                    timeframe="5m", net_return=-0.004, probability=0.70):
        return {
            "id": str(index),
            "status": "CLOSED",
            "decision_source": "validated_champion_model",
            "model_id": model_id,
            "symbol": symbol,
            "timeframe": timeframe,
            "net_return": net_return,
            "decision_probability": probability,
            "created_ts": index * 300000,
            "closed_ts": index * 300000 + 60000,
        }

    def test_degraded_rolling_performance_pauses_only_new_entries(self):
        signals = [
            self.make_signal(i, net_return=-0.004 if i % 5 else 0.002,
                             probability=0.75 if i % 5 else 0.25)
            for i in range(60)
        ]
        report = build_champion_performance_monitor(signals, "champion-a")
        self.assertEqual(report["status"], "degraded")
        self.assertTrue(report["pause_new_entries"])
        self.assertIn("rolling_net_expectancy_and_profit_factor_degraded", report["reasons"])
        self.assertTrue(report["policy"]["existing_signals_continue_to_be_managed"])

    def test_other_champions_and_non_champion_sources_are_excluded(self):
        signals = [
            self.make_signal(i, model_id="old-champion", net_return=-0.02)
            for i in range(60)
        ]
        signals += [
            {**self.make_signal(100 + i, model_id="champion-a", net_return=0.01),
             "decision_source": "technical_fallback"}
            for i in range(60)
        ]
        report = build_champion_performance_monitor(signals, "champion-a")
        self.assertEqual(report["cohort_trades"], 0)
        self.assertEqual(report["status"], "monitoring")
        self.assertFalse(report["pause_new_entries"])

    def test_segment_reports_are_split_by_symbol_and_timeframe(self):
        signals = [
            self.make_signal(i, symbol="BTC-USDT", timeframe="5m",
                             net_return=-0.005, probability=0.8)
            for i in range(20)
        ]
        signals += [
            self.make_signal(100 + i, symbol="ETH-USDT", timeframe="1H",
                             net_return=0.004, probability=0.7)
            for i in range(20)
        ]
        report = build_champion_performance_monitor(signals, "champion-a")
        self.assertEqual({row["key"] for row in report["by_symbol"]},
                         {"BTC-USDT", "ETH-USDT"})
        self.assertEqual({row["key"] for row in report["by_timeframe"]},
                         {"5m", "1H"})
        self.assertIn("BTC-USDT|5m", {row["key"] for row in report["by_symbol_timeframe"]})
        self.assertTrue(any(row["key"] == "BTC-USDT" and row["degraded"]
                            for row in report["by_symbol"]))

    def test_insufficient_history_does_not_trigger_guard(self):
        signals = [self.make_signal(i) for i in range(20)]
        report = build_champion_performance_monitor(signals, "champion-a")
        self.assertEqual(report["status"], "monitoring")
        self.assertFalse(report["pause_new_entries"])


if __name__ == "__main__":
    unittest.main()
