import unittest

from aicrypto.advanced_research import (
    build_advanced_research,
    candidate_uncertainty_report,
    diversification_advisory,
    execution_realism_audit,
    regime_expert_report,
    level_and_entry_research,
)


class AdvancedResearchTests(unittest.TestCase):
    def test_research_layer_is_explicitly_read_only(self):
        signal = {"symbol": "AAA-USDT", "status": "OPEN", "score": 0.8}
        watchlist = [{"symbol": "AAA-USDT", "timeframe": "1H", "score": 0.8,
                      "model_probability": 0.7,
                      "multi_head_diagnostics": {"profit_probability": 0.68,
                                                "expected_net_return": 0.02,
                                                "predicted_adverse_pct": 0.01}}]
        original_signal = dict(signal)
        original_watchlist = [dict(watchlist[0])]
        report = build_advanced_research(
            [], watchlist=watchlist, correlations={}, decision_policy={},
            drift={}, evolution={"stagnation": 3}
        )
        self.assertFalse(report["live_decisions_modified"])
        self.assertFalse(report["champion_authority_modified"])
        self.assertEqual(signal, original_signal)
        self.assertEqual(watchlist, original_watchlist)

    def test_uncertainty_detects_disagreement_and_return_conflict(self):
        rows = [{"symbol": "AAA-USDT", "timeframe": "1H",
                 "model_probability": 0.85,
                 "multi_head_diagnostics": {
                     "profit_probability": 0.55,
                     "expected_net_return": -0.01,
                     "predicted_adverse_pct": 0.02,
                     "return_to_adverse_ratio": -0.5
                 }}]
        result = candidate_uncertainty_report(rows)
        item = result["candidates"][0]
        self.assertEqual(item["uncertainty"], "high")
        self.assertIn("profit_probability_vs_expected_return", item["conflicts"])
        self.assertIn("champion_vs_auxiliary_probability", item["conflicts"])

    def test_diversification_is_advisory_and_avoids_high_correlation(self):
        rows = [{"symbol": "AAA-USDT", "score": 0.9},
                {"symbol": "BBB-USDT", "score": 0.8},
                {"symbol": "CCC-USDT", "score": 0.7}]
        correlations = {"high_correlation_pairs": [
            {"symbol_a": "AAA-USDT", "symbol_b": "BBB-USDT", "correlation": 0.94}
        ]}
        result = diversification_advisory(rows, correlations, limit=2)
        self.assertTrue(result["existing_live_ranking_unchanged"])
        self.assertFalse(result["live_top_ten_replaced"])
        self.assertEqual([x["symbol"] for x in result["advisory_selection"]],
                         ["AAA-USDT", "CCC-USDT"])
        self.assertEqual(result["correlation_skips"][0]["symbol"], "BBB-USDT")

    def test_execution_audit_uses_net_and_gross_costs_without_mutation(self):
        rows = [{"net_return": 0.02, "gross_return": 0.025,
                 "total_cost_pct": 0.005, "exit_reason": "TAKE_PROFIT"},
                {"net_return": -0.01, "gross_return": -0.006,
                 "total_cost_pct": 0.004, "exit_reason": "STOP_LOSS"}]
        before = [dict(row) for row in rows]
        report = execution_realism_audit(rows)
        self.assertAlmostEqual(report["average_execution_cost_pct"], 0.0045)
        self.assertEqual(report["exit_outcomes"]["TAKE_PROFIT"]["trades"], 1)
        self.assertEqual(rows, before)

    def test_missing_auxiliary_heads_are_unavailable_not_low_uncertainty(self):
        result = candidate_uncertainty_report([
            {"symbol": "AAA-USDT", "timeframe": "1H", "model_probability": 0.8,
             "multi_head_diagnostics": {}}
        ])
        self.assertEqual(result["candidates"][0]["uncertainty"], "unavailable")
        self.assertEqual(result["uncertainty_counts"]["unavailable"], 1)

    def test_entry_exit_research_reports_label_readiness_without_inventing_path_order(self):
        rows = [{"max_favorable_pct": 0.04, "max_adverse_pct": 0.01,
                 "entry_timing_label_version": 1, "best_entry_pullback_pct": 0.005,
                 "entry_timing_observed_bars": 12}]
        result = level_and_entry_research(rows, {
            "levels": {"samples": 100}, "entry_timing": {"samples": 80},
            "walk_forward_validation": {"heads": {"entry_timing": {"validated": True}}}
        })
        self.assertEqual(result["valid_smart_entry_labels"], 1)
        self.assertFalse(result["exit_path_ordering_available"])
        self.assertEqual(result["existing_entry_timing_head_samples"], 80)

    def test_counterfactual_shortlist_uses_only_champion_ranks_below_top_ten(self):
        from aicrypto.advanced_research import counterfactual_opportunity_shortlist
        rows = [{"symbol": f"COIN{i}-USDT", "score": 1.0 - i / 100,
                 "decision_source": "validated_champion_model"} for i in range(1, 18)]
        rows.append({"symbol": "TECH-USDT", "score": 0.99,
                     "decision_source": "shadow_observer_technical"})
        selected = [{"symbol": "COIN1-USDT"}]
        result = counterfactual_opportunity_shortlist(rows, set(), selected, top_n=10, limit=3)
        self.assertEqual([row["symbol"] for row in result],
                         ["COIN11-USDT", "COIN12-USDT", "COIN13-USDT"])
        self.assertEqual([row["_counterfactual_rank"] for row in result], [11, 12, 13])

    def test_counterfactual_shortlist_never_uses_open_or_duplicate_assets(self):
        from aicrypto.advanced_research import counterfactual_opportunity_shortlist
        rows = [{"symbol": "AAA-USDT", "score": 0.9,
                 "decision_source": "validated_champion_model"},
                {"symbol": "BBB-USDT", "score": 0.8,
                 "decision_source": "validated_champion_model"},
                {"symbol": "BBB-USDT", "score": 0.7,
                 "decision_source": "validated_champion_model"},
                {"symbol": "CCC-USDT", "score": 0.6,
                 "decision_source": "validated_champion_model", "_shadow_only": True}]
        result = counterfactual_opportunity_shortlist(rows, {"AAA-USDT"}, [], top_n=0, limit=5)
        self.assertEqual([row["symbol"] for row in result], ["BBB-USDT"])

    def test_regime_expert_needs_chronological_holdout(self):
        rows = []
        for index in range(50):
            rows.append({"signal_id": str(index), "entry_ts": index + 1,
                         "closed_ts": index + 2, "net_return": 0.02 if index % 2 else 0.01,
                         "strategy_tags": ["TREND"], "timeframe": "1H",
                         "market_regime": "bullish_trend"})
        result = regime_expert_report(rows, {"strategies": {
            "TREND|1H|bullish_trend": {"samples": 50}
        }})
        self.assertEqual(len(result["experts"]), 1)
        self.assertEqual(result["experts"][0]["holdout"]["trades"], 15)
        self.assertTrue(result["experts"][0]["existing_supervised_head"])


if __name__ == "__main__":
    unittest.main()
