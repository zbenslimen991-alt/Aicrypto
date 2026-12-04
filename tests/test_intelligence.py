import unittest
import numpy as np

from aicrypto.features import mutate_candidates
from aicrypto.intelligence import (
    build_ai_intelligence, market_correlations, market_memory, market_regime, model_drift,
    performance_by_regime, performance_by_timeframe, performance_attribution, portfolio_risk_monitor, risk_monitor,
    signal_quality, strategy_arena, validate_mutations, outcome_learning_insights,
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

    def test_risk_monitor_warns_on_negative_expectancy(self):
        rows = [{"closed_ts": i + 1, "net_return": -.01, "label": 0}
                for i in range(20)]
        result = risk_monitor(rows)
        self.assertEqual(result["performance_status"], "warning")
        self.assertIn("negative_expectancy", result["warnings"])
        self.assertIn("profit_factor_below_1", result["warnings"])

    def test_drift_detector_flags_shifted_feature(self):
        rows = []
        for i in range(300):
            rows.append({"closed_ts": i, "x": [0.0 if i < 250 else 4.0, 1.0]})
        result = model_drift(rows, self.registry)
        self.assertEqual(result["status"], "drift_detected")
        self.assertEqual(result["drifted_features"][0]["feature"], "alpha_5_raw")

    def test_outcome_drift_detects_recent_performance_degradation(self):
        rows = [{"closed_ts": i, "x": [0.0, 1.0],
                 "net_return": .01 if i < 250 else -.02}
                for i in range(300)]
        result = model_drift(rows, self.registry)
        self.assertEqual(result["outcome_drift"]["status"], "performance_degraded")
        self.assertLess(result["outcome_drift"]["standardized_return_shift"], 0)

    def test_genetic_search_changes_search_mix_after_long_stagnation(self):
        registry=[{"base":"return","other":None,"window":5,"transform":"raw"}]
        normal=mutate_candidates(registry,50,generation=7,stagnation=0)
        stalled=mutate_candidates(registry,50,generation=7,stagnation=30)
        self.assertEqual(len(stalled),50)
        self.assertEqual(len({x["id"] for x in stalled}),50)
        self.assertTrue(all(x["requires_walk_forward_validation"] for x in stalled))
        self.assertNotEqual([(x["base"],x["other"],x["operation"],x["window"],x["transform"]) for x in normal],
                            [(x["base"],x["other"],x["operation"],x["window"],x["transform"]) for x in stalled])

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


    def test_all_fifty_candidates_receive_individual_rejection_reasons(self):
        candidates=mutate_candidates(self.registry,50,generation=91)
        results=validate_mutations(self.registry,candidates,self.samples,
                                   feature_names=["alpha_5_raw","beta_5_raw"])
        self.assertEqual(len(results),50)
        self.assertEqual(len({x["id"] for x in results}),50)
        self.assertTrue(all(x["status"]=="rejected" for x in results))
        self.assertTrue(all(x["walk_forward"].get("reason_code") and
                            x["walk_forward"].get("reason") for x in results))

    def test_mutation_must_outperform_same_period_baseline(self):
        rows=[]
        for i in range(300):
            label=i%2
            rows.append({"signal_id":f"flat-{i}","closed_ts":i+1,
                         "x":[1.0 if label else -1.0,0.0],
                         "label":label,"net_return":0.01})
        candidate={"id":"flat-edge","base":"alpha","other":"beta","window":5,
                   "operation":"difference","transform":"raw"}
        result=validate_mutations(self.registry,[candidate],rows)
        walk=result[0]["walk_forward"]
        self.assertEqual(result[0]["status"],"rejected")
        self.assertFalse(walk["beats_same_period_baseline"])
        codes={item["code"] for item in walk["rejection_reasons"]}
        self.assertIn("not_better_than_same_period_baseline",codes)

    def test_mutation_rejection_reports_all_failed_gates(self):
        rows=[]
        for i in range(300):
            label=i%2
            rows.append({"signal_id":f"weak-{i}","closed_ts":i+1,
                         "x":[float(i%7),float(i%5)],"label":label,
                         "net_return":-0.01})
        candidate={"id":"weak-edge","base":"alpha","other":"beta","window":5,
                   "operation":"difference","transform":"raw"}
        walk=validate_mutations(self.registry,[candidate],rows)[0]["walk_forward"]
        self.assertTrue(walk["rejection_reasons"])
        self.assertEqual(walk["reason_code"],walk["rejection_reasons"][0]["code"])
        self.assertIn("beats_same_period_baseline",walk)

    def test_mutations_resolve_features_by_stable_schema_id_with_news_block(self):
        rows=[]
        for row in self.samples:
            x=row["x"]
            rows.append({**row,"x":[x[0],0.75,x[1]]})
        candidate={"id":"schema-order-test","base":"alpha","other":"beta","window":5,
                   "operation":"difference","transform":"raw"}
        names=["alpha_5_raw","news_context_0","beta_5_raw"]
        result=validate_mutations(self.registry,[candidate],rows,feature_names=names)
        self.assertEqual(result[0]["status"],"validated_candidate")
        self.assertEqual(result[0]["walk_forward"]["status"],"passed")

    def test_missing_mutation_source_has_explicit_rejection_reason(self):
        candidate={"id":"missing-source-test","base":"unknown","other":"beta","window":5,
                   "operation":"difference","transform":"raw"}
        result=validate_mutations(self.registry,[candidate],self.samples,
                                  feature_names=["alpha_5_raw","beta_5_raw"])
        self.assertEqual(result[0]["walk_forward"]["reason_code"],"missing_source_features")
        self.assertIn("unknown_5_raw",result[0]["walk_forward"]["missing_source_features"])

    def test_mutation_walk_forward_purges_overlapping_outcomes(self):
        rows = []
        for i, row in enumerate(self.samples):
            rows.append({**row, "entry_ts": (i + 1) * 1000,
                         "closed_ts": (i + 1) * 1000 + 2500})
        candidate = {
            "id": "mutation-alpha-difference-beta",
            "base": "alpha", "other": "beta", "window": 5,
            "operation": "difference", "transform": "raw",
            "status": "candidate"
        }
        result = validate_mutations(self.registry, [candidate], rows)
        self.assertEqual(len(result[0]["walk_forward"]["folds"]), 3)
        self.assertTrue(all(fold["purged_train_samples"] > 0
                            for fold in result[0]["walk_forward"]["folds"]))

    def test_mutations_exclude_schema_mismatch_and_report_counts(self):
        rows=[{**row,"feature_schema_hash":"current"} for row in self.samples[:149]]
        rows.append({**self.samples[149],"feature_schema_hash":"old"})
        candidate={"id":"schema-test","base":"alpha","other":"beta","window":5,
                   "operation":"difference","transform":"raw"}
        result=validate_mutations(self.registry,[candidate],rows,expected_schema_hash="current")
        self.assertEqual(result[0]["status"],"pending_data")
        validation=result[0]["walk_forward"]["validation"]
        self.assertEqual(validation["schema_compatible_samples"],149)
        self.assertEqual(validation["schema_incompatible_samples"],1)
        self.assertEqual(validation["valid_unique_samples"],149)

    def test_mutations_deduplicate_and_reject_invalid_labels_and_returns(self):
        rows=[{**row,"signal_id":f"unique-{i}"} for i,row in enumerate(self.samples[:150])]
        rows[1]["signal_id"]=rows[0]["signal_id"]
        rows[2].pop("label")
        rows[3]["net_return"]=float("nan")
        candidate={"id":"dedup-test","base":"alpha","other":"beta","window":5,
                   "operation":"difference","transform":"raw"}
        result=validate_mutations(self.registry,[candidate],rows)
        validation=result[0]["walk_forward"]["validation"]
        self.assertEqual(validation["duplicate_samples"],1)
        self.assertEqual(validation["invalid_samples"],2)
        self.assertEqual(validation["valid_unique_samples"],147)
        self.assertEqual(result[0]["status"],"pending_data")

    def test_invalid_row_does_not_hide_later_valid_duplicate(self):
        rows=[{**self.samples[0],"signal_id":"same","label":None},
              {**self.samples[1],"signal_id":"same"}]
        candidate={"id":"invalid-duplicate","base":"alpha","other":"beta","window":5,
                   "operation":"difference","transform":"raw"}
        result=validate_mutations(self.registry,[candidate],rows,min_samples=1)
        validation=result[0]["walk_forward"]["validation"]
        self.assertEqual(validation["invalid_samples"],1)
        self.assertEqual(validation["duplicate_samples"],0)
        self.assertEqual(validation["valid_unique_samples"],1)

    def test_mutations_require_explicit_binary_label(self):
        rows=[{**row,"label":None if i==0 else row["label"]} for i,row in enumerate(self.samples)]
        candidate={"id":"label-test","base":"alpha","other":"beta","window":5,
                   "operation":"difference","transform":"raw"}
        result=validate_mutations(self.registry,[candidate],rows)
        self.assertEqual(result[0]["walk_forward"]["validation"]["invalid_samples"],1)
        self.assertEqual(result[0]["walk_forward"]["validation"]["valid_unique_samples"],299)

    def test_strategy_arena_does_not_invent_missing_labels(self):
        result = strategy_arena(self.samples)
        self.assertEqual(result["status"], "awaiting_strategy_labels")
        attributed = [{**self.samples[0], "strategy": "TREND"},
                      {**self.samples[1], "strategy_tags": ["HAMMER"]}]
        names = {row["strategy"] for row in strategy_arena(attributed)["strategies"]}
        self.assertEqual(names, {"TREND", "HAMMER"})
        combo = [{**self.samples[0], "strategy_tags": ["HAMMER", "ENGULFING"]}]
        combo_names = {row["strategy"] for row in strategy_arena(combo)["strategies"]}
        self.assertIn("ENGULFING + HAMMER", combo_names)

    def test_market_regime_detects_bullish_benchmark(self):
        candles = []
        for i in range(80):
            close = 100.0 * (1.001 ** i)
            candles.append({"open": close, "high": close * 1.001,
                            "low": close * .999, "close": close, "volume": 1000})
        result = market_regime({"BTC-USDT": {"1H": candles}})
        self.assertEqual(result["regime"], "bullish_trend")

    def test_market_correlation_monitor_finds_correlated_pairs(self):
        x = np.sin(np.arange(80) / 5.0) * .01
        series_a = np.cumprod(1.0 + x) * 100
        series_b = np.cumprod(1.0 + x * .95) * 50
        def candles(values):
            return [{"close": float(v), "volume": 1000} for v in values]
        result = market_correlations({
            "BTC-USDT": {"1H": candles(series_a)},
            "ETH-USDT": {"1H": candles(series_b)}
        }, lookback=60)
        self.assertEqual(result["status"], "observed")
        self.assertGreater(abs(result["high_correlation_pairs"][0]["correlation"]), .99)

    def test_performance_by_regime_uses_entry_labels(self):
        rows = [{"market_regime": "bullish_trend", "net_return": .01},
                {"market_regime": "bearish_trend", "net_return": -.02}]
        result = performance_by_regime(rows)
        self.assertEqual({x["regime"] for x in result["regimes"]},
                         {"bullish_trend", "bearish_trend"})

    def test_performance_by_timeframe_uses_closed_labels(self):
        rows = [{"timeframe": "5m", "net_return": .01},
                {"timeframe": "1H", "net_return": -.02}]
        result = performance_by_timeframe(rows)
        self.assertEqual({x["timeframe"] for x in result["timeframes"]}, {"5m", "1H"})

    def test_performance_attribution_reports_net_return_and_drawdown_by_cohort(self):
        rows=[
            {"signal_id":"a","closed_ts":1,"symbol":"BTC-USDT","strategy_tags":["PULLBACK"],"timeframe":"5m","market_regime":"bullish","net_return":.10},
            {"signal_id":"b","closed_ts":2,"symbol":"BTC-USDT","strategy_tags":["PULLBACK"],"timeframe":"5m","market_regime":"bullish","net_return":-.20},
            {"signal_id":"c","closed_ts":3,"symbol":"ETH-USDT","strategy_tags":["BREAKOUT"],"timeframe":"1H","market_regime":"bearish","net_return":.05}
        ]
        result=performance_attribution(rows)
        btc=next(x for x in result["symbols"] if x["symbol"]=="BTC-USDT")
        self.assertAlmostEqual(btc["net_compounded_return"],-.12)
        self.assertAlmostEqual(btc["max_drawdown"],.20)
        self.assertEqual({x["strategy"] for x in result["strategies"]},{"PULLBACK","BREAKOUT"})
        self.assertEqual({x["timeframe"] for x in result["timeframes"]},{"5m","1H"})
        self.assertEqual({x["regime"] for x in result["regimes"]},{"bullish","bearish"})


    def test_market_memory_uses_only_historical_closed_samples(self):
        rows = []
        for i in range(30):
            rows.append({"signal_id": str(i), "x": [float(i), float(i % 3)],
                         "label": int(i % 2), "net_return": .01 if i % 2 else -.01})
        result = market_memory([29.0, 2.0], rows, neighbors=10)
        self.assertEqual(result["status"], "observed")
        self.assertEqual(result["similar_samples"], 10)
        self.assertIn("weighted_average_return", result)

    def _quality_candles(self, rising=True):
        rows = []
        for i in range(60):
            close = 100.0 * (1.008 ** i) if rising else 100.0 * (0.992 ** i)
            rows.append({"open": close * .999, "high": close * 1.002,
                         "low": close * .998, "close": close, "volume": 10000})
        return rows

    def test_signal_quality_scores_friction_and_market_limits(self):
        candles = self._quality_candles()
        higher = {"1H": self._quality_candles()}
        result = signal_quality(candles, ticker={"bid": 99.99, "ask": 100.01,
            "quote_volume_24h": 10_000_000}, higher_timeframes=higher, timeframe="5m")
        self.assertEqual(result["status"], "estimated")
        self.assertEqual(result["decision"], "pass")
        self.assertGreaterEqual(result["quality_score"], 65)
        self.assertEqual(result["higher_timeframe"]["status"], "bullish")
        self.assertIn("higher_timeframe", result["component_scores"])
        self.assertAlmostEqual(result["estimated_round_trip_friction_pct"], .0032, places=5)
        self.assertIn("full order-book depth is not available", result["limitations"][0])

    def test_signal_quality_rejects_wide_spread_and_bearish_higher_timeframe(self):
        candles = self._quality_candles()
        wide_spread = signal_quality(candles, ticker={"bid": 99.0, "ask": 101.0,
            "quote_volume_24h": 10_000_000}, higher_timeframes={"1H": self._quality_candles()},
            timeframe="5m")
        self.assertEqual(wide_spread["decision"], "reject")
        self.assertIn("spread_above_limit", wide_spread["gate_reasons"])

        bearish = signal_quality(candles, ticker={"bid": 99.99, "ask": 100.01,
            "quote_volume_24h": 10_000_000}, higher_timeframes={"1H": self._quality_candles(False)},
            timeframe="5m")
        self.assertEqual(bearish["decision"], "reject")
        self.assertIn("higher_timeframe_bearish", bearish["gate_reasons"])

    def test_signal_quality_rejects_low_liquidity_and_insufficient_candles(self):
        candles = self._quality_candles()
        low_liquidity = signal_quality(candles, ticker={"bid": 99.99, "ask": 100.01,
            "quote_volume_24h": 1000}, higher_timeframes={"1H": self._quality_candles()},
            timeframe="5m")
        self.assertIn("insufficient_24h_quote_volume", low_liquidity["gate_reasons"])
        self.assertEqual(signal_quality(candles[:20])["decision"], "reject")

    def test_portfolio_risk_is_explicitly_unweighted(self):
        rows = [{"status": "OPEN", "symbol": "BTC-USDT", "timeframe": "1H",
                 "entry": 100.0, "sl": 98.0},
                {"status": "OPEN", "symbol": "ETH-USDT", "timeframe": "1H",
                 "entry": 50.0, "sl": 49.0}]
        result = portfolio_risk_monitor(rows)
        self.assertEqual(result["open_signals"], 2)
        self.assertEqual(result["distinct_symbols"], 2)
        self.assertIn("not monetary portfolio risk", result["limitations"][0])
        self.assertAlmostEqual(sum(x["relative_weight_pct"] for x in result["relative_allocation_advisory"]),100.0)

    def test_ai_report_contains_all_diagnostic_tracks(self):
        report = build_ai_intelligence(self.samples, self.registry, {}, [])
        self.assertIn("risk_monitor", report)
        self.assertIn("model_drift", report)
        self.assertIn("strategy_arena", report)
        self.assertIn("genetic_evolution", report)
        self.assertIn("model_diagnostics", report)
        self.assertIn("regime_performance", report)
        self.assertIn("timeframe_performance", report)
        self.assertIn("portfolio_risk", report)


    def test_outcome_learning_requires_direction_to_repeat_on_later_holdout(self):
        rows=[]
        rng=np.random.default_rng(901)
        for i in range(240):
            winner=(i % 2)==0
            alpha=(2.0 if winner else -2.0)+float(rng.normal(0,.2))
            noise=float(rng.normal(0,1))
            ret=.02 if winner else -.015
            rows.append({"signal_id":str(i),"entry_ts":1700000000000+i*3600000,
                         "closed_ts":1700000000000+(i+1)*3600000,
                         "x":[alpha,noise],"net_return":ret})
        report=outcome_learning_insights(rows,["alpha","noise"],min_class_samples=12)
        self.assertEqual(report["status"],"validated_associations_available")
        self.assertEqual(report["validated_associations"][0]["feature"],"alpha")
        self.assertTrue(report["validated_associations"][0]["replicated"])
        self.assertGreater(report["validated_associations"][0]["holdout_effect"],0)

    def test_outcome_learning_deduplicates_and_rejects_incomplete_rows(self):
        rows=[]
        for i in range(80):
            win=i%2==0
            rows.append({"signal_id":str(i),"entry_ts":1000+i,"x":[2.0 if win else -2.0],
                         "net_return":.01 if win else -.01})
        rows.append(dict(rows[0]))
        rows.append({"signal_id":"bad","entry_ts":9000,"x":[float("nan")],"net_return":.01})
        report=outcome_learning_insights(rows,["alpha"],min_class_samples=10)
        self.assertEqual(report["duplicate_samples"],1)
        self.assertEqual(report["valid_unique_samples"],80)

    def test_outcome_learning_is_advisory_not_causal(self):
        report=outcome_learning_insights([],[])
        self.assertIn("not causal",report["limitations"][0])
        self.assertIn("does not modify Champion",report["limitations"][2])

    def test_outcome_learning_excludes_incompatible_feature_schemas(self):
        rows=[]
        for i in range(120):
            winner=i%2==0
            rows.append({"signal_id":f"current-{i}","entry_ts":1000+i,
                         "feature_schema_hash":"current",
                         "x":[2.0 if winner else -2.0],
                         "net_return":.01 if winner else -.01})
        for i in range(40):
            rows.append({"signal_id":f"old-{i}","entry_ts":2000+i,
                         "feature_schema_hash":"old", "x":[999.0],
                         "net_return":.01 if i%2==0 else -.01})
        report=outcome_learning_insights(rows,["alpha"],min_class_samples=10,
                                         expected_schema_hash="current")
        self.assertEqual(report["schema_excluded_samples"],40)
        self.assertEqual(report["valid_unique_samples"],120)
        self.assertEqual(report["status"],"validated_associations_available")

    def test_model_drift_can_filter_and_name_exact_current_schema(self):
        rows=[]
        for i in range(300):
            rows.append({"closed_ts":i+1,"feature_schema_hash":"current",
                         "x":[0.0 if i<250 else 4.0,1.0]})
        rows.extend({"closed_ts":1000+i,"feature_schema_hash":"old",
                     "x":[999.0,999.0]} for i in range(25))
        report=model_drift(rows,["alpha","beta"],expected_schema_hash="current")
        self.assertEqual(report["status"],"drift_detected")
        self.assertEqual(report["schema_excluded_samples"],25)
        self.assertEqual(report["drifted_features"][0]["feature"],"alpha")

if __name__ == "__main__":
    unittest.main()
