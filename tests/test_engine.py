import unittest
from types import SimpleNamespace

from aicrypto.engine import _open_signal_symbols, _select_pre_champion_candidates, _quality_entry_tier, _model_entry_tier, _baseline_entry_tier, _build_model_trade_plan, _advance_signals_on_5m, _training_schedule, _count_closed_signals, _migrate_legacy_champion_schema, _restore_model_checkpoint, _champion_connection_status, _champion_identity_matches, _make_pending_entry, _advance_pending_entries, _mutation_rejection_summary, _combine_training_samples, _migrate_samples_to_schema, _build_decision_policy_training_cohort, _update_champion_evaluation, _project_pattern_discovery_samples
from aicrypto.paper import create_signal, update_signal, _net_return_at_price
from aicrypto.model import DeepSignalModel




class MutationRejectionSummaryTests(unittest.TestCase):
    def test_rejection_summary_counts_every_failed_gate_across_candidates(self):
        rows=[
            {"status":"rejected","walk_forward":{"rejection_reasons":[
                {"code":"auc_below_threshold"},{"code":"not_better_than_same_period_baseline"}]}},
            {"status":"rejected","walk_forward":{"rejection_reasons":[
                {"code":"auc_below_threshold"}]}},
            {"status":"validated_candidate","walk_forward":{"rejection_reasons":[]}}
        ]
        summary={x["code"]:x["count"] for x in _mutation_rejection_summary(rows)}
        self.assertEqual(summary["auc_below_threshold"],2)
        self.assertEqual(summary["not_better_than_same_period_baseline"],1)


class ChampionIdentityTests(unittest.TestCase):
    def test_active_status_exposes_the_exact_approved_artifact_identity(self):
        artifact={"selected_model":"ens","model_id":"new-id","model_version":"ens",
                  "threshold":0.108,"feature_schema_hash":"schema","accepted_at":"2026-12-02T18:05:26Z"}
        status=_champion_connection_status(artifact,True,"schema")
        self.assertTrue(status["active"])
        self.assertEqual(status["model_id"],"new-id")
        self.assertEqual(status["threshold"],0.108)
        self.assertTrue(_champion_identity_matches(artifact,status,"schema"))

    def test_old_model_id_or_threshold_cannot_authorize_live_signals(self):
        artifact={"selected_model":"ens","model_id":"new-id","threshold":0.108,
                  "feature_schema_hash":"schema"}
        status={"active":True,"model_id":"old-id","threshold":0.123,
                "feature_schema_hash":"schema"}
        self.assertFalse(_champion_identity_matches(artifact,status,"schema"))
        status["model_id"]="new-id"
        self.assertFalse(_champion_identity_matches(artifact,status,"schema"))
        status["threshold"]=0.108
        self.assertTrue(_champion_identity_matches(artifact,status,"schema"))

    def test_schema_mismatch_fails_closed(self):
        artifact={"selected_model":"ens","model_id":"same-id","threshold":0.5,
                  "feature_schema_hash":"old-schema"}
        status={"active":True,"model_id":"same-id","threshold":0.5,
                "feature_schema_hash":"old-schema"}
        self.assertFalse(_champion_identity_matches(artifact,status,"new-schema"))


class ChampionCheckpointArchitectureTests(unittest.TestCase):
    def test_restores_saved_architecture_instead_of_current_defaults(self):
        trained=DeepSignalModel(input_size=4,layers=3,width=5,learning_rate=.001)
        trained.train_closed_samples([
            {"x":[1,2,3,4],"label":1},
            {"x":[4,3,2,1],"label":0},
        ],epochs=1)
        restored,loaded,source,error=_restore_model_checkpoint(
            4,[("champion_artifact_nn_state",trained.state_dict())],.0002
        )
        self.assertTrue(loaded,error)
        self.assertEqual(source,"champion_artifact_nn_state")
        self.assertEqual(restored.layers,3)
        self.assertEqual(restored.width,5)
        self.assertAlmostEqual(restored.predict([1,2,3,4]),
                               trained.predict([1,2,3,4]),places=7)

    def test_rejects_checkpoint_with_different_feature_count(self):
        trained=DeepSignalModel(input_size=5,layers=2,width=4)
        restored,loaded,source,error=_restore_model_checkpoint(
            4,[("champion_artifact_nn_state",trained.state_dict())],.0002
        )
        self.assertFalse(loaded)
        self.assertIsNone(source)
        self.assertIn("input_size_mismatch",error)

    def test_falls_back_to_compatible_persisted_checkpoint(self):
        bad={"input_size":4,"layers":2,"width":4,"weights":[],"biases":[]}
        good=DeepSignalModel(input_size=4,layers=2,width=4).state_dict()
        restored,loaded,source,error=_restore_model_checkpoint(
            4,[("champion_artifact_nn_state",bad),("persisted_model_weights",good)],.0002
        )
        self.assertTrue(loaded,error)
        self.assertEqual(source,"persisted_model_weights")



class LegacyChampionRestoreTests(unittest.TestCase):
    def test_restores_legacy_checkpoint_when_unique_saved_schema_matches_exactly(self):
        names = ["feature_a", "feature_b", "news_context_0"]
        import hashlib
        schema_hash = hashlib.sha256("|".join(names).encode()).hexdigest()[:20]
        artifact = {
            "selected_model": "nn", "threshold": 0.55, "input_size": 3,
            "nn_state": {"input_size": 3, "weights": []},
        }
        restored = _migrate_legacy_champion_schema(
            artifact, names, schema_hash, {schema_hash: names}
        )
        self.assertEqual(restored["feature_schema_hash"], schema_hash)
        self.assertEqual(restored["schema_migration"], "verified_legacy_exact_feature_schema")
        self.assertEqual(restored["threshold"], 0.55)

    def test_does_not_restore_when_saved_schema_is_ambiguous_or_dimensions_differ(self):
        names = ["feature_a", "feature_b"]
        import hashlib
        schema_hash = hashlib.sha256("|".join(names).encode()).hexdigest()[:20]
        artifact = {"selected_model": "nn", "input_size": 3,
                    "nn_state": {"input_size": 3}}
        ambiguous = _migrate_legacy_champion_schema(
            artifact, names, schema_hash,
            {schema_hash: names, "another": ["different", "names"]}
        )
        wrong_size = _migrate_legacy_champion_schema(
            artifact, names, schema_hash, {schema_hash: names}
        )
        self.assertNotIn("feature_schema_hash", ambiguous)
        self.assertNotIn("feature_schema_hash", wrong_size)

    def test_does_not_override_explicit_mismatched_schema(self):
        names = ["feature_a"]
        artifact = {"selected_model": "nn", "input_size": 1,
                    "nn_state": {"input_size": 1},
                    "feature_schema_hash": "old-different-schema"}
        restored = _migrate_legacy_champion_schema(
            artifact, names, "new-schema", {"new-schema": names}
        )
        self.assertEqual(restored["feature_schema_hash"], "old-different-schema")


class TrainingScheduleTests(unittest.TestCase):
    def test_first_champion_is_attempted_without_arbitrary_100_sample_floor(self):
        result = _training_schedule({}, 42, has_champion=False)
        self.assertTrue(result["training_due"])
        self.assertEqual(result["reason"], "first_champion_attempt")

    def test_rejected_first_attempt_waits_for_ten_new_closed_signals(self):
        previous = {"closed_samples_seen": 42, "first_champion_attempted": True}
        result = _training_schedule(previous, 50, has_champion=False)
        self.assertFalse(result["training_due"])
        self.assertEqual(result["new_signals_until_retry"], 2)
        result = _training_schedule(previous, 52, has_champion=False)
        self.assertTrue(result["training_due"])
        self.assertEqual(result["reason"], "ten_new_closed_signals")

    def test_existing_champion_waits_for_ten_new_closes(self):
        previous = {"closed_samples_seen": 100, "first_champion_attempted": True}
        result = _training_schedule(previous, 109, has_champion=True)
        self.assertFalse(result["training_due"])
        result = _training_schedule(previous, 110, has_champion=True)
        self.assertTrue(result["training_due"])

    def test_ten_closed_signals_trigger_training_independent_of_feature_sample_count(self):
        previous = {"real_closed_signals_seen": 100, "closed_samples_seen": 94,
                    "first_champion_attempted": True}
        result = _training_schedule(previous, 110, has_champion=True)
        self.assertTrue(result["training_due"])
        self.assertEqual(result["new_closed_signals_since_last_training"], 10)
        self.assertEqual(result["new_signals_until_retry"], 0)

    def test_new_closed_signal_counter_takes_precedence_over_legacy_sample_counter(self):
        previous = {"real_closed_signals_seen": 100, "closed_samples_seen": 108,
                    "first_champion_attempted": True}
        result = _training_schedule(previous, 109, has_champion=True)
        self.assertFalse(result["training_due"])
        self.assertEqual(result["last_training_closed_signal_count"], 100)
        self.assertTrue(_training_schedule(previous, 110, has_champion=True)["training_due"])

    def test_closed_signal_count_deduplicates_history_and_current_cycle_closes(self):
        history=[{"signal_id":"a"},{"signal_id":"b"},{"signal_id":"c"}]
        just_closed=[{"id":"c"},{"id":"d"}]
        self.assertEqual(_count_closed_signals(history,just_closed),4)

    def test_no_samples_waits_for_first_closed_signal(self):
        result = _training_schedule({}, 0, has_champion=False)
        self.assertFalse(result["training_due"])
        self.assertEqual(result["status"], "waiting_for_first_closed_signal")


class TopTenSignalSelectionTests(unittest.TestCase):
    def test_only_top_ten_are_considered_and_rank_11_is_never_backfilled(self):
        candidates=[{"symbol":f"COIN{i}-USDT","score":1.0-i/100,"timeframe":"5m"} for i in range(12)]
        selected,budget=_select_pre_champion_candidates(candidates,set(),limit=10)
        self.assertEqual(len(selected),10)
        self.assertEqual(selected[0]["symbol"],"COIN0-USDT")
        self.assertEqual(selected[-1]["symbol"],"COIN9-USDT")
        self.assertEqual(budget["limit_per_cycle"],10)
        self.assertEqual(budget["ranked_top_n"],10)
        self.assertFalse(budget["backfill_enabled"])

    def test_open_assets_inside_top_ten_are_skipped_without_backfill(self):
        candidates=[{"symbol":f"COIN{i}-USDT","score":1.0-i/100} for i in range(12)]
        selected,budget=_select_pre_champion_candidates(candidates,{"COIN0-USDT","COIN1-USDT"},limit=10)
        self.assertEqual(len(selected),8)
        self.assertNotIn("COIN10-USDT",{x["symbol"] for x in selected})
        self.assertEqual(budget["skipped_open_assets"],2)

    def test_duplicate_timeframes_for_same_asset_only_select_one(self):
        candidates=[{"symbol":"BTC-USDT","score":0.99,"timeframe":"5m"},
                    {"symbol":"BTC-USDT","score":0.98,"timeframe":"1H"}]
        selected,budget=_select_pre_champion_candidates(candidates,set(),limit=10)
        self.assertEqual(len(selected),1)
        self.assertEqual(selected[0]["timeframe"],"5m")
        self.assertEqual(budget["skipped_duplicate_timeframes"],1)


class OpenSignalUniquenessTests(unittest.TestCase):
    def test_open_asset_blocks_every_other_timeframe(self):
        signals = [
            {"symbol": "BTC-USDT", "timeframe": "1H", "status": "OPEN"},
            {"symbol": "ETH-USDT", "timeframe": "4H", "status": "CLOSED"},
        ]
        self.assertEqual(_open_signal_symbols(signals), {"BTC-USDT"})


class QualityEntryTierTests(unittest.TestCase):
    def setUp(self):
        self.cfg = SimpleNamespace(
            min_signal_score=0.64,
            watch_min_signal_score=0.66,
            watch_min_quality_score=62.0,
            max_signal_spread_pct=0.005,
            min_quote_volume_24h=30000.0,
        )
        self.watch = {
            "decision": "watch", "quality_score": 64.0,
            "top_of_book_spread_pct": 0.001,
            "quote_volume_24h_usdt": 100000.0,
            "trend": {"status": "mixed"},
            "higher_timeframe": {"status": "mixed"},
            "realized_volatility_20": 0.025,
        }

    def test_moderate_watch_can_enter_as_cautious(self):
        self.assertEqual(_quality_entry_tier(self.watch, 0.67, self.cfg), "CAUTIOUS")

    def test_strong_pass_keeps_standard_tier(self):
        quality = {"decision": "pass"}
        self.assertEqual(_quality_entry_tier(quality, 0.65, self.cfg), "STANDARD")

    def test_watch_below_score_is_blocked(self):
        self.assertIsNone(_quality_entry_tier(self.watch, 0.65, self.cfg))

    def test_watch_with_unknown_spread_is_blocked(self):
        quality = {**self.watch, "top_of_book_spread_pct": None}
        self.assertIsNone(_quality_entry_tier(quality, 0.70, self.cfg))

    def test_watch_with_bearish_higher_timeframe_is_blocked(self):
        quality = {**self.watch, "higher_timeframe": {"status": "bearish"}}
        self.assertIsNone(_quality_entry_tier(quality, 0.70, self.cfg))

    def test_watch_with_insufficient_liquidity_is_blocked(self):
        quality = {**self.watch, "quote_volume_24h_usdt": 10000.0}
        self.assertIsNone(_quality_entry_tier(quality, 0.70, self.cfg))

    def test_watch_with_extreme_volatility_is_blocked(self):
        quality = {**self.watch, "realized_volatility_20": 0.05}
        self.assertIsNone(_quality_entry_tier(quality, 0.70, self.cfg))


class ModelAuthorityTests(unittest.TestCase):
    def setUp(self):
        self.cfg = SimpleNamespace(
            min_signal_score=0.56,
            watch_min_signal_score=0.50,
            watch_min_quality_score=52.0,
            max_signal_spread_pct=0.005,
            min_quote_volume_24h=3000.0,
        )
        self.quality = {
            "decision": "pass", "quality_score": 75.0,
            "top_of_book_spread_pct": 0.001,
            "quote_volume_24h_usdt": 100000.0,
            "trend": {"status": "bullish"},
            "higher_timeframe": {"status": "mixed"},
            "realized_volatility_20": 0.02,
        }

    def test_champion_probability_controls_open_decision(self):
        artifact = {"threshold": 0.70}
        self.assertIsNone(_model_entry_tier(0.69, artifact, self.quality, self.cfg))
        self.assertEqual(_model_entry_tier(0.70, artifact, self.quality, self.cfg), "STANDARD")

    def test_technical_score_never_authorizes_an_entry_without_champion(self):
        self.assertIsNone(_model_entry_tier(None, {}, self.quality, self.cfg))
        self.assertIsNone(_model_entry_tier(0.99, None, self.quality, self.cfg))
        self.assertIsNone(_baseline_entry_tier(0.56, self.cfg))
        self.assertIsNone(_baseline_entry_tier(0.99, self.cfg))

    def test_champion_connection_status_reports_missing_disconnected_and_active(self):
        from aicrypto.engine import _champion_connection_status
        missing=_champion_connection_status({},False,"schema")
        self.assertFalse(missing["active"])
        self.assertEqual(missing["reason_code"],"no_champion_artifact")
        disconnected=_champion_connection_status({"selected_model":"gbm","threshold":.6,"feature_schema_hash":"schema"},False,"schema")
        self.assertFalse(disconnected["active"])
        self.assertEqual(disconnected["reason_code"],"champion_weights_not_loaded")
        active=_champion_connection_status({"selected_model":"gbm","threshold":.6,"feature_schema_hash":"schema"},True,"schema")
        self.assertTrue(active["active"])

    def test_model_approved_signal_is_not_blocked_by_market_quality_gates(self):
        artifact = {"threshold": 0.60}
        bad_quality = {"decision": "reject", "quality_score": 0,
                       "top_of_book_spread_pct": 0.20,
                       "quote_volume_24h_usdt": 0,
                       "trend": {"status": "bearish"},
                       "higher_timeframe": {"status": "bearish"},
                       "realized_volatility_20": 0.90}
        self.assertEqual(_model_entry_tier(0.95, artifact, bad_quality, self.cfg), "STANDARD")


class ModelTradePlanTests(unittest.TestCase):
    def make_candles(self, count=30):
        rows=[]
        for i in range(count):
            close=100.0+i*0.1
            rows.append({"ts":i*300000,"open":close-0.05,"high":close+0.5,
                         "low":close-0.5,"close":close,"volume":1000.0})
        return rows

    def test_plan_uses_best_profitable_strategy_from_closed_history(self):
        samples=[]
        for i in range(10):
            samples.append({"strategy_tags":["hammer_candidate"],"timeframe":"1H",
                            "market_regime":"bullish_trend","net_return":0.02})
            samples.append({"strategy_tags":["bullish_engulfing"],"timeframe":"1H",
                            "market_regime":"bullish_trend","net_return":0.005})
        plan=_build_model_trade_plan(self.make_candles(),"1H",
                                     ["hammer_candidate","bullish_engulfing"],
                                     samples,"bullish_trend")
        self.assertEqual(plan["strategy"],"hammer_candidate")
        self.assertGreater(plan["take_profit"],plan["entry"])
        self.assertLess(plan["stop_loss"],plan["entry"])
        self.assertAlmostEqual(plan["risk_reward"],2.0)

    def test_plan_uses_safe_regime_fallback_without_enough_history(self):
        plan=_build_model_trade_plan(self.make_candles(),"4H",[],
                                     [],"bullish_trend")
        self.assertEqual(plan["strategy_source"],"regime_fallback")
        self.assertEqual(plan["strategy"],"TREND_FOLLOW")
        self.assertLess(plan["stop_loss"],plan["entry"])
        self.assertGreater(plan["take_profit"],plan["entry"])

    def test_plan_accepts_short_valid_history_and_rejects_invalid_market_data(self):
        plan = _build_model_trade_plan(self.make_candles(10), "1H", [], [], "unknown")
        self.assertIsNotNone(plan)
        self.assertGreater(plan["entry"], 0)
        self.assertIsNone(_build_model_trade_plan([], "1H", [], [], "unknown"))
        invalid = self.make_candles(10)
        invalid[-1]["close"] = 0
        self.assertIsNone(_build_model_trade_plan(invalid, "1H", [], [], "unknown"))


class FiveMinuteMonitoringTests(unittest.TestCase):
    def setUp(self):
        self.cfg = SimpleNamespace(
            fee_rate=0.001, slippage_rate=0.0005,
            trailing_start_progress=0.30, trailing_initial_lock=0.01,
            trailing_step_progress=0.05, trailing_step_lock=0.05,
        )

    def test_signal_creation_keeps_exact_entry_timestamp(self):
        signal = create_signal("BTC-USDT", "1H", {"ts": 123456789, "close": 100}, 0.8, [0.1])
        self.assertEqual(signal["created_ts"], 123456789)
        self.assertEqual(signal["last_processed_ts"], 123456789)

    def test_take_profit_has_at_least_four_percent_net_after_all_costs(self):
        signal = create_signal("BTC-USDT", "1H", {"ts": 123456789, "close": 100},
                               0.8, [0.1], tp_pct=0.02, fee=0.001,
                               slippage=0.0005, spread_pct=0.001,
                               min_net_tp_pct=0.04)
        net=_net_return_at_price(100,signal["tp"],0.001,0.001)
        self.assertGreaterEqual(net,0.04-1e-10)

    def test_trailing_starts_at_thirty_percent_net_tp_and_locks_one_percent_net(self):
        from aicrypto.paper import _price_for_net_return
        signal=create_signal("BTC-USDT","1H",{"ts":0,"close":100},0.8,[0.1],
                             tp_pct=0.06,fee=0.001,slippage=0.0005,
                             spread_pct=0.001,min_net_tp_pct=0.04)
        target_net=_net_return_at_price(100,signal["tp"],0.001,0.001)
        high=_price_for_net_return(100,target_net*0.30,0.001,0.001)
        update_signal(signal,{"ts":300000,"open":100,"high":high,"low":100,"close":high},
                      fee=0.001,slippage=0.0005,start=0.30,initial_lock=0.01,
                      step=0.05,step_lock=0.05)
        self.assertAlmostEqual(_net_return_at_price(100,signal["sl"],0.001,0.001),0.01,places=8)

    def test_trailing_locks_five_percent_of_net_tp_per_five_percent_progress(self):
        from aicrypto.paper import _price_for_net_return
        signal=create_signal("BTC-USDT","1H",{"ts":0,"close":100},0.8,[0.1],
                             tp_pct=0.06,fee=0.001,slippage=0.0005,
                             spread_pct=0.001,min_net_tp_pct=0.04)
        target_net=_net_return_at_price(100,signal["tp"],0.001,0.001)
        high=_price_for_net_return(100,target_net*0.35,0.001,0.001)
        update_signal(signal,{"ts":300000,"open":100,"high":high,"low":100,"close":high},
                      fee=0.001,slippage=0.0005,start=0.30,initial_lock=0.01,
                      step=0.05,step_lock=0.05)
        expected=0.01+0.05*target_net
        self.assertAlmostEqual(_net_return_at_price(100,signal["sl"],0.001,0.001),expected,places=8)

    def test_non_five_minute_signal_uses_each_new_five_minute_bar(self):
        signal = create_signal("BTC-USDT", "1H", {"ts": 300000, "close": 100}, 0.8, [0.1])
        market = {"BTC-USDT": {"5m": [
            {"ts": 300000, "open": 100, "high": 101, "low": 99.5, "close": 100.5},
            {"ts": 600000, "open": 100.5, "high": 102, "low": 100, "close": 101.5},
            {"ts": 900000, "open": 101.5, "high": 103, "low": 101, "close": 102.5},
        ]}}
        _advance_signals_on_5m([signal], market, self.cfg)
        self.assertEqual(signal["last_processed_ts"], 900000)

    def test_monitor_does_not_process_candles_before_signal_entry(self):
        signal = create_signal("ETH-USDT", "4H", {"ts": 600000, "close": 100}, 0.8, [0.1])
        market = {"ETH-USDT": {"5m": [
            {"ts": 300000, "open": 100, "high": 101, "low": 99, "close": 100},
            {"ts": 600000, "open": 100, "high": 101, "low": 99, "close": 100},
        ]}}
        _advance_signals_on_5m([signal], market, self.cfg)
        self.assertEqual(signal["last_processed_ts"], 600000)

    def test_signal_remains_open_until_first_confirmed_bar_at_or_after_48h(self):
        signal = create_signal("BTC-USDT", "1H", {"ts": 0, "close": 100}, 0.8, [0.1])
        before_expiry = {"ts": 48 * 60 * 60 * 1000 - 600000,
                         "open": 100, "high": 101, "low": 99, "close": 100.5}
        # This candle opens five minutes before expiry and closes exactly at 48h.
        expiry_bar = {"ts": 48 * 60 * 60 * 1000 - 300000,
                      "open": 100.5, "high": 101, "low": 99, "close": 100.25}
        market = {"BTC-USDT": {"5m": [before_expiry, expiry_bar]}}
        closed = _advance_signals_on_5m([signal], market, self.cfg)
        self.assertEqual(signal["status"], "CLOSED")
        self.assertEqual(signal["exit_reason"], "EXPIRED_48H")
        self.assertEqual(signal["gross_exit_price"], expiry_bar["close"])
        self.assertEqual(signal["closed_ts"], expiry_bar["ts"] + 300000)
        self.assertEqual(len(closed), 1)
        self.assertAlmostEqual(closed[0]["net_return"], signal["net_return"])
        self.assertEqual(closed[0]["label"], int(signal["net_return"] > 0))

    def test_wall_clock_expiry_closes_signal_when_5m_stream_is_missing(self):
        signal = create_signal("USDG-USDT", "15m", {"ts": 0, "close": 1.0}, 0.8, [0.1])
        now = 48 * 60 * 60 * 1000 + 60_000
        closed = _advance_signals_on_5m(
            [signal], {}, self.cfg, tickers={"USDG-USDT": {"last": 1.002}}, now_ms=now
        )
        self.assertEqual(signal["status"], "CLOSED")
        self.assertEqual(signal["exit_reason"], "EXPIRED_48H")
        self.assertEqual(signal["expiry_price_source"], "live_ticker")
        self.assertEqual(signal["closed_ts"], now)
        self.assertEqual(len(closed), 1)

    def test_wall_clock_expiry_uses_entry_if_ticker_and_candles_are_missing(self):
        signal = create_signal("USDG-USDT", "15m", {"ts": 0, "close": 1.0}, 0.8, [0.1])
        now = 48 * 60 * 60 * 1000 + 60_000
        closed = _advance_signals_on_5m([signal], {}, self.cfg, now_ms=now)
        self.assertEqual(signal["status"], "CLOSED")
        self.assertEqual(signal["expiry_price_source"], "last_known_or_entry_fallback")
        self.assertEqual(len(closed), 1)

    def test_take_profit_or_stop_loss_keeps_priority_on_expiry_bar(self):
        signal = create_signal("BTC-USDT", "1H", {"ts": 0, "close": 100}, 0.8, [0.1],
                               tp_pct=0.02, min_net_tp_pct=0.0)
        # Keep this test's configured TP unchanged by the legacy-level refresh.
        self.cfg.min_net_tp_pct = 0.0
        expiry_bar = {"ts": 48 * 60 * 60 * 1000 - 300000, "open": 100,
                      "high": signal["tp"] + 1, "low": 99, "close": signal["tp"]}
        closed = _advance_signals_on_5m([signal], {"BTC-USDT": {"5m": [expiry_bar]}}, self.cfg)
        self.assertEqual(signal["exit_reason"], "TAKE_PROFIT")
        self.assertEqual(len(closed), 1)

    def test_monitor_ignores_other_symbols(self):
        signal = create_signal("BTC-USDT", "15m", {"ts": 300000, "close": 100}, 0.8, [0.1])
        market = {"ETH-USDT": {"5m": [{"ts": 600000, "open": 100, "high": 102, "low": 99, "close": 101}]}}
        _advance_signals_on_5m([signal], market, self.cfg)
        self.assertEqual(signal["last_processed_ts"], 300000)


class PreChampionSelectionTests(unittest.TestCase):
    def candidate(self, symbol, score, timeframe="5m"):
        return {"symbol": symbol, "timeframe": timeframe, "score": score}

    def test_selects_highest_scoring_50_unique_assets_each_cycle(self):
        candidates = [self.candidate(f"COIN{i}-USDT", i / 1000) for i in range(70)]
        candidates += [self.candidate("COIN69-USDT", 0.99, "1H")]
        selected, details = _select_pre_champion_candidates(candidates, set(), limit=50)
        self.assertEqual(len(selected), 49)
        self.assertEqual(selected[0]["symbol"], "COIN69-USDT")
        self.assertEqual(len({row["symbol"] for row in selected}), 49)
        self.assertEqual(details["limit_per_cycle"], 50)
        self.assertEqual(details["ranked_top_n"], 50)
        self.assertFalse(details["backfill_enabled"])

    def test_open_asset_is_skipped_without_backfilling_rank_51(self):
        candidates = [
            self.candidate("OPEN-USDT", 1.0),
            self.candidate("NEW-A-USDT", 0.9),
            self.candidate("NEW-B-USDT", 0.8),
        ]
        selected, details = _select_pre_champion_candidates(
            candidates, {"OPEN-USDT"}, limit=2
        )
        self.assertEqual([row["symbol"] for row in selected], ["NEW-A-USDT"])
        self.assertEqual(selected[0]["_selection_rank"], 2)
        self.assertEqual(details["ranked_top_n"], 2)
        self.assertEqual(details["skipped_open_assets"], 1)
        self.assertFalse(details["backfill_enabled"])

    def test_open_assets_reduce_count_without_using_rank_51_or_below(self):
        candidates=[self.candidate(f"COIN{i}-USDT",1.0-i/1000) for i in range(60)]
        open_symbols={f"COIN{i}-USDT" for i in range(10)}
        selected,details=_select_pre_champion_candidates(candidates,open_symbols,limit=50)
        self.assertEqual(len(selected),40)
        self.assertEqual(details["ranked_top_n"],50)
        self.assertEqual(details["skipped_open_assets"],10)
        self.assertNotIn("COIN50-USDT",{row["symbol"] for row in selected})

    def test_no_cumulative_lifetime_cap_across_cycles(self):
        prior_closed_and_open = [{"pre_champion_selection": True} for _ in range(75)]
        selected, details = _select_pre_champion_candidates(
            [self.candidate("NEXT-CYCLE-USDT", 0.95)], set(), limit=50
        )
        self.assertEqual(len(prior_closed_and_open), 75)  # Historical signals do not consume this cycle's quota.
        self.assertEqual([row["symbol"] for row in selected], ["NEXT-CYCLE-USDT"])
        self.assertEqual(details["selected_this_cycle"], 1)

    def test_only_one_timeframe_per_asset_is_selected_in_same_cycle(self):
        candidates = [
            self.candidate("BTC-USDT", 0.90, "1H"),
            self.candidate("BTC-USDT", 0.85, "5m"),
            self.candidate("ETH-USDT", 0.80, "4H"),
        ]
        selected, details = _select_pre_champion_candidates(candidates, set(), limit=50)
        self.assertEqual([(row["symbol"], row["timeframe"]) for row in selected],
                         [("BTC-USDT", "1H"), ("ETH-USDT", "4H")])
        self.assertEqual(details["skipped_duplicate_timeframes"], 1)



class SmartEntryPendingTests(unittest.TestCase):
    def setUp(self):
        self.cfg=SimpleNamespace(fee_rate=0.001,slippage_rate=0.0005,min_net_tp_pct=0.04)

    def candidate(self):
        return {
            "symbol":"BTC-USDT","timeframe":"5m","entry_price":110.0,
            "score":0.91,"raw_score":0.9,"decision_probability":0.9,
            "model_probability":0.9,"model_id":"champion-1","model_version":"gbm",
            "champion_accepted_at":"2026-12-01T00:00:00Z",
            "baseline_technical_score":0.7,"model_threshold":0.65,
            "entry_tier":"STANDARD","decision_source":"validated_champion_model",
            "quality":{"top_of_book_spread_pct":0.001,"decision":"pass"},
            "decision_explanation":{"accepted":True},
            "multi_head_diagnostics":{},"validated_head_ranking":{},
            "trade_plan":{"entry":100.0,"entry_zone_low":98.0,"entry_zone_high":102.0,
                "entry_preferred":100.0,"atr":1.0,"take_profit":106.0,"stop_loss":97.0,
                "risk_reward":2.0,"risk_pct":0.03,"plan_source":"supervised_excursion_model",
                "strategy":"PULLBACK","strategy_source":"test","strategy_stats":{}},
            "vector":[0.1,0.2],"feature_schema_hash":"schema-1",
            "market_regime":"bullish_trend","news_adjustment":0.0,"news_features":[]
        }

    def test_zone_touch_opens_signal_and_starts_48h_from_actual_fill(self):
        now=2_000_000
        pending=_make_pending_entry(self.candidate(),now)
        remaining,activated,expired=_advance_pending_entries(
            [pending],{},{"BTC-USDT":{"last":"100.5"}},now+60_000,self.cfg
        )
        self.assertEqual(remaining,[])
        self.assertEqual(expired,[])
        self.assertEqual(len(activated),1)
        signal=activated[0]
        self.assertEqual(signal["status"],"OPEN")
        self.assertEqual(signal["entry"],100.5)
        self.assertEqual(signal["created_ts"],now+60_000)
        self.assertEqual(signal["expires_at"],now+60_000+48*60*60*1000)
        self.assertEqual(signal["entry_trigger"],"smart_entry_zone_touch")

    def test_pending_entry_activates_when_confirmed_5m_bar_crosses_zone(self):
        now=2_000_000
        pending=_make_pending_entry(self.candidate(),now)
        market={"BTC-USDT":{"5m":[{"ts":now+300_000,"open":103.0,
            "high":104.0,"low":99.0,"close":100.0}]}}
        remaining,activated,expired=_advance_pending_entries(
            [pending],market,{},now+600_000,self.cfg
        )
        self.assertEqual(len(activated),1)
        self.assertEqual(activated[0]["entry"],100.0)
        self.assertEqual(activated[0]["created_ts"],now+600_000)

    def test_pending_entry_is_cancelled_when_champion_is_unavailable_or_replaced(self):
        now=2_000_000
        pending=_make_pending_entry(self.candidate(),now)
        remaining,activated,expired=_advance_pending_entries(
            [pending],{},{"BTC-USDT":{"last":"100"}},now+60_000,self.cfg,
            active_model_id="different-champion",champion_active=True
        )
        self.assertEqual(remaining,[])
        self.assertEqual(activated,[])
        self.assertEqual(expired[0]["status"],"CANCELLED")
        self.assertEqual(expired[0]["cancel_reason"],"champion_unavailable_or_changed")

    def test_candle_fill_never_uses_preferred_price_not_traded_by_the_bar(self):
        now=2_000_000
        pending=_make_pending_entry(self.candidate(),now)
        market={"BTC-USDT":{"5m":[{"ts":now+300_000,"open":99.4,
            "high":99.5,"low":99.2,"close":99.4}]}}
        remaining,activated,expired=_advance_pending_entries(
            [pending],market,{},now+600_000,self.cfg
        )
        self.assertEqual(len(activated),1)
        self.assertEqual(activated[0]["entry"],99.5)

    def test_pending_entry_is_cancelled_after_12h_without_opening_signal(self):
        now=2_000_000
        pending=_make_pending_entry(self.candidate(),now)
        self.assertEqual(pending["expires_at"],now+12*60*60*1000)
        remaining,activated,expired=_advance_pending_entries(
            [pending],{},{"BTC-USDT":{"last":"110"}},now+12*60*60*1000,self.cfg
        )
        self.assertEqual(remaining,[])
        self.assertEqual(activated,[])
        self.assertEqual(expired[0]["status"],"CANCELLED")
        self.assertEqual(expired[0]["cancel_reason"],"entry_zone_not_reached_within_12h")

    def test_legacy_48h_pending_entry_is_migrated_to_12h_deadline(self):
        now=2_000_000
        pending=_make_pending_entry(self.candidate(),now)
        pending["expires_at"]=now+48*60*60*1000
        remaining,activated,expired=_advance_pending_entries(
            [pending],{},{"BTC-USDT":{"last":"110"}},now+12*60*60*1000,self.cfg
        )
        self.assertEqual(remaining,[])
        self.assertEqual(activated,[])
        self.assertEqual(expired[0]["status"],"CANCELLED")
        self.assertEqual(expired[0]["expires_at"],now+12*60*60*1000)
        self.assertEqual(expired[0]["cancel_reason"],"entry_zone_not_reached_within_12h")



class RealOnlyLearningAndCooldownTests(unittest.TestCase):
    def test_training_cohort_uses_real_closed_samples_only(self):
        live=[{"signal_id":"live-1","entry_ts":1,"closed_ts":2,"net_return":0.01,
               "feature_schema_hash":"schema","x":[0.1]}]
        cohort,report=_build_decision_policy_training_cohort(
            live,{"schema":["feature_a"]},["feature_a"],"schema")
        self.assertEqual([row["signal_id"] for row in cohort],["live-1"])
        self.assertEqual(report["live_samples"],1)
        self.assertEqual(report["sample_sources"],["live"])
        self.assertEqual(report["sample_sources"],["live"])
        self.assertEqual(len(_combine_training_samples(live)[0]),1)

    def test_active_champion_is_evaluated_only_after_100_new_real_closes(self):
        rows=[{"status":"CLOSED","decision_source":"validated_champion_model",
               "model_id":"champion-a","net_return":-0.01,"closed_ts":i+1}
              for i in range(99)]
        state={"model_artifact":{"model_id":"champion-a"},"signals":rows,
               "champion_evaluation":{"model_id":"champion-a","last_evaluated_count":0}}
        first=_update_champion_evaluation(state,1_000_000)
        self.assertFalse(first["paused"])
        self.assertEqual(first["closes_until_evaluation"],1)
        state["signals"].append({"status":"CLOSED","decision_source":"validated_champion_model",
            "model_id":"champion-a","net_return":-0.01,"closed_ts":100})
        evaluated=_update_champion_evaluation(state,1_000_001)
        self.assertEqual(evaluated["last_evaluated_count"],100)
        self.assertEqual(evaluated["last_evaluation"]["batch_size"],100)
        self.assertTrue(evaluated["paused"])
        self.assertEqual(evaluated["cooldown_until"],1_000_001+24*60*60*1000)

    def test_cooldown_expiry_starts_a_fresh_100_close_batch(self):
        rows=[{"status":"CLOSED","decision_source":"validated_champion_model",
               "model_id":"champion-a","net_return":-0.01,"closed_ts":i+1}
              for i in range(100)]
        state={"model_artifact":{"model_id":"champion-a"},"signals":rows,
               "champion_evaluation":{"model_id":"champion-a","last_evaluated_count":0}}
        first=_update_champion_evaluation(state,1_000_000)
        self.assertTrue(first["paused"])
        resumed=_update_champion_evaluation(state,1_000_000+24*60*60*1000)
        self.assertFalse(resumed["paused"])
        self.assertEqual(resumed["last_evaluated_count"],100)
        self.assertEqual(resumed["closes_until_evaluation"],100)

    def test_new_champion_immediately_clears_old_champion_cooldown(self):
        state={"model_artifact":{"model_id":"champion-b"},"signals":[],
               "champion_evaluation":{"model_id":"champion-a","last_evaluated_count":100,
                   "cooldown_until":9_999_999_999,"paused":True}}
        promoted=_update_champion_evaluation(state,2_000_000)
        self.assertFalse(promoted["paused"])
        self.assertEqual(promoted["model_id"],"champion-b")
        self.assertIsNone(promoted["cooldown_until"])
        self.assertEqual(promoted["closes_until_evaluation"],100)


class LearningSchemaRegressionTests(unittest.TestCase):
    def test_historical_samples_are_migrated_by_feature_id_without_deletion(self):
        original={"signal_id":"old-1","feature_schema_hash":"old",
                  "x":[1.0,2.0],"net_return":0.01}
        migrated,failed=_migrate_samples_to_schema(
            [original],{"old":["alpha","beta"]},
            ["beta","gamma","alpha"],"current"
        )
        self.assertEqual(failed,0)
        self.assertEqual(len(migrated),1)
        self.assertEqual(migrated[0]["x"],[2.0,0.0,1.0])
        self.assertEqual(migrated[0]["feature_schema_hash"],"current")
        self.assertEqual(original["x"],[1.0,2.0])
        self.assertEqual(original["feature_schema_hash"],"old")

    def test_pattern_projection_removes_news_and_market_context_and_aligns_names(self):
        registry=[{"id":"core_a"},{"id":"evolved_b"},{"id":"core_c"}]
        # Canonical layout: core_a, core_c, two news fields, evolved_b, five context fields.
        feature_names=["core_a","core_c","news_0","news_1","evolved_b",
                       "ctx_0","ctx_1","ctx_2","ctx_3","ctx_4"]
        sample={"signal_id":"s1","x":[10,20,30,40,50,60,61,62,63,64]}
        projected,names,invalid=_project_pattern_discovery_samples(
            [sample],[0,2],[1],2,feature_names,registry
        )
        self.assertEqual(invalid,0)
        self.assertEqual(names,["core_a","core_c","evolved_b"])
        self.assertEqual(projected[0]["x"],[10.0,20.0,50.0])
        self.assertEqual(sample["x"],[10,20,30,40,50,60,61,62,63,64])

    def test_pattern_projection_rejects_wrong_width_instead_of_silent_misalignment(self):
        projected,names,invalid=_project_pattern_discovery_samples(
            [{"x":[1,2,3]}],[0],[1],1,["core","news","evolved","ctx"],
            [{"id":"core"},{"id":"evolved"}]
        )
        self.assertEqual(projected,[])
        self.assertEqual(invalid,1)
        self.assertEqual(names,["core","evolved"])


if __name__ == "__main__":
    unittest.main()
