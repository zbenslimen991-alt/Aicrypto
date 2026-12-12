import unittest
import numpy as np

from aicrypto.decision_policy import (train_decision_policy, select_strategy, predict_levels,
    predict_decision_heads, decision_policy_readiness, evaluate_decision_heads)
from aicrypto.paper import create_signal, update_signal


class SupervisedDecisionPolicyTests(unittest.TestCase):
    def make_samples(self, count=50):
        rows=[]
        for i in range(count):
            x=[float(i)/count, float(i%7)/7.0, float(i%5)/5.0]
            for name,base in (("alpha",0.008),("beta",0.001)):
                ret=base + (0.02 if i%2 else -0.015) + x[0]*0.002
                entry_ts=1700000000000+len(rows)*6*60*60*1000
                rows.append({
                    "x":x,"net_return":ret,"label":int(ret>0),
                    "entry_ts":entry_ts,"closed_ts":entry_ts+60*60*1000,
                    "strategy_tags":[name],"timeframe":"1H",
                    "market_regime":"bullish_trend",
                    "max_favorable_pct":0.02+x[0]*0.01,
                    "max_adverse_pct":0.006+x[1]*0.003,
                    "best_entry_pullback_pct":0.004+x[2]*0.002,
                    "entry_timing_label_version":1,"entry_timing_observed_bars":12,
                })
        return rows

    def test_policy_trains_strategy_heads_and_level_model(self):
        samples=self.make_samples()
        policy=train_decision_policy(samples)
        self.assertEqual(policy["strategy_heads"],2)
        self.assertIsNotNone(policy["levels"])
        selected,source,stats=select_strategy(
            ["alpha","beta"],[0.4,0.2,0.6],policy,samples,"1H","bullish_trend"
        )
        self.assertIn(selected,("alpha","beta"))
        self.assertEqual(source,"supervised_expected_return")
        self.assertIsNotNone(stats)
        plan=predict_levels([0.4,0.2,0.6],100.0,1.0,policy,"bullish_trend")
        self.assertEqual(plan["plan_source"],"supervised_excursion_model")
        self.assertLess(plan["stop_loss"],100.0)
        self.assertGreater(plan["take_profit"],100.0)
        self.assertLessEqual(plan["entry_zone_low"],100.0)

    def test_multi_head_models_learn_probability_return_risk_and_entry_timing(self):
        samples=self.make_samples(50)
        for i,row in enumerate(samples):
            row["signal_id"]=str(i)
        policy=train_decision_policy(samples)
        self.assertEqual(policy["version"],5)
        self.assertEqual(policy["training_method"],"per_head_tune_selected_estimators")
        self.assertIn("profitability",policy["heads"])
        self.assertIn("expected_return",policy["heads"])
        self.assertIn("downside_risk",policy["heads"])
        self.assertIsNotNone(policy["entry_timing"])
        result=predict_decision_heads([0.4,0.2,0.6],policy)
        self.assertIsNotNone(result["profit_probability"])
        self.assertIsNotNone(result["expected_net_return"])
        self.assertIsNotNone(result["predicted_adverse_pct"])
        self.assertIsNotNone(result["predicted_pullback_pct"])
        self.assertIn("entry_timing",result["available_heads"])
        self.assertEqual(result["status"],"supervised_diagnostics")

    def test_walk_forward_validation_uses_temporal_embargo_and_reports_head_metrics(self):
        samples=self.make_samples(80)
        policy=train_decision_policy(samples)
        validation=policy["walk_forward_validation"]
        self.assertEqual(validation["method"],"purged_chronological_60_20_20")
        self.assertGreater(validation["train_samples"],0)
        self.assertGreater(validation["tune_samples"],0)
        self.assertGreater(validation["test_samples"],0)
        self.assertGreaterEqual(validation["train_to_tune_gap_ms"],4*60*60*1000)
        self.assertGreaterEqual(validation["tune_to_test_gap_ms"],4*60*60*1000)
        self.assertIn("expected_return",validation["heads"])
        self.assertIn("downside_risk",validation["heads"])
        self.assertIn("entry_timing",validation["heads"])
        self.assertEqual(validation["gap_hours"],4)
        self.assertIn("threshold",validation["heads"]["profitability"])
        self.assertIn("risk_limit_pct",validation["heads"]["downside_risk"])
        self.assertIn(validation["heads"]["expected_return"]["selected_algorithm"],
                      ("hist_gradient_boosting","random_forest","extra_trees"))
        self.assertIn(validation["heads"]["entry_timing"]["selected_algorithm"],
                      ("hist_gradient_boosting","random_forest","extra_trees"))

    def test_sparse_recent_entry_timing_labels_get_their_own_purged_split(self):
        samples=self.make_samples(100)
        # Simulate a label introduced late: the earliest half of the history has
        # no observed 12-bar entry-timing outcome.
        for row in samples[:100]:
            row.pop("best_entry_pullback_pct",None)
            row["entry_timing_label_version"]=0
            row["entry_timing_observed_bars"]=0
        policy=train_decision_policy(samples)
        timing=(policy["walk_forward_validation"]["heads"]["entry_timing"])
        self.assertGreater(timing.get("train_samples",0),0,timing)
        self.assertGreater(timing.get("tune_samples",0),0,timing)
        self.assertGreater(timing.get("test_samples",0),0,timing)
        self.assertIn(timing.get("selected_algorithm"),
                      ("hist_gradient_boosting","random_forest","extra_trees"))
        self.assertGreaterEqual(
            policy["walk_forward_validation"].get("gap_hours",0),4
        )

    def _fully_validated_policy(self):
        names=("profitability","expected_return","downside_risk","entry_timing")
        return {
            "heads": {
                "profitability":{"model":"present"},
                "expected_return":{"model":"present"},
                "downside_risk":{"model":"present"},
            },
            "entry_timing":{"model":"present"},
            "head_status":{name:{"status":"trained"} for name in names},
            "walk_forward_validation":{
                "status":"validated","heads":{
                    "profitability":{"validated":True,"threshold":0.60},
                    "expected_return":{"validated":True},
                    "downside_risk":{"validated":True,"risk_limit_pct":0.025},
                    "entry_timing":{"validated":True},
                }
            }
        }

    def test_all_four_heads_are_mandatory_and_approve_together(self):
        policy=self._fully_validated_policy()
        diagnostics={"profit_probability":0.72,"expected_net_return":0.008,
                     "predicted_adverse_pct":0.018,"predicted_pullback_pct":0.012}
        readiness=decision_policy_readiness(policy)
        self.assertTrue(readiness["ready"],readiness)
        decision=evaluate_decision_heads(diagnostics,policy)
        self.assertTrue(decision["accepted"],decision)
        self.assertEqual(decision["failed_heads"],[])

    def test_two_validated_heads_are_sufficient_and_only_they_are_vetoes(self):
        policy=self._fully_validated_policy()
        validation=policy["walk_forward_validation"]["heads"]
        validation["profitability"]["validated"]=False
        validation["expected_return"]["validated"]=False
        diagnostics={"profit_probability":0.01,"expected_net_return":-0.02,
                     "predicted_adverse_pct":0.018,"predicted_pullback_pct":0.012}
        readiness=decision_policy_readiness(policy)
        self.assertTrue(readiness["ready"],readiness)
        self.assertEqual(set(readiness["validated_heads"]),{"downside_risk","entry_timing"})
        decision=evaluate_decision_heads(diagnostics,policy)
        self.assertTrue(decision["accepted"],decision)
        self.assertEqual(set(decision["active_heads"]),{"downside_risk","entry_timing"})

    def test_fewer_than_two_validated_heads_fails_closed(self):
        policy=self._fully_validated_policy()
        policy["walk_forward_validation"]["heads"]["entry_timing"]["validated"]=False
        policy["entry_timing"]={}
        policy["walk_forward_validation"]["heads"]["expected_return"]["validated"]=False
        policy["walk_forward_validation"]["heads"]["profitability"]["validated"]=False
        readiness=decision_policy_readiness(policy)
        self.assertFalse(readiness["ready"])
        decision=evaluate_decision_heads(
            {"profit_probability":0.9,"expected_net_return":0.02,
             "predicted_adverse_pct":0.01,"predicted_pullback_pct":0.01},policy
        )
        self.assertFalse(decision["accepted"])
        self.assertEqual(decision["reason"],"minimum_validated_heads_not_met")

    def test_each_head_can_veto_a_champion_candidate(self):
        policy=self._fully_validated_policy()
        base={"profit_probability":0.72,"expected_net_return":0.008,
              "predicted_adverse_pct":0.018,"predicted_pullback_pct":0.012}
        cases=[
            ("profitability",{"profit_probability":0.59}),
            ("expected_return",{"expected_net_return":-0.001}),
            ("downside_risk",{"predicted_adverse_pct":0.026}),
            ("entry_timing",{"predicted_pullback_pct":0.041}),
        ]
        for name,override in cases:
            with self.subTest(head=name):
                decision=evaluate_decision_heads({**base,**override},policy)
                self.assertFalse(decision["accepted"])
                self.assertIn(name,decision["failed_heads"])

    def test_missing_head_prediction_fails_closed(self):
        policy=self._fully_validated_policy()
        diagnostics={"profit_probability":0.72,"expected_net_return":0.008,
                     "predicted_adverse_pct":0.018}
        decision=evaluate_decision_heads(diagnostics,policy)
        self.assertFalse(decision["accepted"])
        self.assertEqual(decision["reason"],"validated_head_prediction_missing")
        self.assertIn("entry_timing",decision["missing_predictions"])

    def test_multi_head_models_wait_for_sufficient_closed_samples(self):
        policy=train_decision_policy(self.make_samples(10))
        result=predict_decision_heads([0.4,0.2,0.6],policy)
        self.assertEqual(policy["heads"],{})
        self.assertEqual(result["status"],"collecting_closed_signal_history")
        self.assertIsNone(result["profit_probability"])

    def test_duplicate_signal_ids_are_not_trained_twice(self):
        rows=self.make_samples(30)
        for i,row in enumerate(rows):
            row["signal_id"]=str(i//2)
        policy=train_decision_policy(rows)
        self.assertEqual(policy["input_samples"],len(rows))
        self.assertEqual(policy["duplicate_samples"],len(rows)//2)
        self.assertEqual(policy["trained_samples"],len(rows)//2)

    def test_policy_falls_back_until_enough_closed_samples_exist(self):
        policy=train_decision_policy(self.make_samples(10))
        self.assertEqual(policy["strategy_heads"],0)
        self.assertIsNone(policy["levels"])
        plan=predict_levels([0.1,0.2,0.3],100.0,1.0,policy,"bullish_trend")
        self.assertEqual(plan["plan_source"],"atr_fallback")
        self.assertGreater(plan["entry_zone_high"],plan["entry_zone_low"])
        self.assertGreater(plan["entry_preferred"],plan["entry_zone_low"])
        self.assertLess(plan["entry_preferred"],plan["entry"])


class SignalExcursionLabelTests(unittest.TestCase):
    def test_closed_signal_contains_supervised_excursion_targets(self):
        signal=create_signal("BTC-USDT","1H",{"ts":1,"close":100.0},0.8,[0.1],
                             tp_pct=0.02,sl_pct=0.02,min_net_tp_pct=0.0)
        for i in range(12):
            sample=update_signal(signal,{"ts":300001+i*300000,"open":100.0,
                "high":100.5,"low":99.0,"close":100.2},fee=0.0,slippage=0.0)
            self.assertIsNone(sample)
        sample=update_signal(signal,{"ts":3900001,"open":100.0,"high":103.0,
                                     "low":100.0,"close":102.5},
                             fee=0.0,slippage=0.0)
        self.assertIsNotNone(sample)
        self.assertAlmostEqual(sample["max_favorable_pct"],0.03)
        self.assertAlmostEqual(sample["max_adverse_pct"],0.01)
        self.assertAlmostEqual(sample["best_entry_pullback_pct"],0.01)
        self.assertEqual(sample["entry_timing_label_version"],1)
        self.assertEqual(sample["entry_timing_observed_bars"],12)


if __name__ == "__main__":
    unittest.main()
