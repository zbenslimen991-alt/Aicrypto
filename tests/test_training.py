import unittest
import numpy as np

from aicrypto.training import (ModelTournament, _platt_calibrate, _split_calibration_selection,
                               _split_forward_test, _threshold_diagnostics, _forward_acceptance_decision,
                               _training_sample_weights)
from aicrypto.features import MARKET_CONTEXT_TIMEFRAMES, market_context_vector


class TournamentTests(unittest.TestCase):
    def test_market_context_vector_encodes_one_shared_timeframe(self):
        for index,timeframe in enumerate(MARKET_CONTEXT_TIMEFRAMES):
            vector=market_context_vector(timeframe)
            self.assertEqual(vector.shape,(5,))
            self.assertEqual(float(vector.sum()),1.0)
            self.assertEqual(float(vector[index]),1.0)
        self.assertEqual(float(market_context_vector("unsupported").sum()),0.0)

    def test_training_weights_balance_classes_without_dropping_samples(self):
        labels = np.asarray([0] * 90 + [1] * 10)
        returns = np.asarray([-0.01] * 89 + [-0.09] + [0.01] * 9 + [0.08])
        weights, report = _training_sample_weights(labels, returns)
        self.assertEqual(len(weights), len(labels))
        self.assertTrue(np.isfinite(weights).all())
        self.assertTrue(np.all(weights > 0))
        self.assertAlmostEqual(float(weights.mean()), 1.0, places=6)
        self.assertGreater(float(weights[90:].mean()), float(weights[:90].mean()))
        self.assertGreater(float(weights[89]), float(weights[0]))
        self.assertTrue(report["all_samples_retained"])
        self.assertEqual(report["samples"], 100)

    def test_threshold_diagnostics_report_every_threshold_and_rejection_reason(self):
        labels = np.asarray([0, 1] * 20)
        probabilities = np.linspace(.10, .39, 40)
        returns = np.where(labels == 1, .01, -.01)
        report = _threshold_diagnostics(labels, probabilities, returns)
        self.assertEqual(report["selection_samples"], 40)
        self.assertEqual(report["minimum_required_trades"], 5)
        self.assertEqual(len(report["thresholds"]), 17)
        self.assertGreater(report["eligible_thresholds"], 0)
        self.assertTrue(any(row["selected_trades"] >= 5 for row in report["thresholds"]))
        self.assertEqual(report["probability_max"], float(probabilities.max()))
        self.assertGreaterEqual(min(row["threshold"] for row in report["thresholds"]),
                                float(probabilities.min()))
        self.assertLessEqual(max(row["threshold"] for row in report["thresholds"]),
                             float(probabilities.max()))

    def test_time_split_and_report_are_generated(self):
        rng = np.random.default_rng(12)
        rows = []
        for i in range(300):
            x = rng.normal(size=8).astype(float)
            label = int(x[0] + .25*x[1] > 0)
            ret = .012 if label else -.009
            rows.append({"x": x.tolist(), "label": label, "net_return": ret,
                         "signal_id": str(i), "entry_ts": (i+1)*3_600_000, "closed_ts": (i+1)*3_600_000+100,
                         "symbol":f"ASSET-{i%6}",
                         "timeframe":MARKET_CONTEXT_TIMEFRAMES[i%len(MARKET_CONTEXT_TIMEFRAMES)]})
        report, artifact = ModelTournament(8, layers=2, width=4).run(rows)
        self.assertEqual(report["validation"], "purged_chronological_60_20_20")
        self.assertEqual(report["train_samples"], 176)
        self.assertEqual(report["tune_samples"], 56)
        self.assertEqual(report["test_samples"], 60)
        self.assertIn("gbm", report["auc"])
        self.assertIn("nn", report["auc"])
        self.assertIn("ens", report["auc"])
        self.assertIn("gate_auc", report)
        self.assertIn("explainability", report)
        self.assertIn("calibration", report)
        self.assertIn("expected_calibration_error", report["test"])
        self.assertIn("forward_test", report)
        self.assertTrue(report["forward_test"].get("used_for_acceptance", False))
        self.assertTrue(report["forward_test_split"]["used_for_acceptance"])
        self.assertIn("invalid_samples_by_reason", report["data_quality"])
        coverage=report["data_quality"]["market_generalization"]
        self.assertEqual(coverage["mode"],"one_global_champion_for_all_spot_assets")
        self.assertEqual(coverage["distinct_symbols"],6)
        self.assertEqual(coverage["distinct_timeframes"],5)
        self.assertEqual(coverage["symbol_timeframe_groups"],30)
        self.assertIsInstance(report["accepted"], bool)
        if not report["accepted"]:
            self.assertEqual(artifact, {})


    def test_forward_test_is_disjoint_and_has_four_hour_embargo(self):
        rows=[]
        for i in range(80):
            entry=(i+1)*3_600_000
            rows.append(([float(i)],i%2,.01 if i%2 else -.01,entry,entry+60_000))
        acceptance,forward,report=_split_forward_test(rows,gap_ms=4*60*60*1000,min_each=10)
        self.assertGreaterEqual(len(acceptance),10)
        self.assertGreaterEqual(len(forward),10)
        self.assertLess(max(row[3] for row in acceptance),min(row[3] for row in forward))
        self.assertGreaterEqual(min(row[3] for row in forward)-max(row[4] for row in acceptance),4*60*60*1000)
        self.assertTrue(report["used_for_acceptance"])

    def test_missing_gbm_checkpoint_fails_closed_instead_of_falling_back_to_nn(self):
        class DummyNN:
            def predict(self, x):
                return 0.99
        with self.assertRaises(RuntimeError):
            ModelTournament.predict({"selected_model":"gbm","gbm_pickle":"not-a-valid-pickle",
                                     "calibration":{}},[0.1,0.2],DummyNN())

    def test_negative_platt_slope_falls_back_to_original_scores(self):
        # Deliberately inverse labels produce a negative logistic slope.
        raw = np.linspace(.1, .9, 40)
        labels = (raw < .5).astype(int)
        evaluation = np.asarray([.2, .4, .6, .8])
        test = np.asarray([.3, .7])
        calibrated_eval, calibrated_test, report = _platt_calibrate(
            raw, labels, evaluation, test
        )
        self.assertEqual(report["method"], "identity")
        self.assertEqual(report["status"], "non_monotonic_calibration_fallback")
        np.testing.assert_allclose(calibrated_eval, evaluation)
        np.testing.assert_allclose(calibrated_test, test)

    def test_platt_calibration_is_fitted_on_separate_calibration_slice(self):
        raw = np.linspace(.1, .9, 40)
        labels = (raw > .5).astype(int)
        evaluation = np.asarray([.2, .4, .6, .8])
        test = np.asarray([.3, .7])
        calibrated_eval, calibrated_test, report = _platt_calibrate(
            raw, labels, evaluation, test
        )
        self.assertIn(report["status"], ("fitted", "identity_no_out_of_fold_improvement"))
        self.assertIn(report["method"], ("platt_logistic", "identity"))
        self.assertTrue(np.all((calibrated_eval >= 0) & (calibrated_eval <= 1)))
        self.assertTrue(np.all((calibrated_test >= 0) & (calibrated_test <= 1)))
        if report["status"] == "identity_no_out_of_fold_improvement":
            self.assertGreaterEqual(report["calibrated_brier"], report["raw_brier"] - 1e-5)

    def test_overlapping_trade_labels_are_purged(self):
        rng = np.random.default_rng(21)
        rows = []
        for i in range(300):
            x = rng.normal(size=6).astype(float)
            label = i % 2
            rows.append({"x": x.tolist(), "label": label,
                         "net_return": .01 if label else -.008,
                         "signal_id": str(i), "entry_ts": (i + 1) * 3_600_000,
                         "closed_ts": (i + 1) * 3_600_000 + 9_000_000})
        report, _ = ModelTournament(6, layers=2, width=4).run(rows)
        self.assertEqual(report["data_quality"]["purging"], "entry_ts_to_previous_closed_ts_four_hour_embargo")
        self.assertGreater(report["data_quality"]["purged_train_samples"], 0)
        self.assertGreater(report["data_quality"]["purged_tune_samples"], 0)
        self.assertGreater(report["data_quality"]["purged_calibration_samples"], 0)
        b=report["data_quality"]["time_boundaries"]
        self.assertGreaterEqual(b["train_to_tune_gap_ms"],4*60*60*1000)
        self.assertGreaterEqual(b["calibration_to_selection_gap_ms"],4*60*60*1000)
        self.assertGreaterEqual(b["selection_to_test_gap_ms"],4*60*60*1000)
        self.assertTrue(report["data_quality"]["temporal_gap_checks"]["all_gaps_valid"])
        self.assertTrue(report["data_quality"]["dataset_fingerprint"])


    def test_tune_split_adapts_to_overlap_purging_without_leakage(self):
        # The old fixed midpoint leaves too few calibration rows after purge.
        rows = []
        for i in range(60):
            entry = (i + 1) * 3_600_000
            label = i % 2
            # The first 25 rows have short outcomes; the rest overlap the
            # earliest selection entries and must be purged from calibration.
            close = entry + (100_000 if i < 25 else 50 * 3_600_000)
            rows.append(([float(i)], label, .01 if label else -.01, entry, close))
        raw, calibration, selection, indices, report = _split_calibration_selection(rows, gap_ms=4 * 60 * 60 * 1000)
        self.assertGreaterEqual(len(calibration), 20)
        self.assertGreaterEqual(len(selection), 5)
        self.assertEqual(len(indices), len(calibration))
        self.assertGreaterEqual(min(r[3] for r in selection)-max(r[4] for r in calibration),4*60*60*1000)
        self.assertEqual(report["selection_start"], min(r[3] for r in selection))
        self.assertEqual(report["calibration_samples"], len(calibration))
        self.assertEqual(report["selection_samples"], len(selection))


    def test_fixed_four_hour_embargo_between_partitions(self):
        rng = np.random.default_rng(44)
        rows = []
        for i in range(300):
            x = rng.normal(size=6).astype(float)
            label = int(x[0] > 0)
            entry = (i + 1) * 3_600_000
            rows.append({
                "x": x.tolist(), "label": label,
                "net_return": .012 if label else -.009,
                "signal_id": f"gap-{i}", "entry_ts": entry,
                "closed_ts": entry + 100
            })
        report, _ = ModelTournament(6, layers=2, width=4).run(rows)
        dq = report["data_quality"]
        self.assertEqual(dq["temporal_gap_ms"], 4 * 60 * 60 * 1000)
        boundaries = dq["time_boundaries"]
        self.assertGreaterEqual(boundaries["train_to_tune_gap_ms"], 4 * 60 * 60 * 1000)
        self.assertGreaterEqual(boundaries["selection_to_test_gap_ms"], 4 * 60 * 60 * 1000)
        self.assertGreaterEqual(boundaries["calibration_to_selection_gap_ms"], 4 * 60 * 60 * 1000)
        self.assertTrue(dq["temporal_gap_checks"]["all_gaps_valid"])

    def test_feature_schema_mismatch_is_rejected(self):
        rows = [{"x": [float(i), 1.0], "label": i % 2,
                 "net_return": .01 if i % 2 else -.01,
                 "signal_id": str(i), "feature_schema_hash": "old-schema"}
                for i in range(150)]
        report, artifact = ModelTournament(2, layers=2, width=3,
                                           feature_names=["new_a", "new_b"]).run(rows)
        self.assertFalse(report["accepted"])
        self.assertEqual(report["reason"], "stale_feature_schema")
        self.assertEqual(report["data_quality"]["schema_incompatible_samples"], 150)
        self.assertEqual(artifact, {})

    def test_empty_purged_validation_partition_returns_without_crashing(self):
        rows = []
        for i in range(10):
            entry_ts = (i + 1) * 3_600_000
            # Preserve both training classes, but purge every tune sample
            # because its outcome overlaps the start of the test partition.
            closed_ts = entry_ts + (1 if i < 6 else 100000)
            rows.append({
                "x": [float(i), float(i % 2)],
                "label": i % 2,
                "net_return": .01 if i % 2 else -.008,
                "signal_id": str(i),
                "entry_ts": entry_ts,
                "closed_ts": closed_ts
            })
        report, artifact = ModelTournament(2, layers=2, width=3).run(rows)
        self.assertFalse(report["accepted"])
        self.assertEqual(report["reason"], "insufficient_purged_calibration_or_selection_partition")
        self.assertEqual(report["data_quality"]["effective_tune_samples"], 0)
        self.assertEqual(artifact, {})

    def test_small_dataset_is_not_blocked_by_arbitrary_100_sample_floor(self):
        rows = [{"x": [float(i), 1.0], "label": i % 2,
                 "net_return": .01 if i % 2 else -.008, "signal_id": str(i),
                 "entry_ts": (i+1)*3_600_000, "closed_ts": (i+1)*3_600_000+100}
                for i in range(40)]
        report, artifact = ModelTournament(2, layers=2, width=3).run(rows)
        self.assertNotEqual(report.get("reason"), "need_at_least_100_valid_closed_signals")
        self.assertEqual(report.get("reason"), "insufficient_purged_calibration_or_selection_partition")
        self.assertIsInstance(report["accepted"], bool)
        if not report["accepted"]:
            self.assertEqual(artifact, {})


    def test_unsorted_and_legacy_timestamp_rows_do_not_disable_training(self):
        rng = np.random.default_rng(91)
        rows = []
        for i in range(300):
            x = rng.normal(size=6).astype(float)
            label = int(x[0] > 0)
            entry = (i + 1) * 3_600_000
            rows.append({
                "x": x.tolist(), "label": label,
                "net_return": .012 if label else -.009,
                "signal_id": f"mixed-{i}", "entry_ts": entry,
                "closed_ts": entry + 100
            })
        # One incomplete legacy row is excluded explicitly; shuffled input order
        # must still be sorted by entry time before chronological partitioning.
        rows[17].pop("entry_ts")
        rng.shuffle(rows)
        report, _ = ModelTournament(6, layers=2, width=4).run(rows)
        dq = report["data_quality"]
        self.assertEqual(dq["missing_reliable_timestamp_samples"], 1)
        self.assertEqual(dq["chronological_order"], "entry_ts_ascending")
        self.assertEqual(dq["valid_samples"], 299)
        self.assertEqual(dq["input_samples"], 300)


    def test_historical_schema_samples_are_remapped_by_feature_id(self):
        import hashlib
        rng = np.random.default_rng(101)
        old_names = ["feature_b", "feature_a"]
        old_hash = hashlib.sha256("|".join(old_names).encode("utf-8")).hexdigest()[:20]
        rows = []
        for i in range(300):
            x = rng.normal(size=2).astype(float)
            label = int(x[1] > 0)
            entry = (i + 1) * 3_600_000
            rows.append({
                "x": x.tolist(), "label": label,
                "net_return": .012 if label else -.009,
                "signal_id": f"old-schema-{i}", "entry_ts": entry,
                "closed_ts": entry + 100, "feature_schema_hash": old_hash
            })
        report, _ = ModelTournament(
            2, layers=2, width=4, feature_names=["feature_a", "feature_b"]
        ).run(rows, feature_schemas={old_hash: old_names})
        self.assertEqual(report["data_quality"]["schema_migrated_samples"], 300)
        self.assertEqual(report["data_quality"]["schema_incompatible_samples"], 0)
        self.assertEqual(report["data_quality"]["valid_samples"], 300)



    def test_forward_test_is_a_mandatory_quality_gate(self):
        candidate={"status":"evaluated","trades":25,"average_return":0.002,"profit_factor":1.20,"auc":0.56}
        reasons,decision=_forward_acceptance_decision(candidate)
        self.assertEqual(reasons,[])
        self.assertTrue(decision["passed"])
        weak={"status":"evaluated","trades":25,"average_return":-0.001,"profit_factor":0.80,"auc":0.51}
        reasons,decision=_forward_acceptance_decision(weak)
        self.assertFalse(decision["passed"])
        self.assertEqual({x["code"] for x in reasons},{"forward_non_positive_average_return","forward_profit_factor_below_minimum","forward_auc_below_minimum"})

    def test_forward_calibration_quality_is_part_of_acceptance_gate(self):
        candidate={"status":"evaluated","trades":50,"average_return":0.003,
                   "profit_factor":1.30,"auc":0.58,"brier":0.34,
                   "expected_calibration_error":0.27}
        reasons,decision=_forward_acceptance_decision(candidate)
        codes={item["code"] for item in reasons}
        self.assertFalse(decision["passed"])
        self.assertIn("forward_brier_above_maximum",codes)
        self.assertIn("forward_ece_above_maximum",codes)

    def test_candidate_must_beat_champion_on_the_identical_forward_window(self):
        candidate={"status":"evaluated","trades":25,"average_return":0.003,"profit_factor":1.30,"auc":0.58}
        champion={"status":"evaluated","trades":22,"average_return":0.002,"profit_factor":1.25,"auc":0.57}
        reasons,decision=_forward_acceptance_decision(candidate,champion,has_champion=True)
        self.assertEqual(reasons,[])
        self.assertTrue(decision["passed"])
        weaker={"status":"evaluated","trades":25,"average_return":0.003,"profit_factor":1.10,"auc":0.58}
        reasons,decision=_forward_acceptance_decision(weaker,champion,has_champion=True)
        self.assertFalse(decision["passed"])
        self.assertIn("candidate_not_better_than_champion_forward",{x["code"] for x in reasons})

    def test_existing_champion_cannot_be_replaced_without_same_window_comparison(self):
        candidate={"status":"evaluated","trades":25,"average_return":0.003,"profit_factor":1.30,"auc":0.58}
        reasons,decision=_forward_acceptance_decision(candidate,None,has_champion=True)
        self.assertFalse(decision["passed"])
        self.assertIn("champion_forward_comparison_unavailable",{x["code"] for x in reasons})

    def test_forward_test_missing_or_too_few_trades_blocks_promotion(self):
        reasons,_=_forward_acceptance_decision({"status":"unavailable","trades":0})
        self.assertIn("forward_test_unavailable",{x["code"] for x in reasons})
        candidate={"status":"evaluated","trades":9,"average_return":0.01,"profit_factor":1.4,"auc":0.60}
        reasons,_=_forward_acceptance_decision(candidate)
        self.assertIn("forward_minimum_trades",{x["code"] for x in reasons})

if __name__ == "__main__":
    unittest.main()
