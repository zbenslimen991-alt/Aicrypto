"""Chronological GBM/NN/ensemble tournament with a strict out-of-sample acceptance gate."""
import base64
import hashlib
import pickle
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss


# Cache only the currently selected GBM payload used by live inference.
# The artifact remains the source of truth; this cache is process-local only.
_GBM_CACHE = {}


# Fixed embargo between chronological model partitions.
TEMPORAL_GAP_MS = 4 * 60 * 60 * 1000


def _reason_detail(reason):
    labels = {
        'stale_feature_schema': 'لا توجد عينات متوافقة مع مخطط الخصائص الحالي؛ العينات القديمة محفوظة تاريخياً.',
        'missing_reliable_entry_or_close_timestamps': 'تعذر إجراء تقسيم زمني موثوق لأن وقت الدخول أو الإغلاق مفقود.',
        'training_partition_needs_both_classes': 'قسم Train بعد التنقية لا يحتوي على فئتي الربح والخسارة.',
        'insufficient_purged_calibration_or_selection_partition': 'التقسيم الزمني والفواصل الوقائية تركت عينات غير كافية للمعايرة أو اختيار العتبة.',
        'no_valid_model_or_threshold_selected_on_tune': 'لم ينجح أي نموذج في اختيار عتبة صالحة على قسم Tune.',
    }
    return labels.get(reason, reason or 'سبب الرفض غير متوفر')

def _auc(y, p):
    try:
        return float(roc_auc_score(y, p)) if len(set(map(int, y))) == 2 else None
    except (ValueError, TypeError):
        return None


def _pf(returns):
    r = np.asarray(returns, dtype=float)
    gains = float(r[r > 0].sum())
    losses = float(-r[r < 0].sum())
    if losses == 0:
        # Keep reports valid JSON (allow_nan=False); 999 means no observed losses.
        return 999.0 if gains > 0 else 0.0
    return gains / losses


def _training_sample_weights(labels, net_returns):
    """Balanced, bounded importance weights; never discard losing or winning samples.

    Square-root inverse-frequency weights reduce class dominance without
    aggressively duplicating the minority class. A small capped return-magnitude
    factor gives costly outcomes more learning attention while keeping weights
    stable and normalized for both GBM and the neural network.
    """
    y = np.asarray(labels, dtype=int).reshape(-1)
    returns = np.asarray(net_returns, dtype=float).reshape(-1)
    if len(y) != len(returns) or not len(y):
        raise ValueError("training_labels_and_returns_must_have_same_nonzero_length")
    counts = np.bincount(y, minlength=2).astype(float)
    total = float(len(y))
    class_weights = np.ones(2, dtype=float)
    present = counts > 0
    class_weights[present] = np.sqrt(total / (2.0 * counts[present]))
    class_weights = np.clip(class_weights, 0.50, 2.50)
    # Both unusually large winners and losers matter; cap their extra influence.
    outcome_weights = 1.0 + 2.0 * np.minimum(np.abs(returns), 0.10)
    weights = np.clip(class_weights[y] * outcome_weights, 0.25, 4.0)
    weights = weights / max(float(weights.mean()), 1e-8)
    return weights.astype(np.float32), {
        "method": "sqrt_inverse_class_frequency_x_capped_net_return_magnitude",
        "samples": int(len(y)),
        "positive_samples": int(counts[1]),
        "negative_samples": int(counts[0]),
        "positive_share": float(counts[1] / total),
        "negative_share": float(counts[0] / total),
        "class_weights": {"negative": float(class_weights[0]), "positive": float(class_weights[1])},
        "return_weight_cap": 1.20,
        "normalized_weight_min": float(weights.min()),
        "normalized_weight_max": float(weights.max()),
        "normalized_weight_mean": float(weights.mean()),
        "all_samples_retained": True
    }


def _metrics(y, p, returns, threshold):
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=int)
    mask = p >= threshold
    selected = np.asarray(returns, dtype=float)[mask]
    calibration_error = 0.0
    for lo, hi in zip(np.linspace(0.0, 0.9, 10), np.linspace(0.1, 1.0, 10)):
        in_bin = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        if np.any(in_bin):
            calibration_error += float(in_bin.mean()) * abs(float(p[in_bin].mean()) - float(y[in_bin].mean()))
    return {
        "auc": _auc(y, p),
        "brier": float(brier_score_loss(y, np.clip(p, 1e-6, 1-1e-6))),
        "expected_calibration_error": float(calibration_error),
        "threshold": float(threshold),
        "trades": int(mask.sum()),
        "average_return": float(selected.mean()) if len(selected) else None,
        "profit_factor": _pf(selected) if len(selected) else 0.0,
        "win_rate": float((selected > 0).mean()) if len(selected) else None,
    }


def _forward_acceptance_decision(candidate, champion=None, has_champion=False):
    """Require absolute forward quality and, when present, same-window Champion superiority."""
    reasons=[]
    if not isinstance(candidate,dict) or candidate.get("status")!="evaluated":
        reasons.append({"code":"forward_test_unavailable",
                        "message":"اختبار Forward Test المستقل غير متاح؛ لا يمكن اعتماد المرشح بدونه."})
        return reasons,{"available":False,"passed":False,"comparison":"unavailable"}
    trades=int(candidate.get("trades") or 0)
    average=candidate.get("average_return")
    pf=float(candidate.get("profit_factor") or 0.0)
    auc=candidate.get("auc")
    if trades<10:
        reasons.append({"code":"forward_minimum_trades",
                        "message":f"Forward Test يحتوي على {trades} صفقة مختارة فقط؛ الحد الأدنى 10."})
    if average is None or float(average)<=0:
        reasons.append({"code":"forward_non_positive_average_return",
                        "message":f"متوسط العائد الصافي في Forward Test يجب أن يكون موجباً؛ الحالي: {average}."})
    if pf<=1.05:
        reasons.append({"code":"forward_profit_factor_below_minimum",
                        "message":f"Profit Factor في Forward Test يجب أن يتجاوز 1.05؛ الحالي: {pf:.4f}."})
    if auc is None or float(auc)<=0.52:
        reasons.append({"code":"forward_auc_below_minimum",
                        "message":f"AUC في Forward Test يجب أن يتجاوز 0.52؛ الحالي: {auc}."})
    brier=candidate.get("brier")
    ece=candidate.get("expected_calibration_error")
    if brier is not None and float(brier)>0.30:
        reasons.append({"code":"forward_brier_above_maximum",
                        "message":f"Forward Brier must be <= 0.30; current: {float(brier):.4f}."})
    if ece is not None and float(ece)>0.20:
        reasons.append({"code":"forward_ece_above_maximum",
                        "message":f"Forward ECE must be <= 0.20; current: {float(ece):.4f}."})
    comparison={"available":not has_champion,"passed":not has_champion,
                "evaluation":"same_independent_forward_window",
                "candidate":candidate,"champion":None}
    if has_champion:
        if not isinstance(champion,dict):
            reasons.append({"code":"champion_forward_comparison_unavailable",
                            "message":"تعذر تشغيل Champion الحالي على نافذة Forward Test نفسها؛ تم منع الاستبدال."})
            comparison.update({"available":False,"passed":False,"reason":"incumbent_forward_inference_failed"})
        else:
            comparison["champion"]=champion
            required=("average_return","profit_factor","auc")
            missing=[key for key in required if candidate.get(key) is None or champion.get(key) is None]
            if missing:
                reasons.append({"code":"champion_forward_metrics_incomplete",
                                "message":"المقارنة العادلة على Forward Test غير مكتملة؛ مقاييس مفقودة: "+", ".join(missing)+"."})
                comparison.update({"available":False,"passed":False,"missing_metrics":missing})
            else:
                better=(float(candidate["average_return"])>float(champion["average_return"])
                        and float(candidate["profit_factor"])>=float(champion["profit_factor"])
                        and float(candidate["auc"])>=float(champion["auc"]))
                comparison.update({"available":True,"passed":bool(better),
                    "candidate_better_net_return":float(candidate["average_return"])>float(champion["average_return"]),
                    "candidate_not_worse_profit_factor":float(candidate["profit_factor"])>=float(champion["profit_factor"]),
                    "candidate_not_worse_auc":float(candidate["auc"])>=float(champion["auc"])})
                if not better:
                    reasons.append({"code":"candidate_not_better_than_champion_forward",
                        "message":("المرشح لم يتفوق على Champion في نافذة Forward Test نفسها. "
                                   f"العائد: {candidate['average_return']:.6f} مقابل {champion['average_return']:.6f}؛ "
                                   f"PF: {candidate['profit_factor']:.4f} مقابل {champion['profit_factor']:.4f}؛ "
                                   f"AUC: {candidate['auc']:.4f} مقابل {champion['auc']:.4f}.")})
    passed=not reasons
    comparison["passed"]=bool(passed)
    return reasons,comparison

def _calibration_ece(labels, probabilities):
    labels=np.asarray(labels,dtype=int);probabilities=np.asarray(probabilities,dtype=float)
    if not len(labels):return None
    error=0.0;edges=np.linspace(0.0,1.0,11)
    for i in range(10):
        mask=(probabilities>=edges[i]) & (probabilities<edges[i+1] if i<9 else probabilities<=1.0)
        if np.any(mask):error+=float(mask.mean())*abs(float(probabilities[mask].mean())-float(labels[mask].mean()))
    return float(error)


def _platt_calibrate(raw_calibration, labels, raw_evaluation, raw_test):
    """Adopt Platt scaling only when leave-one-out validation improves reliability."""
    raw_calibration=np.asarray(raw_calibration,dtype=float).reshape(-1)
    labels=np.asarray(labels,dtype=int);raw_evaluation=np.asarray(raw_evaluation,dtype=float);raw_test=np.asarray(raw_test,dtype=float)
    identity={"method":"identity","status":"insufficient_calibration_data","calibration_samples":int(len(labels))}
    if len(labels)<20 or len(np.unique(labels))<2:return raw_evaluation,raw_test,identity
    full=LogisticRegression(C=0.25,solver="lbfgs",random_state=17,max_iter=500)
    full.fit(raw_calibration.reshape(-1,1),labels)
    coefficient=float(full.coef_[0][0]);intercept=float(full.intercept_[0])
    if not np.isfinite(coefficient) or not np.isfinite(intercept) or coefficient<=0.0:
        return raw_evaluation,raw_test,{**identity,"status":"non_monotonic_calibration_fallback",
            "rejected_method":"platt_logistic","coefficient":coefficient if np.isfinite(coefficient) else None,
            "intercept":intercept if np.isfinite(intercept) else None}
    cv_predictions=[];cv_labels=[]
    try:
        for i in range(len(labels)):
            keep=np.ones(len(labels),dtype=bool);keep[i]=False
            if len(np.unique(labels[keep]))<2:raise ValueError("single_class_calibration_fold")
            fold=LogisticRegression(C=0.25,solver="lbfgs",random_state=17,max_iter=500)
            fold.fit(raw_calibration[keep].reshape(-1,1),labels[keep])
            slope=float(fold.coef_[0][0])
            if not np.isfinite(slope) or slope<=0.0:raise ValueError("non_monotonic_calibration_fold")
            cv_predictions.append(float(fold.predict_proba(raw_calibration[i:i+1].reshape(-1,1))[0,1]))
            cv_labels.append(int(labels[i]))
    except (ValueError,FloatingPointError):
        return raw_evaluation,raw_test,{**identity,"status":"identity_cross_validation_unstable",
            "rejected_method":"platt_logistic","coefficient":coefficient,"intercept":intercept}
    cv_predictions=np.asarray(cv_predictions,dtype=float);cv_labels=np.asarray(cv_labels,dtype=int)
    raw_brier=float(brier_score_loss(cv_labels,np.clip(raw_calibration,1e-6,1-1e-6)))
    calibrated_brier=float(brier_score_loss(cv_labels,np.clip(cv_predictions,1e-6,1-1e-6)))
    raw_ece=_calibration_ece(cv_labels,raw_calibration);calibrated_ece=_calibration_ece(cv_labels,cv_predictions)
    if (not np.isfinite(calibrated_brier) or calibrated_brier>=raw_brier-1e-5
            or calibrated_ece>raw_ece+0.025):
        return raw_evaluation,raw_test,{**identity,"status":"identity_no_out_of_fold_improvement",
            "rejected_method":"platt_logistic","coefficient":coefficient,"intercept":intercept,
            "validation_method":"leave_one_out","raw_brier":raw_brier,"calibrated_brier":calibrated_brier,
            "raw_ece":raw_ece,"calibrated_ece":calibrated_ece}
    return full.predict_proba(raw_evaluation.reshape(-1,1))[:,1],full.predict_proba(raw_test.reshape(-1,1))[:,1],{
        "method":"platt_logistic","status":"fitted","coefficient":coefficient,"intercept":intercept,
        "calibration_samples":int(len(labels)),"validation_method":"leave_one_out",
        "raw_brier":raw_brier,"calibrated_brier":calibrated_brier,"raw_ece":raw_ece,"calibrated_ece":calibrated_ece}


def _apply_calibration(probability, calibration):
    values = np.asarray(probability, dtype=float)
    if not calibration or calibration.get("method") != "platt_logistic":
        return values
    logits = np.clip(float(calibration["coefficient"]) * values
                     + float(calibration["intercept"]), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-logits))

def _threshold_candidates(probabilities):
    """Build a score-relative threshold grid; do not assume scores are 0.40-0.80."""
    p = np.asarray(probabilities, dtype=float).reshape(-1)
    p = p[np.isfinite(p)]
    if not len(p):
        return []
    # Quantiles cover broad-to-selective signal counts while remaining inside
    # the actual score range produced by this model and calibration pipeline.
    values = np.quantile(p, np.linspace(0.0, 0.80, 17))
    return sorted({float(value) for value in values})


def _best_threshold(y, p, returns):
    best = None
    for threshold in _threshold_candidates(p):
        m = _metrics(y, p, returns, threshold)
        # Keep the minimum sample floor; final acceptance is still decided on
        # the untouched Test partition with the strict 10-trade quality gates.
        if m["trades"] < max(5, int(len(y) * .05)):
            continue
        # Prefer thresholds whose expectancy remains positive after a
        # conservative sampling-error haircut; this reduces noisy, tiny-cohort
        # winners being selected on Tune.
        selected = np.asarray(returns, dtype=float)[np.asarray(p, dtype=float) >= threshold]
        mean_return = float(selected.mean()) if len(selected) else -1.0
        standard_error = (float(selected.std(ddof=1)) / np.sqrt(len(selected))
                          if len(selected) > 1 else 1.0)
        lower_confidence_expectancy = mean_return - 0.50 * standard_error
        score = (
            lower_confidence_expectancy,
            mean_return,
            min(float(m["profit_factor"]), 3.0),
            -float(m["brier"]),
            -float(m["expected_calibration_error"]),
        )
        if best is None or score > best[0]:
            best = (score, threshold, m)
    return best[1] if best else None

def _threshold_diagnostics(y, p, returns):
    """Explain score-relative selection thresholds without changing selection rules."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    returns = np.asarray(returns, dtype=float)
    minimum_trades = max(5, int(len(y) * .05))
    rows = []
    for threshold in _threshold_candidates(p):
        metrics = _metrics(y, p, returns, threshold)
        eligible = metrics["trades"] >= minimum_trades
        rows.append({
            "threshold": round(float(threshold), 3),
            "selected_trades": metrics["trades"],
            "minimum_required_trades": minimum_trades,
            "average_return": metrics["average_return"],
            "profit_factor": metrics["profit_factor"],
            "win_rate": metrics["win_rate"],
            "eligible": bool(eligible),
            "reason": None if eligible else "selected_trades_below_minimum"
        })
    return {
        "selection_samples": int(len(y)),
        "minimum_required_trades": int(minimum_trades),
        "probability_min": float(np.min(p)) if len(p) else None,
        "probability_max": float(np.max(p)) if len(p) else None,
        "probability_mean": float(np.mean(p)) if len(p) else None,
        "eligible_thresholds": int(sum(row["eligible"] for row in rows)),
        "thresholds": rows
    }


def _split_calibration_selection(tune_rows, min_calibration=20, min_selection=5, gap_ms=0):
    """Find a chronological calibration/selection boundary after purging overlaps.

    Calibration is always older than selection, and every calibration outcome
    must be known before the first selection entry. The untouched test partition
    is not involved in this search.
    """
    rows = list(tune_rows or [])
    candidates = []
    for split in range(1, len(rows)):
        calibration_raw = rows[:split]
        selection = rows[split:]
        if len(selection) < min_selection:
            continue
        selection_start = min(row[3] for row in selection)
        calibration_indices = [
            i for i, row in enumerate(calibration_raw)
            if (row[4] <= selection_start - int(gap_ms) if gap_ms else row[4] < selection_start)
        ]
        calibration = [calibration_raw[i] for i in calibration_indices]
        if len(calibration) < min_calibration:
            continue
        if len({row[1] for row in calibration}) < 2:
            continue
        # Calibration only needs a stable minimum sample set. Once that is
        # satisfied, preserve as much later Tune data as possible for threshold
        # selection instead of balancing two minimums and shrinking selection.
        candidates.append((len(selection), len(calibration), -split,
                           calibration_raw, calibration, selection,
                           calibration_indices))
    if not candidates:
        return [], [], [], [], {
            "split_index": None, "candidate_boundaries_checked": max(0, len(rows) - 1),
            "failure": "no_chronological_boundary_with_minimum_samples"
        }
    _, _, negative_split, calibration_raw, calibration, selection, indices = max(
        candidates, key=lambda item: (item[0], item[1], item[2])
    )
    split = -negative_split
    return calibration_raw, calibration, selection, indices, {
        "split_index": int(split),
        "candidate_boundaries_checked": max(0, len(rows) - 1),
        "calibration_raw_samples": len(calibration_raw),
        "calibration_samples": len(calibration),
        "purged_calibration_samples": len(calibration_raw) - len(calibration),
        "selection_samples": len(selection),
        "calibration_end_close": max((row[4] for row in calibration), default=None),
        "selection_start": min((row[3] for row in selection), default=None),
        "selection_end_close": max((row[4] for row in selection), default=None)
    }


def _split_forward_test(test_rows, gap_ms=TEMPORAL_GAP_MS, min_each=10):
    """Reserve a later disjoint holdout used only for final independent acceptance."""
    rows=list(test_rows or [])
    if len(rows)<2*int(min_each):
        return rows,[],{"status":"insufficient_test_rows","acceptance_samples":len(rows),"forward_samples":0,"used_for_acceptance":True}
    choices=[]
    for split in range(int(min_each),len(rows)-int(min_each)+1):
        forward=rows[split:];start=min(row[3] for row in forward)
        acceptance=[row for row in rows[:split] if row[4]<=start-int(gap_ms)]
        if len(acceptance)>=int(min_each):
            choices.append((min(len(acceptance),len(forward)),-abs(len(acceptance)-len(forward)),acceptance,forward,split))
    if not choices:
        return rows,[],{"status":"insufficient_after_embargo","acceptance_samples":len(rows),"forward_samples":0,"used_for_acceptance":True}
    _,_,acceptance,forward,split=max(choices,key=lambda x:(x[0],x[1]))
    gap=min(row[3] for row in forward)-max(row[4] for row in acceptance)
    return acceptance,forward,{"status":"available","acceptance_samples":len(acceptance),"forward_samples":len(forward),
        "purged_between_cohorts":split-len(acceptance),"embargo_ms":int(gap),"required_embargo_ms":int(gap_ms),
        "used_for_acceptance":True,"chronological":True}


class ModelTournament:
    """Fit on oldest data, select on tune, report once on untouched newest test."""
    def __init__(self, input_size, layers=50, width=16, learning_rate=.0002, feature_names=None):
        self.input_size = int(input_size)
        self.feature_names = list(feature_names or [])
        self.layers = int(layers)
        self.width = int(width)
        self.learning_rate = float(learning_rate)

    def run(self, samples, previous=None, feature_schemas=None):
        from .model import DeepSignalModel
        model_config = {
            "input_features": self.input_size,
            "feature_schema_hash": (hashlib.sha256("|".join(self.feature_names).encode("utf-8")).hexdigest()[:20] if self.feature_names else None),
            "validation": "chronological_60_20_20",
            "split": {"train": 0.60, "tune": 0.20, "test": 0.20},
            "temporal_gap_ms": TEMPORAL_GAP_MS,
            "temporal_gap_hours": 4,
            "gbm": {
                "algorithm": "HistGradientBoostingClassifier",
                "max_iter": 120, "learning_rate": 0.06,
                "max_leaf_nodes": 15, "max_bins": 63,
                "l2_regularization": 2.0, "early_stopping": False
            },
            "nn": {
                "algorithm": "DeepSignalModel MLP",
                "layers": self.layers, "width": self.width,
                "learning_rate": self.learning_rate, "epochs": 2,
                "training_data": "all_valid_closed_signals",
                "class_imbalance": "sqrt_inverse_frequency",
                "profit_awareness": "bounded_net_return_magnitude_weight",
                "sample_weight_cap": 4.0
            }
        }
        # A split must be ordered by ENTRY time, not close time. Sorting by close
        # time can interleave long-lived signals from both sides of a boundary and
        # purge nearly the entire older partition. Keep all valid, schema-compatible
        # closed samples; exclude only records whose timestamps cannot support a
        # leakage-safe chronological split, and report that exclusion explicitly.
        all_source_rows = list(samples or [])
        expected_schema_hash = (hashlib.sha256("|".join(self.feature_names).encode("utf-8")).hexdigest()[:20]
                                if self.feature_names else None)
        schema_registry = feature_schemas if isinstance(feature_schemas, dict) else {}
        source_rows = []
        incompatible_schema_samples = 0
        schema_migrated_samples = 0
        for original in all_source_rows:
            if not isinstance(original, dict):
                continue
            if expected_schema_hash is None or original.get("feature_schema_hash") == expected_schema_hash:
                source_rows.append(original)
                continue
            old_names = schema_registry.get(str(original.get("feature_schema_hash") or ""))
            try:
                old_vector = np.asarray(original["x"], dtype=np.float32).reshape(-1)
                old_names = list(old_names) if isinstance(old_names, (list, tuple)) else []
                if (not self.feature_names or len(old_names) != len(old_vector)
                        or not old_names):
                    raise ValueError("missing_feature_schema_manifest")
                old_index = {str(name): index for index, name in enumerate(old_names)}
                overlap = sum(1 for name in self.feature_names if str(name) in old_index)
                coverage = overlap / max(1, len(self.feature_names))
                if coverage < 0.80:
                    raise ValueError("insufficient_feature_schema_overlap")
                migrated_vector = np.asarray([
                    old_vector[old_index[str(name)]] if str(name) in old_index else 0.0
                    for name in self.feature_names
                ], dtype=np.float32)
                # Reconstruct timeframe context for legacy samples from persisted metadata.
                known_timeframes=("5m","15m","1H","4H","1D")
                sample_timeframe=str(original.get("timeframe") or "")
                for feature_index,feature_name in enumerate(self.feature_names):
                    prefix="market_context_timeframe_"
                    if feature_name.startswith(prefix):
                        migrated_vector[feature_index]=float(
                            sample_timeframe==feature_name[len(prefix):]
                            and sample_timeframe in known_timeframes
                        )
                migrated = dict(original)
                migrated["x"] = migrated_vector.tolist()
                migrated["feature_schema_hash"] = expected_schema_hash
                source_rows.append(migrated)
                schema_migrated_samples += 1
            except (KeyError, TypeError, ValueError, OverflowError):
                incompatible_schema_samples += 1
        def _valid_ts(value):
            try:
                return int(value) > 0
            except (TypeError, ValueError, OverflowError):
                return False
        timestamped_rows = [
            row for row in source_rows
            if _valid_ts(row.get("entry_ts")) and _valid_ts(row.get("closed_ts"))
        ]
        missing_timestamp_samples = len(source_rows) - len(timestamped_rows)
        source_rows = timestamped_rows
        has_timestamps = bool(source_rows)
        has_entry_timestamps = bool(source_rows)
        if has_entry_timestamps:
            model_config["validation"] = "purged_chronological_60_20_20"
            source_rows.sort(key=lambda row: (int(row["entry_ts"]), int(row["closed_ts"]),
                                              str(row.get("signal_id", ""))))
        seen_ids = set()
        duplicate_ids = 0
        clean = []
        clean_market_rows = []
        invalid_reasons = {"feature_length": 0, "non_finite_features": 0,
                           "invalid_label": 0, "invalid_return": 0,
                           "invalid_time_interval": 0, "malformed_row": 0}
        for row in source_rows:
            sid = row.get("signal_id") if isinstance(row, dict) else None
            if sid is not None:
                if sid in seen_ids:
                    duplicate_ids += 1
                    continue
                seen_ids.add(sid)
            try:
                x = np.asarray(row["x"], dtype=np.float32).reshape(-1)
                y = int(row["label"])
                ret = float(row["net_return"])
                if len(x) != self.input_size:
                    invalid_reasons["feature_length"] += 1
                    continue
                if not np.isfinite(x).all():
                    invalid_reasons["non_finite_features"] += 1
                    continue
                if y not in (0, 1):
                    invalid_reasons["invalid_label"] += 1
                    continue
                if not np.isfinite(ret):
                    invalid_reasons["invalid_return"] += 1
                    continue
                entry_ts = int(row.get("entry_ts") or 0) if has_entry_timestamps else 0
                closed_ts = int(row.get("closed_ts") or 0) if has_entry_timestamps else 0
                if has_entry_timestamps and closed_ts <= entry_ts:
                    invalid_reasons["invalid_time_interval"] += 1
                    continue
                clean.append((x, y, ret, entry_ts, closed_ts))
                clean_market_rows.append(row)
            except (KeyError, TypeError, ValueError, OverflowError):
                invalid_reasons["malformed_row"] += 1
                continue
        n = len(clean)
        sample_ids = [str(row.get("signal_id", "")) for row in source_rows if isinstance(row, dict)]
        schema_hashes = sorted({str(row.get("feature_schema_hash")) for row in all_source_rows
                                if isinstance(row, dict) and row.get("feature_schema_hash")})
        dataset_fingerprint = hashlib.sha256(("|".join(sample_ids) + ":" + "|".join(schema_hashes)).encode("utf-8")).hexdigest()[:20]
        symbol_counts={}
        timeframe_counts={}
        symbol_timeframe_counts={}
        for market_row in clean_market_rows:
            symbol=str(market_row.get("symbol") or "")
            timeframe=str(market_row.get("timeframe") or "")
            if symbol:
                symbol_counts[symbol]=symbol_counts.get(symbol,0)+1
            if timeframe:
                timeframe_counts[timeframe]=timeframe_counts.get(timeframe,0)+1
            if symbol and timeframe:
                key=symbol+"|"+timeframe
                symbol_timeframe_counts[key]=symbol_timeframe_counts.get(key,0)+1
        market_generalization={
            "mode":"one_global_champion_for_all_spot_assets",
            "symbol_identity_features":False,
            "timeframe_context_features":[name for name in self.feature_names
                if name.startswith("market_context_timeframe_")],
            "distinct_symbols":len(symbol_counts),
            "distinct_timeframes":len(timeframe_counts),
            "symbol_timeframe_groups":len(symbol_timeframe_counts),
            "samples_by_timeframe":dict(sorted(timeframe_counts.items())),
            "top_symbols_by_samples":sorted(
                [{"symbol":key,"samples":value} for key,value in symbol_counts.items()],
                key=lambda item:(-item["samples"],item["symbol"])
            )[:20],
            "minimum_samples_per_symbol":min(symbol_counts.values()) if symbol_counts else 0,
            "maximum_symbol_sample_share":(
                max(symbol_counts.values())/max(1,sum(symbol_counts.values()))
                if symbol_counts else 0.0
            ),
            "historical_rows_with_market_metadata":sum(
                1 for row in clean_market_rows if row.get("symbol") and row.get("timeframe")
            )
        }
        data_quality = {"input_samples": len(all_source_rows),
                        "schema_compatible_samples": len(source_rows),
                        "schema_incompatible_samples": incompatible_schema_samples,
                        "schema_migrated_samples": schema_migrated_samples,
                        "valid_samples": n,
                        "market_generalization":market_generalization,
                        "duplicate_signal_ids": duplicate_ids,
                        "invalid_samples_by_reason": invalid_reasons,
                        "chronological_order": "entry_ts_ascending" if has_entry_timestamps else "unavailable",
                        "missing_reliable_timestamp_samples": missing_timestamp_samples,
                        "dataset_fingerprint": dataset_fingerprint,
                        "feature_schema_hashes": schema_hashes,
                        "expected_feature_schema_hash": expected_schema_hash,
                        "purging": "entry_ts_to_previous_closed_ts_four_hour_embargo" if has_entry_timestamps else "unavailable_legacy_timestamps",
                        "purged_train_samples": 0, "purged_tune_samples": 0,
                        "purged_calibration_samples": 0, "calibration_samples": 0,
                        "temporal_gap_ms": TEMPORAL_GAP_MS,
                        "selection_samples": 0, "time_boundaries": {}}
        if expected_schema_hash is not None and not source_rows and incompatible_schema_samples:
            return {"accepted": False, "reason": "stale_feature_schema", "reason_detail": _reason_detail("stale_feature_schema"),
                    "samples": n, "data_quality": data_quality, "model_config": model_config}, previous or {}

        if not has_entry_timestamps:
            return {"accepted":False,"reason":"missing_reliable_entry_or_close_timestamps","reason_detail":_reason_detail("missing_reliable_entry_or_close_timestamps"),"samples":n,"data_quality":data_quality,"model_config":model_config},previous or {}

        # Chronological 60/20/20. Purge any trade whose outcome was not known
        # before the next partition's first entry, preventing overlapping-label leakage.
        a, b = int(n * .60), int(n * .80)
        train_raw, tune_raw, test = clean[:a], clean[a:b], clean[b:]
        train,tune=train_raw,tune_raw
        calibration,selection,calibration_indices=[],[],[]
        if tune_raw and test:
            tune_start=min(r[3] for r in tune_raw);test_start=min(r[3] for r in test)
            train=[r for r in train_raw if r[4] <= tune_start - TEMPORAL_GAP_MS];tune=[r for r in tune_raw if r[4] <= test_start - TEMPORAL_GAP_MS]
            data_quality["purged_train_samples"]=len(train_raw)-len(train);data_quality["purged_tune_samples"]=len(tune_raw)-len(tune)
            calibration_raw,calibration,selection,calibration_indices,tune_split_report = _split_calibration_selection(tune, gap_ms=TEMPORAL_GAP_MS)
            data_quality["tune_calibration_selection_split"] = tune_split_report
            data_quality["purged_calibration_samples"] = len(calibration_raw) - len(calibration)
            data_quality["calibration_samples"] = len(calibration)
            data_quality["selection_samples"] = len(selection)
            data_quality["time_boundaries"] = {
                "train_start": min((r[3] for r in train), default=None),
                "train_end_close": max((r[4] for r in train), default=None),
                "train_to_tune_gap_ms": (min(r[3] for r in tune) - max(r[4] for r in train)) if train and tune else None,
                "tune_start": min((r[3] for r in tune), default=None),
                "calibration_end_close": max((r[4] for r in calibration), default=None),
                "calibration_to_selection_gap_ms": (min((r[3] for r in selection), default=0) - max((r[4] for r in calibration), default=0)) if calibration and selection else None,
                "selection_start": min((r[3] for r in selection), default=None),
                "selection_end_close": max((r[4] for r in selection), default=None),
                "selection_to_test_gap_ms": (min(r[3] for r in test) - max(r[4] for r in selection)) if selection and test else None,
                "test_start": min((r[3] for r in test), default=None),
                "test_end_close": max((r[4] for r in test), default=None)
            }
        # Verify the embargo using the true event boundary: the next partition's
        # earliest ENTRY must be at least four hours after the previous partition's
        # latest CLOSED outcome. Never compare close-to-close timestamps here.
        boundaries = data_quality.get("time_boundaries", {})
        checked_gaps = {
            "train_to_tune": boundaries.get("train_to_tune_gap_ms"),
            "calibration_to_selection": boundaries.get("calibration_to_selection_gap_ms"),
            "selection_to_test": boundaries.get("selection_to_test_gap_ms"),
        }
        invalid_gaps = {
            name: value for name, value in checked_gaps.items()
            if value is not None and int(value) < TEMPORAL_GAP_MS
        }
        gaps_complete = all(value is not None for value in checked_gaps.values())
        data_quality["temporal_gap_checks"] = {
            "required_gap_ms": TEMPORAL_GAP_MS,
            "gaps_ms": checked_gaps,
            "all_gaps_valid": bool(gaps_complete and not invalid_gaps),
            "invalid_gaps": invalid_gaps,
            "boundary_definition": "next_partition_min_entry_ts_minus_previous_partition_max_closed_ts"
        }
        data_quality["effective_train_samples"]=len(train);data_quality["effective_tune_samples"]=len(tune);data_quality["effective_test_samples"]=len(test)
        if gaps_complete and invalid_gaps:
            return {"accepted": False, "reason": "temporal_embargo_violation",
                    "reason_detail": "تم إيقاف المرشح لأن فاصل الأربع ساعات غير متحقق: " + str(invalid_gaps),
                    "samples": n, "data_quality": data_quality,
                    "model_config": model_config}, previous or {}
        if len(train) < 2 or len(set(x[1] for x in train)) < 2:
            return {"accepted": False, "reason": "training_partition_needs_both_classes", "reason_detail": _reason_detail("training_partition_needs_both_classes"),
                    "samples": n, "data_quality": data_quality, "model_config": model_config}, previous or {}
        # A candidate cannot be calibrated or validated when chronological
        # splitting/purging leaves either holdout partition empty. Keep the
        # previous Champion and let the baseline signal engine continue.
        if not tune or not test or len(calibration) < 20 or len(selection) < 5 or len(set(r[1] for r in calibration)) < 2:
            split_info = data_quality.get("tune_calibration_selection_split", {})
            detail = (
                "بعد التنقية الزمنية: Tune=%d، Calibration=%d (المطلوب 20 مع الفئتين)، "
                "Selection=%d (المطلوب 5)، Test=%d. لم يتم تخفيف منع التسرب."
                % (len(tune), len(calibration), len(selection), len(test))
            )
            return {"accepted": False,
                    "reason": "insufficient_purged_calibration_or_selection_partition",
                    "reason_detail": detail,
                    "samples": n, "data_quality": data_quality,
                    "model_config": model_config}, previous or {}
        test_gate,forward_rows,forward_split_report=_split_forward_test(test,gap_ms=TEMPORAL_GAP_MS,min_each=10)
        Xtr=np.stack([x[0] for x in train]);ytr=np.asarray([x[1] for x in train])
        Xtu=np.stack([x[0] for x in tune]);ytu=np.asarray([x[1] for x in tune])
        Xte=np.stack([x[0] for x in test_gate]);yte=np.asarray([x[1] for x in test_gate])
        rte=np.asarray([x[2] for x in test_gate])
        Xforward=np.stack([x[0] for x in forward_rows]) if forward_rows else np.empty((0,self.input_size))
        yforward=np.asarray([x[1] for x in forward_rows],dtype=int)
        rforward=np.asarray([x[2] for x in forward_rows],dtype=float)

        gbm = HistGradientBoostingClassifier(
            max_iter=120, learning_rate=.06, max_leaf_nodes=15,
            min_samples_leaf=max(10, min(30, len(train)//30)),
            l2_regularization=2.0, max_bins=63, early_stopping=False,
            random_state=17
        )
        training_weights, training_weight_report = _training_sample_weights(
            ytr, np.asarray([row[2] for row in train], dtype=float))
        gbm.fit(Xtr, ytr, sample_weight=training_weights)
        pg_tu = gbm.predict_proba(Xtu)[:, 1]
        pg_te = gbm.predict_proba(Xte)[:, 1]
        pg_forward=gbm.predict_proba(Xforward)[:,1] if len(Xforward) else np.asarray([],dtype=float)

        nn = DeepSignalModel(self.input_size, self.layers, self.width,
                             learning_rate=self.learning_rate)
        weight_mutation={"applied":False,"scale":0.01,"source":"no_compatible_champion_checkpoint"}
        parent_state=(previous or {}).get("nn_state") if isinstance(previous,dict) else None
        if isinstance(parent_state,dict):
            mutation_seed=int(hashlib.sha256((str(expected_schema_hash)+"|"+str(n)+"|"+
                str(self.layers)+"|"+str(self.width)).encode("utf-8")).hexdigest()[:8],16)
            inherited=nn.mutate_from_state_dict(parent_state,noise_scale=0.01,seed=mutation_seed)
            weight_mutation={"applied":bool(inherited),"scale":0.01,
                "source":"champion_nn_state" if inherited else "incompatible_checkpoint",
                "seed":mutation_seed}
        model_config["nn"]["weight_mutation"]=weight_mutation
        nn.train_closed_samples([{"x": x.tolist(), "label": int(y)}
                                 for x, y, _, _, _ in train],
                                epochs=2, sample_weights=training_weights)
        pn_tu = np.asarray([nn.predict(x) for x in Xtu])
        pn_te = np.asarray([nn.predict(x) for x in Xte])
        pn_forward=np.asarray([nn.predict(x) for x in Xforward]) if len(Xforward) else np.asarray([],dtype=float)

        candidates = {"gbm": (pg_tu, pg_te), "nn": (pn_tu, pn_te)}
        calibration_y=np.asarray([r[1] for r in calibration],dtype=int)
        selection_y=np.asarray([r[1] for r in selection],dtype=int)
        selection_returns=np.asarray([r[2] for r in selection],dtype=float)
        best_name, best_threshold, best_score = None, .5, None
        best_tune_metrics = None
        best_ensemble_weight = 0.0
        best_calibration = {"method": "identity", "status": "insufficient_calibration_data"}
        best_test_prediction=None;best_forward_prediction=None;candidate_diagnostics=[]
        def evaluate_candidate(raw_tune,raw_test):
            calibrated_tune,calibrated_test,calibration_report=_platt_calibrate(
                raw_tune[calibration_indices],calibration_y,raw_tune[len(calibration_raw):],raw_test)
            threshold_report=_threshold_diagnostics(selection_y,calibrated_tune,selection_returns)
            threshold=_best_threshold(selection_y,calibrated_tune,selection_returns)
            if threshold is None:return None,None,calibrated_test,calibration_report,threshold_report
            return threshold,_metrics(selection_y,calibrated_tune,selection_returns,threshold),calibrated_test,calibration_report,threshold_report
        def candidate_rank(metrics):
            # Net return and PF remain primary; AUC is a tie-breaker, not a return sacrifice.
            return (float(metrics["average_return"] if metrics["average_return"] is not None else -1e9),
                    float(metrics["profit_factor"] or 0.0),
                    float(metrics["auc"] if metrics["auc"] is not None else -1.0),
                    -float(metrics["brier"] if metrics["brier"] is not None else 1e9))

        for name, (raw_tune, raw_test) in candidates.items():
            threshold, metrics, calibrated_test, calibration, threshold_report = evaluate_candidate(raw_tune, raw_test)
            candidate_diagnostics.append({"model": name, "calibration": calibration,
                                          "threshold_selection": threshold_report,
                                          "selected_threshold": threshold,
                                          "selected_metrics": metrics})
            if metrics is None: continue
            score=candidate_rank(metrics)
            if metrics["trades"]>=5 and (best_score is None or score>best_score):
                best_name,best_threshold,best_score=name,threshold,score
                best_tune_metrics,best_calibration=metrics,calibration
                best_test_prediction=calibrated_test
                best_forward_prediction=_apply_calibration(pg_forward if name=="gbm" else pn_forward,calibration)
                best_ensemble_weight=1.0 if name=="gbm" else 0.0

        # Blend weights are also selected on the second, non-calibration tune slice.
        for weight in (0.25, 0.50, 0.75):
            raw_tune = weight * pg_tu + (1-weight) * pn_tu
            raw_test = weight * pg_te + (1-weight) * pn_te
            threshold, metrics, calibrated_test, calibration, threshold_report = evaluate_candidate(raw_tune, raw_test)
            candidate_diagnostics.append({"model": "ens", "gbm_weight": weight,
                                          "calibration": calibration,
                                          "threshold_selection": threshold_report,
                                          "selected_threshold": threshold,
                                          "selected_metrics": metrics})
            if metrics is None: continue
            score=candidate_rank(metrics)
            if metrics["trades"]>=5 and (best_score is None or score>best_score):
                best_name,best_threshold,best_score="ens",threshold,score
                best_tune_metrics,best_calibration=metrics,calibration
                best_test_prediction=calibrated_test
                best_forward_prediction=_apply_calibration(weight*pg_forward+(1-weight)*pn_forward,calibration)
                best_ensemble_weight=weight

        if best_name is None or best_test_prediction is None:
            eligible = [{"model": row["model"], "gbm_weight": row.get("gbm_weight"),
                         "eligible_thresholds": row["threshold_selection"]["eligible_thresholds"],
                         "minimum_required_trades": row["threshold_selection"]["minimum_required_trades"],
                         "max_selected_trades": max((t["selected_trades"] for t in row["threshold_selection"]["thresholds"]), default=0),
                         "probability_min": row["threshold_selection"]["probability_min"],
                         "probability_max": row["threshold_selection"]["probability_max"]}
                        for row in candidate_diagnostics]
            threshold_log = []
            for row in candidate_diagnostics:
                compact = [
                    "%s:%d/%d avg=%s PF=%s" % (
                        item["threshold"], item["selected_trades"],
                        item["minimum_required_trades"],
                        ("%.5f" % item["average_return"]) if item["average_return"] is not None else "n/a",
                        ("%.3f" % item["profit_factor"]) if item["profit_factor"] is not None else "n/a"
                    )
                    for item in row["threshold_selection"]["thresholds"]
                ]
                threshold_log.append(row["model"] + (
                    ("@" + str(row["gbm_weight"])) if row.get("gbm_weight") is not None else ""
                ) + "[" + ";".join(compact) + "]")
            detail = (_reason_detail("no_valid_model_or_threshold_selected_on_tune")
                      + " تفاصيل العتبات (المختار/الحد الأدنى، متوسط العائد، PF): "
                      + " || ".join(threshold_log))
            return {"accepted":False,"reason":"no_valid_model_or_threshold_selected_on_tune",
                    "reason_detail":detail,"candidate_diagnostics":candidate_diagnostics,
                    "samples":n,"data_quality":data_quality,"model_config":model_config},previous or {}
        test_pred=np.asarray(best_test_prediction,dtype=float)
        test_metrics=_metrics(yte,test_pred,rte,best_threshold)
        if len(forward_rows) and best_forward_prediction is not None:
            forward_test_metrics=_metrics(yforward,np.asarray(best_forward_prediction,dtype=float),rforward,best_threshold)
            forward_test_metrics.update({"status":"evaluated","used_for_acceptance":True,
                "used_for_threshold_selection":False,"model":best_name})
        else:
            forward_test_metrics={"status":forward_split_report.get("status","unavailable"),
                "used_for_acceptance":True,"used_for_threshold_selection":False,"trades":0,
                "average_return":None,"profit_factor":0.0,"auc":None,"brier":None,
                "expected_calibration_error":None}

        # Post-hoc permutation explanation on the untouched test partition.
        # It is diagnostic only and never feeds back into model/threshold selection.
        explainability = {"method": "permutation_auc_drop", "evaluation": "untouched_test",
                          "status": "insufficient_test_data", "top_features": []}
        baseline_auc = _auc(yte, test_pred)
        if baseline_auc is not None and len(Xte) >= 10:
            variance_order = np.argsort(np.var(Xtr, axis=0))[-min(20, Xtr.shape[1]):][::-1]
            rng_explain = np.random.default_rng(91)
            importance_rows = []
            def selected_predict(matrix):
                if best_name == "gbm":
                    raw = gbm.predict_proba(matrix)[:, 1]
                elif best_name == "nn":
                    raw = np.asarray([nn.predict(row) for row in matrix])
                else:
                    raw = (best_ensemble_weight * gbm.predict_proba(matrix)[:, 1]
                           + (1-best_ensemble_weight) * np.asarray([nn.predict(row) for row in matrix]))
                return _apply_calibration(raw, best_calibration)
            for feature_index in variance_order:
                drops = []
                for _ in range(2):
                    permuted = Xte.copy()
                    permuted[:, feature_index] = rng_explain.permutation(permuted[:, feature_index])
                    permuted_auc = _auc(yte, selected_predict(permuted))
                    if permuted_auc is not None:
                        drops.append(float(baseline_auc - permuted_auc))
                if drops:
                    idx = int(feature_index)
                    importance_rows.append({
                        "index": idx,
                        "feature": self.feature_names[idx] if idx < len(self.feature_names) else f"feature_{idx}",
                        "mean_auc_drop": float(np.mean(drops))
                    })
            importance_rows.sort(key=lambda row: row["mean_auc_drop"], reverse=True)
            explainability = {"method": "permutation_auc_drop", "evaluation": "untouched_test",
                              "status": "available", "baseline_auc": baseline_auc,
                              "top_features": importance_rows[:10]}
        aucs = {"gbm": _auc(yte, pg_te), "nn": _auc(yte, pn_te),
                "ens": _auc(yte, .5*pg_te + .5*pn_te)}
        # Gate AUC must describe the exact selected prediction stream (including its blend weight).
        gate_auc = test_metrics["auc"]

        # Accept only when the untouched test set has enough selected trades and
        # demonstrates positive net expectancy and PF above 1 after fees/slippage.
        passes_quality_gates = (test_metrics["trades"] >= 10
                                and test_metrics["average_return"] is not None
                                and test_metrics["average_return"] > 0
                                and test_metrics["profit_factor"] > 1.05
                                and (test_metrics["auc"] or 0) > .52
                                and test_metrics["brier"] <= 0.30
                                and test_metrics["expected_calibration_error"] <= 0.20)
        incumbent=previous or {};previous_metrics=None
        if incumbent.get("selected_model") and incumbent.get("threshold") is not None:
            try:
                old_state=incumbent.get("nn_state",{})
                old_input_size=int(incumbent.get("input_size",old_state.get("input_size",self.input_size)))
                old_layers=int(old_state.get("layers",self.layers)); old_width=int(old_state.get("width",self.width))
                old_nn=DeepSignalModel(old_input_size,old_layers,old_width,
                    learning_rate=float(old_state.get("learning_rate",self.learning_rate)))
                if not old_nn.load_state_dict(old_state):raise ValueError("incumbent_nn_state_unavailable")
                if old_input_size>self.input_size:raise ValueError("incumbent_feature_schema_is_not_append_only")
                old_test=np.asarray([row[:old_input_size] for row in Xte],dtype=np.float32)
                old_predictions=np.asarray([ModelTournament.predict(incumbent,row,old_nn) for row in old_test],dtype=float)
                previous_metrics=_metrics(yte,old_predictions,rte,float(incumbent["threshold"]))
            except Exception:previous_metrics=None
        comparison_available=previous_metrics is not None
        candidate_test_rank=(float(test_metrics["average_return"] if test_metrics["average_return"] is not None else -1e9),float(test_metrics["profit_factor"] or 0.0),float(test_metrics["auc"] or 0.0))
        previous_rank=((float(previous_metrics["average_return"] if previous_metrics["average_return"] is not None else -1e9),float(previous_metrics["profit_factor"] or 0.0),float(previous_metrics["auc"] or 0.0)) if comparison_available else None)
        has_incumbent=bool(incumbent.get("selected_model"));champion_improved=(not has_incumbent) or (comparison_available and candidate_test_rank>previous_rank)
        accepted=passes_quality_gates and champion_improved
        rejection_reasons=[]
        if test_metrics["trades"] < 10:
            rejection_reasons.append({"code":"minimum_test_trades","message":"عدد الإشارات المختارة في Test أقل من 10: "+str(test_metrics["trades"])})
        if test_metrics["average_return"] is None or test_metrics["average_return"] <= 0:
            rejection_reasons.append({"code":"non_positive_average_return","message":"متوسط العائد الصافي في Test يجب أن يكون موجباً؛ الحالي: "+str(test_metrics["average_return"])})
        if test_metrics["profit_factor"] <= 1.05:
            rejection_reasons.append({"code":"profit_factor_below_minimum","message":"Profit Factor يجب أن يتجاوز 1.05؛ الحالي: "+str(round(test_metrics["profit_factor"],3))})
        if test_metrics["auc"] is None or test_metrics["auc"] <= .52:
            rejection_reasons.append({"code":"auc_below_minimum","message":"AUC يجب أن يتجاوز 0.52؛ الحالي: "+str(test_metrics["auc"])})
        if test_metrics["brier"] > 0.30:
            rejection_reasons.append({"code":"brier_above_maximum","message":"Brier يجب ألا يتجاوز 0.30؛ الحالي: "+str(round(test_metrics["brier"],4))})
        if test_metrics["expected_calibration_error"] > 0.20:
            rejection_reasons.append({"code":"ece_above_maximum","message":"ECE يجب ألا يتجاوز 0.20؛ الحالي: "+str(round(test_metrics["expected_calibration_error"],4))})
        if has_incumbent and not comparison_available:
            rejection_reasons.append({"code":"incumbent_not_evaluable","message":"تعذر تقييم Champion الحالي على نفس نافذة Test؛ لذلك لم يُسمح باستبداله."})
        elif has_incumbent and not champion_improved:
            rejection_reasons.append({"code":"candidate_not_better_than_champion","message":"المرشح لم يتفوق على Champion الحالي. ترتيب المرشح: "+str(candidate_test_rank)+"؛ الحالي: "+str(previous_rank)})
        forward_comparison={"available":False,"evaluation":"same_independent_forward_window"}
        if incumbent.get("selected_model") and incumbent.get("threshold") is not None and len(forward_rows):
            try:
                old_state=incumbent.get("nn_state",{})
                old_input_size=int(incumbent.get("input_size",old_state.get("input_size",self.input_size)))
                old_layers=int(old_state.get("layers",self.layers));old_width=int(old_state.get("width",self.width))
                old_nn_forward=DeepSignalModel(old_input_size,old_layers,old_width,
                    learning_rate=float(old_state.get("learning_rate",self.learning_rate)))
                if not old_nn_forward.load_state_dict(old_state):
                    raise ValueError("incumbent_nn_state_unavailable")
                if old_input_size>self.input_size:
                    raise ValueError("incumbent_feature_schema_is_not_append_only")
                old_forward_rows=np.asarray([row[:old_input_size] for row in Xforward],dtype=np.float32)
                old_forward=np.asarray([ModelTournament.predict(incumbent,row,old_nn_forward)
                                         for row in old_forward_rows],dtype=float)
                old_metrics=_metrics(yforward,old_forward,rforward,float(incumbent["threshold"]))
                old_metrics.update({"status":"evaluated","model":incumbent.get("selected_model")})
                forward_comparison={"available":True,"evaluation":"same_independent_forward_window",
                    "candidate":forward_test_metrics,"champion":old_metrics}
            except Exception as exc:
                forward_comparison={"available":False,"evaluation":"same_independent_forward_window",
                                    "reason":str(exc)[:240]}
        forward_rejections,forward_decision=_forward_acceptance_decision(
            forward_test_metrics,forward_comparison.get("champion"),
            has_champion=bool(incumbent.get("selected_model")))
        forward_comparison["acceptance_decision"]=forward_decision
        rejection_reasons.extend(forward_rejections)
        accepted=bool(passes_quality_gates and champion_improved and not forward_rejections)
        report = {
            "samples": n, "data_quality": data_quality, "train_samples": len(train), "tune_samples": len(tune),
            "test_samples": len(test), "acceptance_test_samples":len(test_gate),
            "forward_test_samples":len(forward_rows),"forward_test_split":forward_split_report,
            "forward_test":{**forward_test_metrics,"used_for_acceptance":True}, "forward_test_comparison":forward_comparison,
            "auc": aucs, "gate_auc": gate_auc,
            "selected_model": best_name, "ensemble_gbm_weight": best_ensemble_weight,
            "tune": best_tune_metrics, "test": test_metrics,
            "calibration": {**best_calibration, "selection_samples": int(len(selection_y))},
            "candidate_diagnostics": candidate_diagnostics,
            "class_balance": {
                "train": float(ytr.mean()), "tune": float(ytu.mean()),
                "test": float(yte.mean())
            },
            "training_weighting": training_weight_report,
            "accepted": accepted,
            "reason_detail": "تم اعتماد النموذج." if accepted else "لم يتم اعتماد النموذج؛ راجع أسباب الرفض أدناه.",
            "rejection_reasons": rejection_reasons,
            "passes_quality_gates": passes_quality_gates,
            "champion_comparison": {
                "available": comparison_available,
                "ranking": ["average_return", "profit_factor", "auc"],
                "candidate_rank": list(candidate_test_rank),
                "previous_rank": list(previous_rank) if comparison_available else None,
                "evaluation":"same_untouched_test_window","incumbent_evaluable":comparison_available,
                "improved": champion_improved
            },
            "decision": "accepted" if accepted else "candidate_rejected_champion_preserved",
            "acceptance_policy": {"forward_test_required": True, "forward_minimum_trades": 10, "forward_auc_min": 0.52, "forward_profit_factor_min_exclusive": 1.05, "forward_average_return_min_exclusive": 0.0, "champion_comparison_window": "identical_independent_forward_test"},
            "validation": model_config["validation"],
            "model_config": model_config,
            "explainability": explainability,
            "trained_at": None
        }
        if not accepted:
            return report, previous or {}

        artifact = {
            "selected_model": best_name, "threshold": best_threshold,
            "ensemble_gbm_weight": best_ensemble_weight,
            "gbm_pickle": base64.b64encode(pickle.dumps(gbm, protocol=4)).decode("ascii"),
            "nn_state": nn.state_dict(),
            "input_size": self.input_size, "feature_schema_hash": expected_schema_hash,
            "calibration": best_calibration,
            "validation_metrics": {
                "average_return": test_metrics["average_return"],
                "profit_factor": test_metrics["profit_factor"],
                "auc": test_metrics["auc"],
                "trades": test_metrics["trades"]
            }
        }
        return report, artifact

    @staticmethod
    def predict(artifact, x, nn_model):
        name = artifact.get("selected_model", "nn")
        weight = float(artifact.get("ensemble_gbm_weight", 0.0))
        nn_probability = float(nn_model.predict(x))
        if name == "nn":
            raw_probability = nn_probability
        else:
            try:
                encoded = artifact["gbm_pickle"]
                gbm = _GBM_CACHE.get(encoded)
                if gbm is None:
                    gbm = pickle.loads(base64.b64decode(encoded))
                    # Keep one decoded estimator at a time to avoid retaining stale models.
                    _GBM_CACHE.clear()
                    _GBM_CACHE[encoded] = gbm
                expected_size=int(artifact.get("input_size",len(np.asarray(x).reshape(-1))))
                fitted=np.asarray(x,dtype=np.float32).reshape(-1)[:expected_size]
                if len(fitted)!=expected_size:
                    raise ValueError("Champion input vector is shorter than its saved feature schema")
                gbm_probability = float(gbm.predict_proba(fitted.reshape(1, -1))[0, 1])
                raw_probability = (gbm_probability if name == "gbm"
                                   else weight * gbm_probability + (1-weight) * nn_probability)
            except Exception as exc:
                raise RuntimeError("Champion GBM artifact is unavailable or invalid: "+str(exc)) from exc
            else:
                calibration = artifact.get("calibration", {})
        if name == "nn":
            calibration = artifact.get("calibration", {})
        return float(_apply_calibration(raw_probability, calibration))
