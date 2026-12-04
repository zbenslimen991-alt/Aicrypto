"""Evidence-based AI diagnostics, genetic feature screening, strategy attribution and risk metrics.

This module is observational: it never opens, closes, sizes or modifies paper signals.
"""
import math
from datetime import datetime, timezone
import numpy as np
from itertools import combinations
from sklearn.metrics import roc_auc_score


def _finite(value, default=0.0):
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _profit_factor(returns):
    values = np.asarray(returns, dtype=float)
    gains = float(values[values > 0].sum())
    losses = float(-values[values < 0].sum())
    if losses <= 0:
        return 999.0 if gains > 0 else 0.0
    return gains / losses


def risk_monitor(samples):
    """Summarize realized closed-signal returns; no live risk controls are changed."""
    rows = [row for row in (samples or []) if isinstance(row, dict)
            and math.isfinite(_finite(row.get("net_return"), float("nan")))]
    if rows and all(row.get("closed_ts") is not None for row in rows):
        rows.sort(key=lambda row: (int(row["closed_ts"]), str(row.get("signal_id", ""))))
    returns = np.asarray([_finite(row.get("net_return")) for row in rows], dtype=float)
    if not len(returns):
        return {"status": "insufficient_data", "closed_samples": 0}
    log_equity = np.cumsum(np.log1p(np.maximum(returns, -0.999999)))
    log_peaks = np.maximum.accumulate(log_equity)
    drawdowns = np.exp(np.maximum(log_equity - log_peaks, -700.0)) - 1.0
    streak = best_streak = 0
    for value in returns:
        streak = streak + 1 if value < 0 else 0
        best_streak = max(best_streak, streak)
    gains = returns[returns > 0]
    losses = returns[returns < 0]
    daily = {}
    for row in rows:
        try:
            stamp = int(row["closed_ts"])
            seconds = stamp / 1000.0 if stamp > 100000000000 else float(stamp)
            day = datetime.fromtimestamp(seconds, tz=timezone.utc).date().isoformat()
            daily.setdefault(day, []).append(_finite(row.get("net_return")))
        except (KeyError, TypeError, ValueError, OverflowError, OSError):
            continue
    daily_returns = {day: float(np.sum(values)) for day, values in daily.items()}
    latest_day = max(daily_returns) if daily_returns else None
    warnings = []
    if float(returns.mean()) < 0:
        warnings.append("negative_expectancy")
    if _profit_factor(returns) < 1.0:
        warnings.append("profit_factor_below_1")
    if daily_returns and min(daily_returns.values()) < 0:
        warnings.append("negative_realized_day")
    return {
        "performance_status": "warning" if warnings else "observed",
        "warnings": warnings,
        "status": "observed",
        "closed_samples": int(len(returns)),
        "win_rate": float((returns > 0).mean()),
        "average_return": float(returns.mean()),
        "expectancy": float(returns.mean()),
        "profit_factor": float(_profit_factor(returns)),
        "max_drawdown": float(abs(drawdowns.min())),
        "max_consecutive_losses": int(best_streak),
        "best_return": float(returns.max()),
        "worst_return": float(returns.min()),
        "gross_profit": float(gains.sum()) if len(gains) else 0.0,
        "gross_loss": float(-losses.sum()) if len(losses) else 0.0,
        "daily_net_return": daily_returns.get(latest_day) if latest_day else None,
        "worst_daily_return": min(daily_returns.values()) if daily_returns else None,
        "days_observed": len(daily_returns),
        "return_volatility": float(returns.std()),
        "limitations": ["Signal returns are not weighted by position notional or account equity",
                        "Daily totals are sums of trade percentage returns in UTC",
                        "No automatic daily-loss or drawdown trading block is active"]
    }


def model_drift(samples, registry=None, recent_window=50, baseline_window=200,
                expected_schema_hash=None):
    """Detect feature drift only across comparable closed-sample schemas."""
    source_rows = [row for row in (samples or []) if isinstance(row, dict)
                   and isinstance(row.get("x"), (list, tuple))]
    schema_excluded = 0
    if expected_schema_hash is not None:
        schema_excluded = sum(1 for row in source_rows
                              if row.get("feature_schema_hash") != expected_schema_hash)
        source_rows = [row for row in source_rows
                       if row.get("feature_schema_hash") == expected_schema_hash]
    rows = source_rows
    if len(rows) < recent_window + 30:
        return {"status": "insufficient_data", "samples": len(rows), "schema_excluded_samples": schema_excluded,
                "required": recent_window + 30, "drifted_features": []}
    has_entry_timestamps = bool(rows) and all(row.get("entry_ts") and row.get("closed_ts") for row in rows)
    if has_entry_timestamps:
        rows.sort(key=lambda row: (int(row["entry_ts"]), str(row.get("signal_id", ""))))
    elif all(row.get("closed_ts") is not None for row in rows):
        rows.sort(key=lambda row: (int(row["closed_ts"]), str(row.get("signal_id", ""))))
    recent = rows[-recent_window:]
    baseline = rows[-(recent_window + baseline_window):-recent_window]
    width = min(len(row["x"]) for row in rows)
    if width <= 0:
        return {"status": "invalid_features", "samples": len(rows), "drifted_features": []}
    a = np.asarray([row["x"][:width] for row in baseline], dtype=float)
    b = np.asarray([row["x"][:width] for row in recent], dtype=float)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return {"status": "invalid_features", "samples": len(rows), "drifted_features": []}
    mean_delta = np.abs(b.mean(axis=0) - a.mean(axis=0))
    pooled = np.sqrt((a.var(axis=0) + b.var(axis=0)) / 2.0)
    standardized = mean_delta / np.maximum(pooled, 1e-8)
    order = np.argsort(standardized)[::-1]
    names = {}
    for index, spec in enumerate(registry or []):
        names[index] = (spec.get("id", f"feature_{index}") if isinstance(spec, dict)
                       else str(spec))
    top = [{"index": int(i), "feature": names.get(int(i), f"feature_{int(i)}"),
            "standardized_shift": float(standardized[i])}
           for i in order[:10] if standardized[i] >= 0.5]
    drifted = int((standardized >= 1.0).sum())
    baseline_returns = np.asarray([_finite(row.get("net_return"), float("nan")) for row in baseline], dtype=float)
    recent_returns = np.asarray([_finite(row.get("net_return"), float("nan")) for row in recent], dtype=float)
    baseline_returns = baseline_returns[np.isfinite(baseline_returns)]
    recent_returns = recent_returns[np.isfinite(recent_returns)]
    outcome_drift = {"status": "insufficient_data"}
    if len(baseline_returns) >= 20 and len(recent_returns) >= 20:
        baseline_mean = float(baseline_returns.mean())
        recent_mean = float(recent_returns.mean())
        shift = (recent_mean - baseline_mean) / max(float(baseline_returns.std()), 1e-6)
        outcome_drift = {
            "status": "performance_degraded" if shift < -0.5 else ("performance_improved" if shift > 0.5 else "stable"),
            "baseline_average_return": baseline_mean,
            "recent_average_return": recent_mean,
            "standardized_return_shift": float(shift),
            "baseline_win_rate": float((baseline_returns > 0).mean()),
            "recent_win_rate": float((recent_returns > 0).mean())
        }
    return {
        "status": "drift_detected" if drifted else "stable",
        "outcome_drift": outcome_drift,
        "baseline_samples": int(len(baseline)),
        "recent_samples": int(len(recent)), "schema_excluded_samples": schema_excluded,
        "features_checked": int(width),
        "drifted_feature_count": drifted,
        "mean_standardized_shift": float(standardized.mean()),
        "drifted_features": top
    }


def _transform(value, transform):
    if transform == "abs":
        return abs(value)
    if transform == "signed_log":
        return math.copysign(math.log1p(abs(value)), value)
    if transform == "tanh":
        return math.tanh(value)
    return value


def _mutation_values(candidate, registry, samples, feature_names=None):
    # Samples are stored in the model's canonical feature order (core + news +
    # evolved). Registry indices alone are unsafe because news features are
    # inserted between core and evolved features. Resolve stable feature IDs
    # against the exact schema manifest whenever it is available.
    indexes = {}
    if isinstance(feature_names, (list, tuple)) and feature_names:
        indexes = {str(name): index for index, name in enumerate(feature_names)}
        left = indexes.get(f"{candidate.get('base')}_{int(candidate.get('window', 0))}_raw")
        right = indexes.get(f"{candidate.get('other')}_{int(candidate.get('window', 0))}_raw")
    else:
        for index, spec in enumerate(registry or []):
            if not spec.get("other"):
                indexes[(spec.get("base"), int(spec.get("window", 0)), spec.get("transform"))] = index
        left = indexes.get((candidate.get("base"), int(candidate.get("window", 0)), "raw"))
        right = indexes.get((candidate.get("other"), int(candidate.get("window", 0)), "raw"))
    if left is None or right is None:
        return None
    values = []
    for row in samples:
        x = row.get("x", [])
        if max(left, right) >= len(x):
            return None
        a, b = _finite(x[left], float("nan")), _finite(x[right], float("nan"))
        if not math.isfinite(a) or not math.isfinite(b):
            return None
        op = candidate.get("operation")
        if op == "mul":
            value = a * b
        elif op == "difference":
            value = a - b
        elif op == "sum":
            value = a + b
        elif op == "ratio":
            value = a / (abs(b) + 1e-8)
        elif op == "signed_max":
            value = math.copysign(max(abs(a), abs(b)), a if abs(a) >= abs(b) else b)
        else:
            return None
        value = _transform(value, candidate.get("transform", "raw"))
        values.append(value if math.isfinite(value) else 0.0)
    return np.asarray(values, dtype=float)


def validate_mutations(registry, candidates, samples, min_samples=150, expected_schema_hash=None,
                       feature_names=None):
    """Validate unique, finite, schema-compatible outcomes using three purged chronological folds."""
    input_rows=[row for row in (samples or []) if isinstance(row,dict)]
    schema_rows=[]
    schema_incompatible=0
    for row in input_rows:
        if expected_schema_hash is not None and row.get("feature_schema_hash")!=expected_schema_hash:
            schema_incompatible+=1
            continue
        schema_rows.append(row)

    rows=[]
    seen=set()
    duplicate_samples=0
    invalid_samples=0
    for row in schema_rows:
        signal_id=row.get("signal_id")
        try:
            label_value=row.get("label")
            if label_value not in (0,1,False,True):
                raise ValueError("invalid_label")
            label=int(label_value)
            net_return=float(row.get("net_return"))
            x=row.get("x")
            if not isinstance(x,(list,tuple)) or not x:
                raise ValueError("invalid_features")
            feature_values=np.asarray(x,dtype=float)
            if not np.isfinite(feature_values).all() or not math.isfinite(net_return):
                raise ValueError("non_finite")
            closed_ts=int(row.get("closed_ts"))
            if closed_ts<=0:
                raise ValueError("invalid_closed_ts")
            entry_ts=row.get("entry_ts")
            if entry_ts is not None:
                entry_ts=int(entry_ts)
                if entry_ts<=0:
                    raise ValueError("invalid_entry_ts")
            clean={**row,"label":label,"net_return":net_return,"x":feature_values.tolist(),
                   "closed_ts":closed_ts}
            if entry_ts is not None:
                clean["entry_ts"]=entry_ts
            if signal_id is not None:
                key=str(signal_id)
                if key in seen:
                    duplicate_samples+=1
                    continue
                seen.add(key)
            rows.append(clean)
        except (TypeError,ValueError,OverflowError):
            invalid_samples+=1
    has_entry_timestamps=bool(rows) and all(row.get("entry_ts") is not None for row in rows)
    if has_entry_timestamps:
        rows.sort(key=lambda row:(row["entry_ts"],str(row.get("signal_id",""))))
    else:
        rows.sort(key=lambda row:(row["closed_ts"],str(row.get("signal_id",""))))

    validation={
        "input_samples":len(input_rows),
        "schema_compatible_samples":len(schema_rows),
        "schema_incompatible_samples":schema_incompatible,
        "valid_unique_samples":len(rows),
        "duplicate_samples":duplicate_samples,
        "invalid_samples":invalid_samples,
        "required_samples":int(min_samples)
    }
    labels=np.asarray([row["label"] for row in rows],dtype=int)
    returns=np.asarray([row["net_return"] for row in rows],dtype=float)
    output=[]
    for candidate in candidates or []:
        base_meta={"validation":validation}
        if len(rows)<min_samples:
            output.append({**candidate,"status":"pending_data",
                "walk_forward":{"status":"insufficient_data","reason_code":"insufficient_samples",
                                "reason":f"Need {min_samples} valid unique samples; found {len(rows)}.",
                                "samples":len(rows),"required":min_samples,**base_meta}})
            continue
        values=_mutation_values(candidate,registry,rows,feature_names=feature_names)
        if values is None or not np.isfinite(values).all():
            window=int(candidate.get("window",0) or 0)
            required=[f"{candidate.get('base')}_{window}_raw",
                      f"{candidate.get('other')}_{window}_raw"]
            available=set(str(name) for name in (feature_names or []))
            missing=[name for name in required if name not in available] if feature_names else required
            output.append({**candidate,"status":"rejected",
                "walk_forward":{"status":"missing_source_features",
                                "reason_code":"missing_source_features",
                                "reason":"Mutation source features are absent from the current feature schema.",
                                "missing_source_features":missing,**base_meta}})
            continue
        fold_returns=[]
        baseline_returns=[]
        fold_auc=[]
        stable_sign=True
        fold_details=[]
        n=len(rows)
        for train_ratio,test_ratio in ((.50,.65),(.65,.80),(.80,1.0)):
            train_end=int(n*train_ratio)
            test_end=min(n,max(train_end+10,int(n*test_ratio)))
            if test_end-train_end<10 or len(np.unique(labels[:train_end]))<2:
                continue
            train_indices=np.arange(train_end)
            test_indices=np.arange(train_end,test_end)
            if has_entry_timestamps and len(test_indices):
                first_test_entry=min(rows[index]["entry_ts"] for index in test_indices)
                train_indices=np.asarray([
                    index for index in train_indices
                    if rows[index]["closed_ts"]<first_test_entry
                ],dtype=int)
            train_x=values[train_indices]
            train_y=labels[train_indices]
            if len(train_x)<20 or len(np.unique(train_y))<2:
                stable_sign=False
                continue
            corr=float(np.corrcoef(train_x,train_y)[0,1]) if np.std(train_x)>1e-12 else 0.0
            if not math.isfinite(corr) or abs(corr)<1e-8:
                stable_sign=False
                continue
            direction=1.0 if corr>0 else -1.0
            threshold=float(np.median(direction*train_x))
            test_x=direction*values[test_indices]
            test_y=labels[test_indices]
            test_r=returns[test_indices]
            baseline_returns.extend(test_r.tolist())
            test_corr=float(np.corrcoef(test_x,test_y)[0,1]) if np.std(test_x)>1e-12 else 0.0
            if not math.isfinite(test_corr) or test_corr<=0:
                stable_sign=False
            selected=test_x>=threshold
            fold_returns.extend(test_r[selected].tolist())
            try:
                fold_auc_value=float(roc_auc_score(test_y,test_x)) if len(np.unique(test_y))==2 else None
            except ValueError:
                fold_auc_value=None
            if fold_auc_value is not None:
                fold_auc.append(fold_auc_value)
            fold_details.append({
                "train_samples":int(len(train_x)),
                "purged_train_samples":int(train_end-len(train_x)),
                "test_samples":int(len(test_x)),
                "selected":int(selected.sum()),
                "train_correlation":corr,
                "test_correlation":test_corr,
                "auc":fold_auc_value,
                "baseline_average_return":float(np.mean(returns[test_indices])) if len(test_indices) else None,
                "baseline_profit_factor":_profit_factor(returns[test_indices]) if len(test_indices) else 0.0,
                "selected_average_return":float(np.mean(test_r[selected])) if int(selected.sum()) else None,
                "selected_profit_factor":_profit_factor(test_r[selected]) if int(selected.sum()) else 0.0
            })
        pf=_profit_factor(fold_returns) if fold_returns else 0.0
        avg=float(np.mean(fold_returns)) if fold_returns else None
        auc=float(np.mean(fold_auc)) if len(fold_auc)==3 else None
        baseline_pf=_profit_factor(baseline_returns) if baseline_returns else 0.0
        baseline_avg=float(np.mean(baseline_returns)) if baseline_returns else None
        beats_baseline=bool(avg is not None and baseline_avg is not None
                            and avg>baseline_avg and pf>baseline_pf)
        rejection_reasons=[]
        if len(fold_details)!=3 or len(fold_auc)!=3:
            rejection_reasons.append({"code":"insufficient_walk_forward_folds",
                "message":"Not all three chronological folds produced valid train/test and AUC results."})
        if not stable_sign:
            rejection_reasons.append({"code":"unstable_out_of_sample_direction",
                "message":"Predictive direction changed or became insignificant in at least one fold."})
        if len(fold_returns)<10:
            rejection_reasons.append({"code":"too_few_selected_trades",
                "message":f"Only {len(fold_returns)} selected out-of-sample trades; at least 10 are required."})
        if avg is None or avg<=0:
            rejection_reasons.append({"code":"non_positive_average_return",
                "message":"Selected out-of-sample trades did not have positive net average return."})
        if pf<=1.05:
            rejection_reasons.append({"code":"profit_factor_below_threshold",
                "message":f"Profit Factor {pf:.4f} did not exceed 1.05."})
        if auc is None or auc<=.52:
            rejection_reasons.append({"code":"auc_below_threshold",
                "message":f"Mean out-of-sample AUC {auc if auc is not None else 'unavailable'} did not exceed 0.52."})
        if not beats_baseline:
            rejection_reasons.append({"code":"not_better_than_same_period_baseline",
                "message":f"Candidate must beat the same-period baseline on both average return and Profit Factor (candidate avg={avg}, baseline avg={baseline_avg}, candidate PF={pf:.4f}, baseline PF={baseline_pf:.4f})."})
        accepted=not rejection_reasons
        reason_code="passed" if accepted else rejection_reasons[0]["code"]
        reason=("All three purged chronological folds passed and candidate beat the same-period baseline."
                if accepted else " | ".join(item["message"] for item in rejection_reasons))
        output.append({**candidate,"status":"validated_candidate" if accepted else "rejected",
            "walk_forward":{"status":"passed" if accepted else "failed",
                "reason_code":reason_code,"reason":reason,
                "rejection_reasons":rejection_reasons,
                "beats_same_period_baseline":beats_baseline,
                "baseline_average_return":baseline_avg,
                "baseline_profit_factor":baseline_pf,
                "average_return_lift":(avg-baseline_avg) if avg is not None and baseline_avg is not None else None,
                "profit_factor_lift":pf-baseline_pf,
                "folds":fold_details,"trades":len(fold_returns),
                "average_return":avg,"profit_factor":pf,"auc":auc,
                "validation":validation,
                "promotion":"append_only_feature_promotion_after_independent_same_period_comparison"}})
    return output


def strategy_arena(samples):
    """Compare only strategies with explicit stored labels; do not invent attribution."""
    groups = {}
    for row in samples or []:
        tags = row.get("strategy_tags") or []
        if not isinstance(tags, (list, tuple)):
            tags = [tags]
        name = row.get("strategy") or row.get("strategy_id")
        if name:
            tags = list(tags) + [name]
        clean_tags = sorted({str(item) for item in tags if item})
        for tag in clean_tags:
            groups.setdefault(tag, []).append(_finite(row.get("net_return")))
        # Record observed pairs as discovery cohorts; they remain descriptive,
        # because historical signals were not independently backtested per pair.
        for pair in combinations(clean_tags[:6], 2):
            combo = " + ".join(pair)
            groups.setdefault(combo, []).append(_finite(row.get("net_return")))
    if not groups:
        return {"status": "awaiting_strategy_labels", "strategies": [],
                "note": "Closed-signal records do not yet contain strategy attribution."}
    results = []
    for name, values in groups.items():
        arr = np.asarray(values, dtype=float)
        results.append({"strategy": name, "trades": int(len(arr)),
                        "win_rate": float((arr > 0).mean()),
                        "average_return": float(arr.mean()),
                        "profit_factor": float(_profit_factor(arr))})
    results.sort(key=lambda item: (item["average_return"], item["profit_factor"]), reverse=True)
    return {"status": "observed", "attribution": "entry_pattern_cohorts",
            "note": "Overlapping single-pattern and observed pair cohorts; not isolated strategy backtests.",
            "strategies": results}


def build_ai_intelligence(samples, registry=None, training=None, mutations=None, open_signals=None):
    risk = risk_monitor(samples)
    drift = model_drift(samples, registry)
    arena = strategy_arena(samples)
    portfolio_risk = portfolio_risk_monitor(open_signals or [])
    mutation_rows = mutations or []
    validated = sum(1 for item in mutation_rows if item.get("status") == "validated_candidate")
    return {
        "risk_monitor": risk,
        "portfolio_risk": portfolio_risk,
        "model_drift": drift,
        "strategy_arena": arena,
        "regime_performance": performance_by_regime(samples),
        "timeframe_performance": performance_by_timeframe(samples),
        "performance_attribution": performance_attribution(samples),
        "genetic_evolution": {
            "status": "walk_forward_screening" if mutation_rows else "pending",
            "validation": ((mutation_rows[0].get("walk_forward") or {}).get("validation", {})
                           if mutation_rows else {}),
            "candidate_count": len(mutation_rows),
            "validated_candidates": validated,
            "rejected_candidates": sum(1 for item in mutation_rows if item.get("status") == "rejected"),
            "pending_candidates": sum(1 for item in mutation_rows if item.get("status") == "pending_data"),
            "candidates": mutation_rows[:100]
        },
        "model_diagnostics": {
            "status": (training or {}).get("attempt_status", "report_available" if training else "pending"),
            "selected_model": (training or {}).get("selected_model"),
            "accepted": bool((training or {}).get("accepted", False)),
            "reason": (training or {}).get("reason"),
            "reason_detail": (training or {}).get("reason_detail"),
            "decision": (training or {}).get("decision"),
            "rejection_reasons": (training or {}).get("rejection_reasons", []),
            "trained_at": (training or {}).get("trained_at"),
            "samples": (training or {}).get("samples", 0),
            "train_samples": (training or {}).get("train_samples", 0),
            "tune_samples": (training or {}).get("tune_samples", 0),
            "test_samples": (training or {}).get("test_samples", 0),
            "auc": (training or {}).get("auc", {}),
            "gate_auc": (training or {}).get("gate_auc"),
            "class_balance": (training or {}).get("class_balance", {}),
            "model_config": (training or {}).get("model_config", {}),
            "champion_comparison": (training or {}).get("champion_comparison", {}),
            "test": (training or {}).get("test", {}),
            "data_quality": (training or {}).get("data_quality", {}),
            "explainability": (training or {}).get("explainability", {}),
            "calibration": (training or {}).get("calibration", {})
        }
    }


def market_correlations(market, timeframe="1H", lookback=60, max_symbols=50):
    """Measure current candle-return correlations; informational, not an entry gate."""
    candidates = []
    for symbol, frames in (market or {}).items():
        candles = (frames or {}).get(timeframe, [])
        if len(candles) < lookback + 1:
            continue
        try:
            closes = np.asarray([float(row["close"]) for row in candles[-(lookback + 1):]], dtype=float)
            if not np.isfinite(closes).all() or np.any(closes <= 0):
                continue
            returns = np.diff(closes) / closes[:-1]
            volume = sum(_finite(row.get("volume")) for row in candles[-24:])
            candidates.append((str(symbol), returns, volume))
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    candidates.sort(key=lambda item: item[2], reverse=True)
    candidates = candidates[:max_symbols]
    pairs = []
    for left in range(len(candidates)):
        for right in range(left + 1, len(candidates)):
            a, b = candidates[left], candidates[right]
            if np.std(a[1]) <= 1e-12 or np.std(b[1]) <= 1e-12:
                continue
            corr = float(np.corrcoef(a[1], b[1])[0, 1])
            if math.isfinite(corr) and abs(corr) >= 0.70:
                pairs.append({"symbol_a": a[0], "symbol_b": b[0],
                              "correlation": corr, "observations": int(lookback)})
    pairs.sort(key=lambda row: abs(row["correlation"]), reverse=True)
    return {"status": "observed" if candidates else "insufficient_market_data",
            "timeframe": timeframe, "lookback": int(lookback),
            "symbols_checked": len(candidates), "high_correlation_pairs": pairs[:15],
            "note": "Market-price correlation monitor only; it does not block or resize paper signals."}

 
def market_regime(market, timeframe="1H", lookback=60):
    """Classify the current broad regime from benchmark/market candle returns."""
    candidates = []
    for symbol, frames in (market or {}).items():
        candles = (frames or {}).get(timeframe, [])
        if len(candles) < max(lookback + 1, 21):
            continue
        try:
            closes = np.asarray([float(row["close"]) for row in candles[-(lookback + 1):]], dtype=float)
            if not np.isfinite(closes).all() or np.any(closes <= 0):
                continue
            returns = np.diff(closes) / closes[:-1]
            trend = float(closes[-1] / closes[-21] - 1.0)
            volatility = float(np.std(returns[-20:]))
            volume = sum(_finite(row.get("volume")) for row in candles[-24:])
            candidates.append((str(symbol), trend, volatility, volume))
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    if not candidates:
        return {"status": "insufficient_market_data", "regime": "unknown", "timeframe": timeframe}
    btc = next((row for row in candidates if row[0].upper() in ("BTC-USDT", "BTC/USDT")), None)
    reference = btc or max(candidates, key=lambda row: row[3])
    median_vol = float(np.median([row[2] for row in candidates]))
    symbol, trend, volatility, _ = reference
    trend_threshold = max(0.005, volatility * math.sqrt(20) * 0.35)
    if volatility > max(0.025, median_vol * 1.8):
        regime = "high_volatility"
    elif trend >= trend_threshold:
        regime = "bullish_trend"
    elif trend <= -trend_threshold:
        regime = "bearish_trend"
    else:
        regime = "range"
    return {"status": "observed", "regime": regime, "benchmark": symbol,
            "timeframe": timeframe, "trend_20": trend, "volatility_20": volatility,
            "market_symbols": len(candidates)}


def _cohort_metrics(rows):
    """Chronological cohort statistics using net returns after execution costs."""
    clean=[]
    for row in rows or []:
        try:
            value=float(row.get("net_return"))
            if math.isfinite(value) and value>-1.0: clean.append((row,value))
        except (TypeError,ValueError,OverflowError): continue
    clean.sort(key=lambda item:(int(item[0].get("closed_ts") or item[0].get("entry_ts") or 0),
                                str(item[0].get("signal_id") or "")))
    returns=np.asarray([value for _,value in clean],dtype=float)
    if not len(returns):
        return {"trades":0,"wins":0,"losses":0,"win_rate":None,"average_return":None,
                "net_compounded_return":None,"profit_factor":0.0,"max_drawdown":None}
    equity=peak=1.0;max_drawdown=0.0
    for value in returns:
        equity*=1.0+float(value);peak=max(peak,equity)
        if peak>0:max_drawdown=max(max_drawdown,1.0-equity/peak)
    return {"trades":int(len(returns)),"wins":int((returns>0).sum()),"losses":int((returns<0).sum()),
            "win_rate":float((returns>0).mean()),"average_return":float(returns.mean()),
            "net_compounded_return":float(np.prod(1.0+returns)-1.0),
            "profit_factor":float(_profit_factor(returns)),"max_drawdown":float(max_drawdown),
            "best_trade":float(returns.max()),"worst_trade":float(returns.min())}


def _performance_groups(samples,field,output_key,tag_mode=False):
    groups={}
    for row in samples or []:
        if not isinstance(row,dict):continue
        raw=row.get(field)
        if tag_mode and not raw:
            raw=row.get("strategy_selected")
        values=raw if tag_mode and isinstance(raw,(list,tuple,set)) else [raw]
        for value in values:
            if value is not None and str(value).strip():
                groups.setdefault(str(value),[]).append(row)
    result=[{output_key:name,**_cohort_metrics(rows)} for name,rows in groups.items()]
    result.sort(key=lambda item:(item.get("net_compounded_return") if item.get("net_compounded_return") is not None else -999,
                                 item.get("profit_factor",0.0)),reverse=True)
    return result


def performance_by_regime(samples):
    result=_performance_groups(samples,"market_regime","regime")
    return {"status":"observed" if result else "awaiting_regime_labels","regimes":result}


def performance_by_timeframe(samples):
    result=_performance_groups(samples,"timeframe","timeframe")
    return {"status":"observed" if result else "awaiting_timeframe_labels","timeframes":result}


def performance_attribution(samples):
    """Full historical net attribution by asset, strategy, timeframe and market regime."""
    return {"status":"observed" if samples else "awaiting_closed_signals",
            "method":"chronological_compounded_net_returns_and_peak_to_trough_drawdown",
            "symbols":_performance_groups(samples,"symbol","symbol"),
            "strategies":_performance_groups(samples,"strategy_tags","strategy",tag_mode=True),
            "timeframes":_performance_groups(samples,"timeframe","timeframe"),
            "regimes":_performance_groups(samples,"market_regime","regime"),
            "limitations":["Strategy tags are descriptive entry cohorts, not independent causal strategy tests.",
                           "Returns are compounded sequentially within each cohort; concurrent trades may overlap.",
                           "No position-notional weighting is available."]}


def market_memory(current_features, samples, neighbors=25, max_history=1500, max_features=256,
                  market_regime=None, timeframe=None):
    """Find similar previously closed observations; descriptive only, never an entry gate."""
    try:
        current = np.asarray(current_features, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return {"status": "invalid_current_features", "similar_samples": 0}
    if not len(current) or not np.isfinite(current).all():
        return {"status": "invalid_current_features", "similar_samples": 0}
    rows = [row for row in (samples or []) if isinstance(row, dict)
            and isinstance(row.get("x"), (list, tuple)) and len(row["x"]) == len(current)]
    cohort = "all_history"
    if timeframe:
        scoped = [row for row in rows if row.get("timeframe") == timeframe
                  and (not market_regime or row.get("market_regime") == market_regime)]
        if len(scoped) >= 10:
            rows, cohort = scoped, "same_timeframe_and_regime"
        elif len([row for row in rows if row.get("timeframe") == timeframe]) >= 10:
            rows = [row for row in rows if row.get("timeframe") == timeframe]
            cohort = "same_timeframe_fallback"
    if len(rows) > max_history:
        rows = rows[-max_history:]
    if len(rows) < 10:
        return {"status": "insufficient_history", "similar_samples": len(rows),
                "required": 10, "neighbors": []}
    width = min(len(current), max_features)
    matrix = np.asarray([row["x"][:width] for row in rows], dtype=float)
    target = current[:width]
    valid = np.isfinite(matrix).all(axis=1)
    matrix = matrix[valid]
    rows = [row for row, keep in zip(rows, valid) if keep]
    if len(rows) < 10:
        return {"status": "insufficient_valid_history", "similar_samples": len(rows),
                "required": 10, "neighbors": []}
    mean = matrix.mean(axis=0)
    scale = np.maximum(matrix.std(axis=0), 1e-6)
    distances = np.sqrt(np.mean(((matrix - target) / scale) ** 2, axis=1))
    count = min(max(1, int(neighbors)), len(rows))
    selected = np.argsort(distances)[:count]
    weights = np.exp(-np.minimum(distances[selected], 50.0))
    returns = np.asarray([_finite(rows[int(i)].get("net_return")) for i in selected])
    labels = np.asarray([int(rows[int(i)].get("label", 0)) for i in selected])
    weight_sum = float(weights.sum())
    return {
        "status": "observed",
        "method": "standardized_nearest_historical_features",
        "cohort": cohort,
        "history_samples": len(rows),
        "similar_samples": int(count),
        "features_compared": int(width),
        "win_rate": float(labels.mean()),
        "average_return": float(returns.mean()),
        "weighted_win_rate": float(np.sum(weights * labels) / weight_sum) if weight_sum else None,
        "weighted_average_return": float(np.sum(weights * returns) / weight_sum) if weight_sum else None,
        "median_distance": float(np.median(distances[selected])),
        "nearest_examples": [
            {"signal_id": str(rows[int(i)].get("signal_id", "")),
             "net_return": float(returns[j]),
             "distance": float(distances[int(i)])}
            for j, i in enumerate(selected[:5])
        ]
    }


def timeframe_confirmation(frames, timeframe):
    """Compare a signal with all available higher-timeframe closed candles."""
    order = {"5m": 0, "15m": 1, "1H": 2, "4H": 3, "1D": 4}
    rank = order.get(str(timeframe))
    if rank is None:
        return {"status": "unknown", "score": 50.0, "checked": []}
    if rank == 4:
        return {"status": "not_applicable", "score": 50.0, "checked": []}
    checked = []
    for tf, candles in (frames or {}).items():
        if order.get(str(tf), -1) <= rank or not candles or len(candles) < 25:
            continue
        try:
            closes = np.asarray([float(row["close"]) for row in candles[-30:]], dtype=float)
            if not np.isfinite(closes).all() or np.any(closes <= 0):
                continue
            fast, slow = float(closes[-9:].mean()), float(closes[-21:].mean())
            momentum = float(closes[-1] / closes[-6] - 1.0)
            status = ("bullish" if fast > slow and closes[-1] > slow and momentum > 0
                      else "bearish" if fast < slow and closes[-1] < slow and momentum < 0
                      else "neutral")
            checked.append({"timeframe": str(tf), "status": status,
                            "momentum_pct": round(momentum * 100.0, 4)})
        except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError):
            continue
    if not checked:
        return {"status": "unknown", "score": 50.0, "checked": []}
    bull = sum(row["status"] == "bullish" for row in checked)
    bear = sum(row["status"] == "bearish" for row in checked)
    neutral = len(checked) - bull - bear
    status = "bullish" if bull > bear else "bearish" if bear > bull else "mixed"
    return {"status": status, "score": 100.0 * (bull + .5 * neutral) / len(checked),
            "checked": checked}


def signal_quality(candles, fee_rate=0.001, slippage_rate=0.0005,
                   take_profit_pct=0.03, stop_loss_pct=0.015, ticker=None,
                   higher_timeframes=None, timeframe="5m",
                   min_quality_score=65.0, min_quote_volume_24h=50000.0,
                   max_spread_pct=0.005):
    """Score long-entry quality and return explicit pass/watch/reject gate diagnostics."""
    if not candles or len(candles) < 30:
        return {"status": "insufficient_market_data", "decision": "reject",
                "quality_score": 0.0, "gate_reasons": ["insufficient_closed_candles"]}
    try:
        recent = candles[-51:]
        opens = np.asarray([float(row["open"]) for row in recent], dtype=float)
        closes = np.asarray([float(row["close"]) for row in recent], dtype=float)
        highs = np.asarray([float(row["high"]) for row in recent], dtype=float)
        lows = np.asarray([float(row["low"]) for row in recent], dtype=float)
        volumes = np.asarray([float(row["volume"]) for row in recent], dtype=float)
        all_values = np.concatenate((opens, closes, highs, lows, volumes))
        if (not np.isfinite(all_values).all() or np.any(closes <= 0) or np.any(opens <= 0)
                or np.any(volumes < 0) or np.any(highs < np.maximum(opens, closes))
                or np.any(lows > np.minimum(opens, closes))):
            return {"status": "invalid_market_data", "decision": "reject",
                    "quality_score": 0.0, "gate_reasons": ["invalid_ohlcv_values"]}

        returns = np.diff(closes) / np.maximum(closes[:-1], 1e-12)
        momentum = {period: float(closes[-1] / closes[-period-1] - 1.0)
                    for period in (5, 10, 20)}
        ema_fast, ema_slow = float(closes[-9:].mean()), float(closes[-21:].mean())
        trend_bullish = ema_fast > ema_slow and closes[-1] > ema_slow and momentum[20] > 0
        trend_bearish = ema_fast < ema_slow and closes[-1] < ema_slow and momentum[20] < 0
        path = float(np.abs(np.diff(closes[-21:])).sum())
        efficiency = abs(float(closes[-1] - closes[-21])) / max(path, 1e-12)
        trend_score = 100.0 if trend_bullish else 0.0 if trend_bearish else 45.0
        momentum_score = 100.0 * sum(v > 0 for v in momentum.values()) / 3.0

        baseline_volume = float(np.median(volumes[-21:-1]))
        volume_ratio = float(volumes[-1] / baseline_volume) if baseline_volume > 0 else None
        volume_score = (50.0 if volume_ratio is None else 100.0 if volume_ratio >= 1.5
                        else 80.0 if volume_ratio >= 1.0 else 60.0 if volume_ratio >= .65
                        else 30.0 if volume_ratio >= .4 else 0.0)

        candle_range = max(float(highs[-1] - lows[-1]), 1e-12)
        close_location = float((closes[-1] - lows[-1]) / candle_range)
        body_pct = float((closes[-1] - opens[-1]) / opens[-1])
        candle_score = (100.0 if close_location >= .75 and body_pct > 0 else
                        65.0 if close_location >= .60 and body_pct >= 0 else
                        35.0 if close_location >= .45 else 0.0)

        realized_volatility = float(np.std(returns[-20:]))
        average_range_pct = float(np.mean((highs[-20:] - lows[-20:]) / closes[-20:]))
        volatility_score = (100.0 if .001 <= realized_volatility <= .02 else
                            65.0 if realized_volatility < .03 else
                            25.0 if realized_volatility < .05 else 0.0)

        avg_turnover = float(np.mean(closes[-20:] * volumes[-20:]))
        bid, ask = _finite((ticker or {}).get("bid")), _finite((ticker or {}).get("ask"))
        spread_pct = ((ask - bid) / ((ask + bid) / 2.0)
                      if bid > 0 and ask >= bid and ask > 0 else None)
        quote_volume = _finite((ticker or {}).get("quote_volume_24h"), float("nan"))
        if not math.isfinite(quote_volume) or quote_volume <= 0:
            quote_volume = None
        volume_liquidity = (100.0 if quote_volume is not None and quote_volume >= 1_000_000 else
                            75.0 if quote_volume is not None and quote_volume >= 250_000 else
                            50.0 if quote_volume is not None and quote_volume >= min_quote_volume_24h else
                            20.0 if quote_volume is not None else
                            45.0 if avg_turnover >= 10_000 else 20.0)
        spread_score = (50.0 if spread_pct is None else 100.0 if spread_pct <= .0005 else
                        75.0 if spread_pct <= .0015 else
                        40.0 if spread_pct <= .003 else 0.0)
        liquidity_score = .65 * volume_liquidity + .35 * spread_score
        htf = timeframe_confirmation(higher_timeframes or {}, timeframe)
        friction = 2.0 * (max(0.0, fee_rate) + max(0.0, slippage_rate)) + (spread_pct or 0.0)
        net_reward, net_risk = take_profit_pct - friction, stop_loss_pct + friction
        net_rr = net_reward / net_risk if net_risk > 0 else None

        quality_score = (trend_score * .20 + momentum_score * .15 + volume_score * .10
                         + candle_score * .10 + volatility_score * .10
                         + liquidity_score * .20 + htf["score"] * .15)
        flags, reasons = [], []
        if not trend_bullish:
            flags.append("trend_not_confirmed")
        if volume_ratio is not None and volume_ratio < .5:
            flags.append("low_relative_volume")
        if spread_pct is None:
            flags.append("spread_unavailable")
        if quote_volume is None:
            flags.append("24h_quote_volume_unavailable")
        if realized_volatility > .03:
            flags.append("high_realized_volatility")
        if htf["status"] in ("mixed", "unknown"):
            flags.append("higher_timeframe_not_confirmed")
        if trend_bearish:
            reasons.append("bearish_local_trend")
        if htf["status"] == "bearish":
            reasons.append("higher_timeframe_bearish")
        if spread_pct is not None and spread_pct > max_spread_pct:
            reasons.append("spread_above_limit")
        if quote_volume is not None and quote_volume < min_quote_volume_24h:
            reasons.append("insufficient_24h_quote_volume")
        if net_rr is None or net_rr < 1.25:
            reasons.append("net_reward_risk_below_1_25")
        if friction >= take_profit_pct * .40:
            reasons.append("execution_cost_too_high")
        if realized_volatility >= .05:
            reasons.append("extreme_realized_volatility")
        if quality_score < float(min_quality_score):
            reasons.append("quality_score_below_minimum")
        decision = "reject" if reasons else (
            "watch" if flags else "pass"
        )
        return {
            "status": "estimated", "decision": decision,
            "quality_score": round(float(quality_score), 2),
            "component_scores": {"trend": round(trend_score, 2),
                "momentum": round(momentum_score, 2), "volume": round(volume_score, 2),
                "candle": round(candle_score, 2), "volatility": round(volatility_score, 2),
                "liquidity": round(liquidity_score, 2), "higher_timeframe": round(htf["score"], 2)},
            "trend": {"status": "bullish" if trend_bullish else "bearish" if trend_bearish else "mixed",
                "ema_fast": ema_fast, "ema_slow": ema_slow, "efficiency_ratio": round(efficiency, 4)},
            "momentum_pct": {str(k): round(v * 100.0, 4) for k, v in momentum.items()},
            "latest_volume_ratio": volume_ratio, "close_location": round(close_location, 4),
            "realized_volatility_20": realized_volatility,
            "average_candle_range_pct_20": average_range_pct,
            "average_quote_turnover_usdt_20_candles": avg_turnover,
            "quote_volume_24h_usdt": quote_volume, "top_of_book_spread_pct": spread_pct,
            "higher_timeframe": htf,
            "estimated_round_trip_friction_pct": friction,
            "estimated_net_reward_pct": net_reward, "estimated_net_risk_pct": net_risk,
            "estimated_net_reward_risk": net_rr, "quality_flags": flags, "gate_reasons": reasons,
            "limitations": ["Liquidity uses ticker/candle proxies; full order-book depth is not available",
                            "Slippage and fixed target/stop distances are estimates",
                            "Latency, queue position and partial fills are not simulated"]
        }
    except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError):
        return {"status": "invalid_market_data", "decision": "reject",
                "quality_score": 0.0, "gate_reasons": ["invalid_ohlcv_values"]}


def portfolio_risk_monitor(open_signals, correlations=None):
    """Unweighted signal-level concentration proxy; not account equity or position sizing."""
    rows = [row for row in (open_signals or []) if isinstance(row, dict)
            and row.get("status") == "OPEN"]
    by_symbol, by_timeframe = {}, {}
    stop_distances = []
    for row in rows:
        symbol = str(row.get("symbol", "unknown"))
        timeframe = str(row.get("timeframe", "unknown"))
        by_symbol[symbol] = by_symbol.get(symbol, 0) + 1
        by_timeframe[timeframe] = by_timeframe.get(timeframe, 0) + 1
        try:
            entry, stop = float(row["entry"]), float(row.get("sl", row.get("stop_loss")))
            if entry > 0 and math.isfinite(entry) and math.isfinite(stop):
                stop_distances.append(abs(entry - stop) / entry)
        except (TypeError, ValueError, KeyError):
            continue
    active = set(by_symbol)
    correlated = []
    for pair in (correlations or {}).get("high_correlation_pairs", []):
        a, b = pair.get("symbol_a"), pair.get("symbol_b")
        if a in active and b in active:
            correlated.append({"symbol_a": a, "symbol_b": b,
                               "correlation": _finite(pair.get("correlation"))})
    pair_corr = {}
    for pair in (correlations or {}).get("high_correlation_pairs", []):
        a, b = pair.get("symbol_a"), pair.get("symbol_b")
        value = abs(_finite(pair.get("correlation")))
        pair_corr[(a, b)] = value
        pair_corr[(b, a)] = value
    raw_weights = []
    for row in rows:
        symbol = str(row.get("symbol", "unknown"))
        quality = row.get("signal_quality") or {}
        memory = row.get("market_memory") or {}
        volatility = min(0.05, max(0.005, _finite(quality.get("realized_volatility_20"), 0.01)))
        score = min(1.0, max(0.01, _finite(row.get("score"), 0.01)))
        memory_factor = 0.75 + 0.5 * min(1.0, max(0.0, _finite(memory.get("weighted_win_rate"), 0.5)))
        flags = len(quality.get("quality_flags") or [])
        peer_corr = [value for (a, b), value in pair_corr.items()
                     if a == symbol and b != symbol and b in active]
        correlation_penalty = 1.0 + (float(np.mean(peer_corr)) if peer_corr else 0.0)
        raw_weights.append((row, score / volatility * memory_factor
                            / (1.0 + 0.15 * flags) / correlation_penalty,
                            correlation_penalty))
    total_weight = sum(item[1] for item in raw_weights)
    allocation = [
        {"symbol": str(row.get("symbol", "unknown")),
         "timeframe": str(row.get("timeframe", "unknown")),
         "relative_weight_pct": float(weight / total_weight * 100.0) if total_weight else 0.0,
         "correlation_penalty": float(penalty)}
        for row, weight, penalty in raw_weights
    ]
    allocation.sort(key=lambda item: item["relative_weight_pct"], reverse=True)
    return {
        "status": "observed" if rows else "no_open_signals",
        "open_signals": len(rows),
        "distinct_symbols": len(active),
        "signals_by_symbol": by_symbol,
        "signals_by_timeframe": by_timeframe,
        "max_signals_on_one_symbol": max(by_symbol.values()) if by_symbol else 0,
        "unweighted_stop_distance_sum_pct": float(sum(stop_distances)),
        "highly_correlated_open_pairs": correlated,
        "relative_allocation_advisory": allocation,
        "allocation_note": "Relative ranking only; not an absolute USDT size or live risk budget.",
        "limitations": ["No position quantity/notional is stored; this is not monetary portfolio risk",
                       "Correlation is based on recent candle returns"]
    }


def outcome_learning_insights(samples, feature_names=None, min_class_samples=12,
                              discovery_fraction=0.70, max_features=20,
                              expected_schema_hash=None):
    """Explain winner/loser feature associations with a chronological holdout.

    Descriptive only: it never changes Champion scores, thresholds or entries.
    Associations are ranked on older data and retained only when their direction
    is reproduced on a later untouched holdout.
    """
    valid, seen = [], set()
    duplicate_samples = 0
    input_rows = [row for row in (samples or []) if isinstance(row, dict)]
    schema_excluded = 0
    if expected_schema_hash is not None:
        schema_excluded = sum(1 for row in input_rows
                              if row.get("feature_schema_hash") != expected_schema_hash)
        input_rows = [row for row in input_rows
                      if row.get("feature_schema_hash") == expected_schema_hash]
    for row in input_rows:
        sid = row.get("signal_id")
        if sid is not None and sid in seen:
            duplicate_samples += 1
            continue
        try:
            x = np.asarray(row.get("x"), dtype=np.float64).reshape(-1)
            ret = float(row.get("net_return"))
            stamp = int(row.get("entry_ts") or row.get("closed_ts") or 0)
            if not len(x) or not np.isfinite(x).all() or not math.isfinite(ret) or stamp <= 0:
                continue
            if sid is not None:
                seen.add(sid)
            valid.append((stamp, str(sid or ""), x, ret))
        except (TypeError, ValueError, OverflowError):
            continue
    valid.sort(key=lambda item: (item[0], item[1]))
    result = {
        "status": "insufficient_history", "method": "chronological_winner_loser_effect_replication",
        "input_samples": sum(1 for row in (samples or []) if isinstance(row, dict)),
        "schema_excluded_samples": schema_excluded, "valid_unique_samples": len(valid),
        "duplicate_samples": duplicate_samples,
        "discovery_samples": 0, "holdout_samples": 0, "features_checked": 0,
        "validated_associations": [], "limitations": [
            "Associations describe historical correlations, not causal effects.",
            "Only features whose direction repeats on a later chronological holdout are shown.",
            "This report is advisory and does not modify Champion decisions."
        ]
    }
    minimum = int(min_class_samples)
    if len(valid) < 2 * minimum + 10:
        return result
    widths = {}
    for _, _, x, _ in valid:
        widths[len(x)] = widths.get(len(x), 0) + 1
    width = max(widths, key=widths.get)
    valid = [row for row in valid if len(row[2]) == width]
    result["valid_unique_samples"] = len(valid)
    if len(valid) < 2 * minimum + 10:
        return result
    split = max(2 * minimum, min(len(valid) - 2 * minimum, int(len(valid) * float(discovery_fraction))))
    discovery, holdout = valid[:split], valid[split:]
    def class_arrays(rows):
        matrix = np.stack([row[2] for row in rows])
        labels = np.asarray([row[3] > 0 for row in rows], dtype=bool)
        return matrix[labels], matrix[~labels]
    win_a, loss_a = class_arrays(discovery)
    win_b, loss_b = class_arrays(holdout)
    result.update({"discovery_samples": len(discovery), "holdout_samples": len(holdout),
                   "features_checked": width, "discovery_winners": len(win_a),
                   "discovery_losers": len(loss_a), "holdout_winners": len(win_b),
                   "holdout_losers": len(loss_b)})
    if min(len(win_a), len(loss_a), len(win_b), len(loss_b)) < minimum:
        result["status"] = "holdout_needs_both_outcome_classes"
        return result
    mean_a = win_a.mean(axis=0) - loss_a.mean(axis=0)
    scale_a = np.sqrt((win_a.var(axis=0, ddof=1) + loss_a.var(axis=0, ddof=1)) / 2.0)
    mean_b = win_b.mean(axis=0) - loss_b.mean(axis=0)
    scale_b = np.sqrt((win_b.var(axis=0, ddof=1) + loss_b.var(axis=0, ddof=1)) / 2.0)
    effect_a = mean_a / np.maximum(scale_a, 1e-8)
    effect_b = mean_b / np.maximum(scale_b, 1e-8)
    names = list(feature_names or [])
    associations = []
    for index in np.argsort(np.abs(effect_a))[::-1]:
        a, b = float(effect_a[index]), float(effect_b[index])
        if not math.isfinite(a) or not math.isfinite(b) or abs(a) < 0.15 or a * b <= 0 or abs(b) < 0.10:
            continue
        associations.append({"index": int(index),
            "feature": str(names[index]) if index < len(names) else f"feature_{index}",
            "direction": "higher_in_winners" if b > 0 else "higher_in_losers",
            "discovery_effect": a, "holdout_effect": b,
            "winner_mean": float(win_b[:, index].mean()),
            "loser_mean": float(loss_b[:, index].mean()), "replicated": True})
        if len(associations) >= max(1, int(max_features)):
            break
    result["validated_associations"] = associations
    result["status"] = "validated_associations_available" if associations else "no_stable_associations"
    result["updated_at"] = datetime.now(timezone.utc).isoformat()
    return result