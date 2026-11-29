"""Evidence-based AI diagnostics, genetic feature screening, strategy attribution and risk metrics.

This module is observational: it never opens, closes, sizes or modifies paper signals.
"""
import math
from datetime import datetime, timezone
import numpy as np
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
    return {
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
        "return_volatility": float(returns.std())
    }


def model_drift(samples, registry=None, recent_window=50, baseline_window=200):
    """Detect feature-distribution drift between recent and preceding closed samples."""
    rows = [row for row in (samples or []) if isinstance(row, dict)
            and isinstance(row.get("x"), (list, tuple))]
    if len(rows) < recent_window + 30:
        return {"status": "insufficient_data", "samples": len(rows),
                "required": recent_window + 30, "drifted_features": []}
    if all(row.get("closed_ts") is not None for row in rows):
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
        names[index] = spec.get("id", f"feature_{index}")
    top = [{"index": int(i), "feature": names.get(int(i), f"feature_{int(i)}"),
            "standardized_shift": float(standardized[i])}
           for i in order[:10] if standardized[i] >= 0.5]
    drifted = int((standardized >= 1.0).sum())
    return {
        "status": "drift_detected" if drifted else "stable",
        "baseline_samples": int(len(baseline)),
        "recent_samples": int(len(recent)),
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


def _mutation_values(candidate, registry, samples):
    indexes = {}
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


def validate_mutations(registry, candidates, samples, min_samples=150):
    """Run three chronological, expanding-window tests; candidates are never auto-promoted."""
    rows = [row for row in (samples or []) if isinstance(row, dict)]
    if all(row.get("closed_ts") is not None for row in rows):
        rows.sort(key=lambda row: (int(row["closed_ts"]), str(row.get("signal_id", ""))))
    if len(rows) < min_samples:
        return [{**candidate, "status": "pending_data",
                 "walk_forward": {"status": "insufficient_data", "samples": len(rows),
                                  "required": min_samples}}
                for candidate in (candidates or [])]
    labels = np.asarray([int(row.get("label", 0)) for row in rows], dtype=int)
    returns = np.asarray([_finite(row.get("net_return")) for row in rows], dtype=float)
    output = []
    for candidate in candidates or []:
        values = _mutation_values(candidate, registry, rows)
        if values is None or not np.isfinite(values).all():
            output.append({**candidate, "status": "rejected",
                           "walk_forward": {"status": "missing_source_features"}})
            continue
        fold_returns, fold_scores, fold_labels = [], [], []
        stable_sign = True
        fold_details = []
        n = len(rows)
        for train_ratio, test_ratio in ((.50, .65), (.65, .80), (.80, 1.0)):
            train_end = int(n * train_ratio)
            test_end = min(n, max(train_end + 10, int(n * test_ratio)))
            if test_end - train_end < 10 or len(np.unique(labels[:train_end])) < 2:
                continue
            train_x = values[:train_end]
            train_y = labels[:train_end]
            corr = float(np.corrcoef(train_x, train_y)[0, 1]) if np.std(train_x) > 1e-12 else 0.0
            if not math.isfinite(corr) or abs(corr) < 1e-8:
                stable_sign = False
                continue
            direction = 1.0 if corr > 0 else -1.0
            threshold = float(np.median(direction * train_x))
            test_x = direction * values[train_end:test_end]
            test_y = labels[train_end:test_end]
            test_r = returns[train_end:test_end]
            test_corr = float(np.corrcoef(test_x, test_y)[0, 1]) if np.std(test_x) > 1e-12 else 0.0
            if not math.isfinite(test_corr) or test_corr <= 0:
                stable_sign = False
            selected = test_x >= threshold
            fold_returns.extend(test_r[selected].tolist())
            fold_scores.extend(test_x.tolist())
            fold_labels.extend(test_y.tolist())
            fold_details.append({"train_samples": train_end, "test_samples": int(len(test_x)),
                                 "selected": int(selected.sum()), "train_correlation": corr,
                                 "test_correlation": test_corr})
        pf = _profit_factor(fold_returns) if fold_returns else 0.0
        avg = float(np.mean(fold_returns)) if fold_returns else None
        try:
            auc = float(roc_auc_score(fold_labels, fold_scores)) if len(set(fold_labels)) == 2 else None
        except ValueError:
            auc = None
        accepted = (len(fold_details) == 3 and stable_sign and len(fold_returns) >= 10
                    and avg is not None and avg > 0 and pf > 1.05 and auc is not None and auc > .52)
        output.append({**candidate, "status": "validated_candidate" if accepted else "rejected",
                       "walk_forward": {"status": "passed" if accepted else "failed",
                                        "folds": fold_details, "trades": len(fold_returns),
                                        "average_return": avg, "profit_factor": pf, "auc": auc,
                                        "promotion": "manual_champion_comparison_required"}})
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
        for tag in sorted({str(item) for item in tags if item}):
            groups.setdefault(tag, []).append(_finite(row.get("net_return")))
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
            "note": "Overlapping pattern cohorts at signal entry; not isolated strategy backtests.",
            "strategies": results}


def build_ai_intelligence(samples, registry=None, training=None, mutations=None):
    risk = risk_monitor(samples)
    drift = model_drift(samples, registry)
    arena = strategy_arena(samples)
    mutation_rows = mutations or []
    validated = sum(1 for item in mutation_rows if item.get("status") == "validated_candidate")
    return {
        "risk_monitor": risk,
        "model_drift": drift,
        "strategy_arena": arena,
        "regime_performance": performance_by_regime(samples),
        "timeframe_performance": performance_by_timeframe(samples),
        "genetic_evolution": {
            "status": "walk_forward_screening" if mutation_rows else "pending",
            "candidate_count": len(mutation_rows),
            "validated_candidates": validated,
            "rejected_candidates": sum(1 for item in mutation_rows if item.get("status") == "rejected"),
            "pending_candidates": sum(1 for item in mutation_rows if item.get("status") == "pending_data"),
            "candidates": mutation_rows[:100]
        },
        "model_diagnostics": {
            "status": "available" if training else "pending",
            "selected_model": (training or {}).get("selected_model"),
            "accepted": bool((training or {}).get("accepted", False)),
            "test": (training or {}).get("test", {}),
            "data_quality": (training or {}).get("data_quality", {}),
            "explainability": (training or {}).get("explainability", {})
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


def performance_by_regime(samples):
    groups = {}
    for row in samples or []:
        regime = row.get("market_regime")
        if regime:
            groups.setdefault(str(regime), []).append(_finite(row.get("net_return")))
    result = []
    for regime, values in groups.items():
        arr = np.asarray(values, dtype=float)
        result.append({"regime": regime, "trades": int(len(arr)),
                       "win_rate": float((arr > 0).mean()),
                       "average_return": float(arr.mean()),
                       "profit_factor": float(_profit_factor(arr))})
    result.sort(key=lambda row: (row["average_return"], row["profit_factor"]), reverse=True)
    return {"status": "observed" if result else "awaiting_regime_labels", "regimes": result}


def performance_by_timeframe(samples):
    groups = {}
    for row in samples or []:
        timeframe = row.get("timeframe")
        if timeframe:
            groups.setdefault(str(timeframe), []).append(_finite(row.get("net_return")))
    result = []
    for timeframe, values in groups.items():
        arr = np.asarray(values, dtype=float)
        result.append({"timeframe": timeframe, "trades": int(len(arr)),
                       "win_rate": float((arr > 0).mean()),
                       "average_return": float(arr.mean()),
                       "profit_factor": float(_profit_factor(arr))})
    result.sort(key=lambda row: (row["average_return"], row["profit_factor"]), reverse=True)
    return {"status": "observed" if result else "awaiting_timeframe_labels", "timeframes": result}
