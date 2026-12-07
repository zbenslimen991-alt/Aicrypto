"""Live realized-performance monitoring for the active Champion.

The monitor is observational and fail-closed for NEW entries only. Existing paper
signals continue to be managed by the normal exit engine.
"""
import math
from collections import defaultdict

from sklearn.metrics import roc_auc_score, brier_score_loss


def _number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _profit_factor(returns):
    gains = sum(value for value in returns if value > 0)
    losses = -sum(value for value in returns if value < 0)
    return gains / losses if losses > 0 else (999.0 if gains > 0 else 0.0)


def _ece(labels, probabilities, bins=10):
    if not labels:
        return None
    error = 0.0
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        selected = [
            i for i, probability in enumerate(probabilities)
            if low <= probability < high or (index == bins - 1 and probability == 1.0)
        ]
        if selected:
            confidence = sum(probabilities[i] for i in selected) / len(selected)
            observed = sum(labels[i] for i in selected) / len(selected)
            error += len(selected) / len(labels) * abs(confidence - observed)
    return error


def _summarize(rows):
    returns = [_number(row.get("net_return")) for row in rows]
    valid_returns = [value for value in returns if value is not None]
    labels = [int(value > 0) for value in valid_returns]
    probabilities = []
    probability_labels = []
    for row in rows:
        probability = _number(row.get("decision_probability", row.get("model_probability")))
        outcome = _number(row.get("net_return"))
        if probability is not None and 0.0 <= probability <= 1.0 and outcome is not None:
            probabilities.append(probability)
            probability_labels.append(int(outcome > 0))
    auc = None
    if len(set(probability_labels)) == 2:
        try:
            auc = float(roc_auc_score(probability_labels, probabilities))
        except ValueError:
            pass
    brier = (
        float(brier_score_loss(probability_labels, probabilities))
        if probability_labels else None
    )
    positive = sum(value > 0 for value in valid_returns)
    negative = sum(value < 0 for value in valid_returns)
    return {
        "trades": len(valid_returns),
        "wins": positive,
        "losses": negative,
        "win_rate": positive / len(valid_returns) if valid_returns else None,
        "average_return": sum(valid_returns) / len(valid_returns) if valid_returns else None,
        "median_return": sorted(valid_returns)[len(valid_returns) // 2] if valid_returns else None,
        "profit_factor": _profit_factor(valid_returns),
        "auc": auc,
        "brier": brier,
        "ece": _ece(probability_labels, probabilities),
        "probability_samples": len(probabilities),
    }


def build_champion_performance_monitor(signals, champion_id, *, baseline=None,
                                       rolling_window=100,
                                       minimum_global_trades=40,
                                       minimum_segment_trades=15):
    """Measure active-Champion results overall, rolling, by symbol and timeframe.

    Only closed signals explicitly attributed to the requested Champion ID are
    included. The monitor never mixes historical models or technical fallbacks.
    """
    cohort = []
    for row in signals or []:
        if not isinstance(row, dict):
            continue
        if row.get("status") != "CLOSED":
            continue
        if row.get("decision_source") != "validated_champion_model":
            continue
        if row.get("model_id") != champion_id:
            continue
        if _number(row.get("net_return")) is None:
            continue
        cohort.append(row)
    cohort.sort(key=lambda row: int(row.get("closed_ts") or row.get("created_ts") or 0))
    rolling = cohort[-max(1, int(rolling_window)):]
    overall_metrics = _summarize(cohort)
    rolling_metrics = _summarize(rolling)
    baseline = baseline if isinstance(baseline, dict) else {}
    comparison = {}
    for key in ("auc", "average_return", "profit_factor", "brier", "expected_calibration_error"):
        baseline_value = _number(baseline.get(key))
        live_value = _number(rolling_metrics.get("ece") if key == "expected_calibration_error"
                             else rolling_metrics.get(key))
        comparison[key] = {
            "test": baseline_value,
            "live_rolling": live_value,
            "delta": live_value - baseline_value
            if live_value is not None and baseline_value is not None else None,
        }

    by_symbol = defaultdict(list)
    by_timeframe = defaultdict(list)
    by_symbol_timeframe = defaultdict(list)
    for row in cohort:
        symbol = str(row.get("symbol") or "UNKNOWN")
        timeframe = str(row.get("timeframe") or "UNKNOWN")
        by_symbol[symbol].append(row)
        by_timeframe[timeframe].append(row)
        by_symbol_timeframe[symbol + "|" + timeframe].append(row)

    def segment_rows(groups, minimum):
        result = []
        for key, values in groups.items():
            metrics = _summarize(values)
            if metrics["trades"] < minimum:
                continue
            metrics["key"] = key
            metrics["degraded"] = bool(
                metrics["average_return"] is not None
                and metrics["average_return"] < 0
                and metrics["profit_factor"] < 0.90
            )
            result.append(metrics)
        return sorted(result, key=lambda item: (item["average_return"] or 0.0, item["profit_factor"]))

    reasons = []
    if rolling_metrics["trades"] >= minimum_global_trades:
        if (rolling_metrics["average_return"] is not None
                and rolling_metrics["average_return"] <= -0.001
                and rolling_metrics["profit_factor"] < 0.80):
            reasons.append("rolling_net_expectancy_and_profit_factor_degraded")
        if rolling_metrics["auc"] is not None and rolling_metrics["auc"] < 0.48:
            reasons.append("rolling_auc_below_random")
        if rolling_metrics["ece"] is not None and rolling_metrics["ece"] > 0.20:
            reasons.append("rolling_probability_calibration_degraded")

    symbols = segment_rows(by_symbol, minimum_segment_trades)
    timeframes = segment_rows(by_timeframe, minimum_segment_trades)
    symbol_timeframes = segment_rows(by_symbol_timeframe, minimum_segment_trades)
    degraded_segments = (
        [row for row in symbols if row["degraded"]]
        + [row for row in timeframes if row["degraded"]]
        + [row for row in symbol_timeframes if row["degraded"]]
    )
    return {
        "status": "degraded" if reasons else (
            "monitoring" if overall_metrics["trades"] < minimum_global_trades else "healthy"
        ),
        "pause_new_entries": bool(reasons),
        "reasons": reasons,
        "champion_model_id": champion_id,
        "cohort_trades": len(cohort),
        "rolling_window": int(rolling_window),
        "minimum_global_trades": int(minimum_global_trades),
        "minimum_segment_trades": int(minimum_segment_trades),
        "overall": overall_metrics,
        "rolling": rolling_metrics,
        "test_to_live_comparison": comparison,
        "by_symbol": symbols,
        "by_timeframe": timeframes,
        "by_symbol_timeframe": symbol_timeframes,
        "degraded_segments": degraded_segments[:50],
        "policy": {
            "new_entries_paused_only": True,
            "existing_signals_continue_to_be_managed": True,
            "rolling_loss_threshold": -0.001,
            "rolling_profit_factor_threshold": 0.80,
            "rolling_auc_floor": 0.48,
            "rolling_ece_ceiling": 0.20,
        },
    }
