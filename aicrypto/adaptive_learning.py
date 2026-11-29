"""Conservative adaptive monitoring for strategy cohorts."""
import math
from collections import defaultdict
import numpy as np


def _stats(values):
    a = np.asarray(values, dtype=float)
    if not len(a):
        return {"samples": 0, "average_return": None, "win_rate": None, "profit_factor": None}
    gains = float(a[a > 0].sum())
    losses = float(-a[a < 0].sum())
    return {"samples": int(len(a)), "average_return": float(a.mean()),
            "win_rate": float((a > 0).mean()),
            "profit_factor": float(gains / losses) if losses > 0 else (999.0 if gains > 0 else 0.0)}


def build_adaptive_learning(samples, min_recent=20, min_baseline=30,
                            recent_window=30, baseline_window=90):
    """Compare recent outcomes with a disjoint chronological baseline per cohort."""
    cohorts, seen = defaultdict(list), set()
    input_samples = sum(1 for row in (samples or []) if isinstance(row, dict))
    duplicate_samples = 0
    invalid_samples = 0
    valid_unique_samples = 0
    samples_without_strategy = 0
    for row in samples or []:
        if not isinstance(row, dict):
            continue
        sid = row.get("signal_id")
        if sid and sid in seen:
            duplicate_samples += 1
            continue
        try:
            ret, entry_ts, closed_ts = float(row["net_return"]), int(row["entry_ts"]), int(row["closed_ts"])
            if not math.isfinite(ret) or entry_ts <= 0 or closed_ts < entry_ts:
                invalid_samples += 1
                continue
            if sid:
                seen.add(sid)
            valid_unique_samples += 1
            tags = set(str(x) for x in (row.get("strategy_tags") or []) if x)
            if not tags:
                samples_without_strategy += 1
            for strategy in tags:
                key = (strategy, str(row.get("timeframe") or "unknown"),
                       str(row.get("market_regime") or "unknown"))
                cohorts[key].append((entry_ts, closed_ts, ret, str(sid or "")))
        except (KeyError, TypeError, ValueError, OverflowError):
            invalid_samples += 1
            continue

    results = []
    for (strategy, timeframe, regime), rows in cohorts.items():
        rows.sort(key=lambda x: (x[0], x[1], x[3]))
        recent = rows[-recent_window:]
        end = len(rows) - len(recent)
        baseline = rows[max(0, end - baseline_window):end]
        recent_stats, baseline_stats = _stats([r[2] for r in recent]), _stats([r[2] for r in baseline])
        item = {"strategy": strategy, "timeframe": timeframe, "market_regime": regime,
                "recent": recent_stats, "baseline": baseline_stats, "advisory_weight": 1.0}
        if len(recent) < min_recent or len(baseline) < min_baseline:
            item["status"] = "collecting_history"
        else:
            scale = max(float(np.std([r[2] for r in baseline])), 1e-5)
            shift = (recent_stats["average_return"] - baseline_stats["average_return"]) / scale
            item["standardized_return_shift"] = float(shift)
            item["advisory_weight"] = float(np.clip(1.0 + 0.15 * math.tanh(shift), 0.85, 1.15))
            item["status"] = "performance_degraded" if shift < -0.5 else (
                "performance_improved" if shift > 0.5 else "stable")
        results.append(item)
    results.sort(key=lambda x: (x["status"] == "collecting_history", x["advisory_weight"]))
    return {"version": 2, "status": "observed" if results else "insufficient_history",
            "input_samples": input_samples,
            "valid_unique_samples": valid_unique_samples,
            "duplicate_samples": duplicate_samples,
            "invalid_samples": invalid_samples,
            "samples_without_strategy": samples_without_strategy,
            "samples_in_cohorts": sum(len(rows) for rows in cohorts.values()),
            "cohorts": len(results),
            "degraded_cohorts": sum(x["status"] == "performance_degraded" for x in results),
            "improved_cohorts": sum(x["status"] == "performance_improved" for x in results),
            "cohort_results": results,
            "policy": "advisory_only_no_signal_or_champion_gating",
            "windows": {"recent": recent_window, "baseline": baseline_window,
                        "minimum_recent": min_recent, "minimum_baseline": min_baseline}}
