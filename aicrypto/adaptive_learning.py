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
            raw_tags = row.get("strategy_tags") or []
            if isinstance(raw_tags, str):
                raw_tags = [raw_tags]
            tags = set(str(x).strip() for x in raw_tags if x and str(x).strip())
            # Older closed signals may predate strategy_tags. Recover the cohort
            # from the persisted selected strategy before using an explicit
            # unclassified bucket; never silently drop a valid closed outcome.
            fallback = row.get("strategy_selected") or row.get("strategy")
            if not tags and fallback:
                tags = {str(fallback).strip()}
            if not tags:
                tags = {"UNCLASSIFIED"}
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



def build_entry_learning(samples, min_cohort=8):
    """Learn stop-loss concentration by asset, timeframe and normalized entry region."""
    groups = defaultdict(list)
    input_count = 0
    valid_count = 0
    seen = set()
    stop_reasons = {"STOP_LOSS", "SL_HIT", "STOP_LOSS_HIT", "TRAILING_STOP"}
    for row in samples or []:
        if not isinstance(row, dict):
            continue
        input_count += 1
        sid = row.get("signal_id")
        if sid and sid in seen:
            continue
        try:
            ret = float(row["net_return"])
            symbol = str(row.get("symbol") or "").strip()
            timeframe = str(row.get("timeframe") or "unknown")
            if not math.isfinite(ret) or not symbol:
                continue
            if sid:
                seen.add(sid)
            valid_count += 1
            reason = str(row.get("exit_reason") or "").upper()
            stop_hit = reason in stop_reasons
            region = str(row.get("entry_region") or "unknown")
            base = (symbol, timeframe, "all")
            groups[base].append((ret, stop_hit, reason))
            if region != "unknown":
                groups[(symbol, timeframe, region)].append((ret, stop_hit, reason))
        except (KeyError, TypeError, ValueError, OverflowError):
            continue

    cohorts = []
    for (symbol, timeframe, region), rows in groups.items():
        returns = [x[0] for x in rows]
        stop_count = sum(1 for x in rows if x[1])
        stop_rate = stop_count / len(rows)
        avg_return = float(np.mean(returns))
        gains = sum(x for x in returns if x > 0)
        losses = -sum(x for x in returns if x < 0)
        pf = float(gains / losses) if losses > 0 else (999.0 if gains > 0 else 0.0)
        enough = len(rows) >= max(1, int(min_cohort))
        degraded = bool(enough and stop_rate >= 0.60 and avg_return < 0.0)
        severity = max(0.0, min(1.0, (stop_rate - 0.50) / 0.40)) if degraded else 0.0
        # Ranking penalty is deliberately bounded; it is not a hard blacklist.
        score_multiplier = float(max(0.78, 1.0 - 0.22 * severity))
        pullback_multiplier = float(min(1.50, 1.0 + 2.0 * (1.0 - score_multiplier)))
        cohorts.append({
            "symbol": symbol, "timeframe": timeframe, "entry_region": region,
            "samples": len(rows), "stop_loss_hits": stop_count,
            "stop_loss_rate": stop_rate, "average_net_return": avg_return,
            "profit_factor": pf, "status": "repeated_stop_loss_area" if degraded
                else ("collecting_history" if not enough else "stable_or_profitable"),
            "score_multiplier": score_multiplier if degraded else 1.0,
            "pullback_multiplier": pullback_multiplier if degraded else 1.0
        })
    cohorts.sort(key=lambda x: (x["status"] != "repeated_stop_loss_area",
                               -x["samples"], x["stop_loss_rate"]))
    return {
        "version": 1, "status": "observed" if cohorts else "insufficient_history",
        "input_samples": input_count, "valid_samples": valid_count,
        "minimum_samples_per_cohort": max(1, int(min_cohort)),
        "stop_loss_definition": sorted(stop_reasons),
        "repeated_stop_loss_areas": sum(x["status"] == "repeated_stop_loss_area" for x in cohorts),
        "cohorts": cohorts,
        "policy": "bounded_ranking_penalty_and_deeper_smart_entry_zone_no_hard_blacklist"
    }


def entry_learning_adjustment(report, symbol, timeframe, entry_region="unknown"):
    """Return conservative adjustments using matching historical loss cohorts."""
    matches = []
    for row in (report or {}).get("cohorts", []):
        if row.get("symbol") != symbol or row.get("timeframe") != timeframe:
            continue
        if row.get("entry_region") == "all" or (
                entry_region != "unknown" and row.get("entry_region") == entry_region):
            matches.append(row)
    degraded = [x for x in matches if x.get("status") == "repeated_stop_loss_area"]
    if not degraded:
        return {"applied": False, "score_multiplier": 1.0,
                "pullback_multiplier": 1.0, "matched_cohorts": matches}
    worst = min(degraded, key=lambda x: float(x.get("score_multiplier", 1.0)))
    return {
        "applied": True,
        "score_multiplier": min(float(x.get("score_multiplier", 1.0)) for x in degraded),
        "pullback_multiplier": max(float(x.get("pullback_multiplier", 1.0)) for x in degraded),
        "matched_cohorts": degraded,
        "reason": "Repeated stop-losses and negative net return in this asset/timeframe/entry region"
    }


def strategy_learning_adjustment(report, strategies, timeframe, market_regime="unknown"):
    """Bounded ranking feedback from validated historical strategy cohorts.

    This never changes Champion probability or its acceptance threshold; it only
    adjusts the ordering of candidates that Champion has already approved.
    """
    names = sorted({str(x).strip() for x in (strategies or []) if x and str(x).strip()})
    if not names:
        return {"applied": False, "score_multiplier": 1.0, "matched_cohorts": [],
                "reason": "no_detected_strategy"}
    tf = str(timeframe or "unknown")
    regime = str(market_regime or "unknown")
    rows = (report or {}).get("cohort_results", [])
    matched = [
        row for row in rows
        if row.get("strategy") in names
        and str(row.get("timeframe") or "unknown") == tf
        and str(row.get("market_regime") or "unknown") == regime
        and row.get("status") in {"stable", "performance_improved", "performance_degraded"}
        and int((row.get("recent") or {}).get("samples") or 0) >= 20
        and int((row.get("baseline") or {}).get("samples") or 0) >= 30
    ]
    if not matched:
        return {"applied": False, "score_multiplier": 1.0, "matched_cohorts": [],
                "reason": "no_validated_strategy_cohort"}
    weights = [float(np.clip(row.get("advisory_weight", 1.0), 0.85, 1.15))
               for row in matched]
    multiplier = float(np.clip(sum(weights) / len(weights), 0.90, 1.10))
    return {"applied": True, "score_multiplier": multiplier,
            "matched_cohorts": matched, "strategies": names,
            "timeframe": tf, "market_regime": regime,
            "reason": "validated_recent_vs_baseline_strategy_performance"}
