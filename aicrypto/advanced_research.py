"""Shadow-only advanced research diagnostics for Champion.

This module is deliberately observational: it never changes candidate scores,
opens/closes signals, promotes models, or alters execution parameters.
"""
import math
from collections import defaultdict

import numpy as np


def _finite(value, default=None):
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _metrics(rows):
    values = np.asarray([_finite(row.get("net_return"), float("nan"))
                         for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"trades": 0, "win_rate": None, "average_return": None,
                "profit_factor": 0.0, "compounded_return": None,
                "max_drawdown": None}
    gains = float(values[values > 0].sum())
    losses = float(-values[values < 0].sum())
    pf = gains / losses if losses > 0 else (999.0 if gains > 0 else 0.0)
    equity = peak = 1.0
    drawdown = 0.0
    for value in values:
        equity *= 1.0 + float(value)
        peak = max(peak, equity)
        if peak > 0:
            drawdown = max(drawdown, 1.0 - equity / peak)
    return {"trades": int(len(values)),
            "win_rate": float((values > 0).mean()),
            "average_return": float(values.mean()),
            "profit_factor": float(pf),
            "compounded_return": float(np.prod(1.0 + values) - 1.0),
            "max_drawdown": float(drawdown)}


def _stamp(row):
    try:
        return int(row.get("entry_ts") or row.get("closed_ts") or 0)
    except (TypeError, ValueError, OverflowError):
        return 0


def _chronological(rows):
    return sorted(rows, key=lambda row: (_stamp(row), str(row.get("signal_id") or "")))


def regime_expert_report(samples, decision_policy=None, min_samples=30):
    """Audit existing strategy/timeframe/regime experts on a later holdout.

    The strategy heads are already trained elsewhere. This report measures their
    associated closed-signal cohorts without fitting or promoting a new model.
    """
    groups = defaultdict(list)
    valid = []
    for row in samples or []:
        if not isinstance(row, dict):
            continue
        ret = _finite(row.get("net_return"))
        if ret is None:
            continue
        clean = dict(row)
        clean["_research_return"] = ret
        valid.append(clean)
        strategy_tags = row.get("strategy_tags") or []
        if isinstance(strategy_tags, str):
            strategy_tags = [strategy_tags]
        timeframe = str(row.get("timeframe") or "unknown")
        regime = str(row.get("market_regime") or "unknown")
        for strategy in sorted({str(x) for x in strategy_tags if x}):
            groups[(strategy, timeframe, regime)].append(clean)

    heads = (decision_policy or {}).get("strategies") or {}
    results = []
    for (strategy, timeframe, regime), rows in groups.items():
        rows = _chronological(rows)
        if len(rows) < int(min_samples):
            continue
        split = max(1, min(len(rows) - 1, int(len(rows) * 0.70)))
        holdout = rows[split:]
        holdout_start = _stamp(rows[split])
        baseline = [row for row in valid
                    if str(row.get("timeframe") or "unknown") == timeframe
                    and str(row.get("market_regime") or "unknown") == regime
                    and _stamp(row) >= holdout_start]
        baseline = _chronological(baseline)
        expert_metrics = _metrics(holdout)
        baseline_metrics = _metrics(baseline)
        key = f"{strategy}|{timeframe}|{regime}"
        has_head = key in heads
        enough_holdout = expert_metrics["trades"] >= 8
        better = bool(enough_holdout
                      and expert_metrics["average_return"] is not None
                      and baseline_metrics["average_return"] is not None
                      and expert_metrics["average_return"] > baseline_metrics["average_return"]
                      and expert_metrics["profit_factor"] >= baseline_metrics["profit_factor"])
        results.append({
            "strategy": strategy, "timeframe": timeframe, "market_regime": regime,
            "samples": len(rows), "train_samples": split,
            "holdout": expert_metrics, "same_context_baseline": baseline_metrics,
            "existing_supervised_head": bool(has_head),
            "status": "research_candidate" if better else
                      "not_yet_validated" if enough_holdout else "insufficient_holdout",
            "promotion": "forbidden_shadow_report_only"
        })
    results.sort(key=lambda item: (
        item["status"] == "research_candidate",
        item["holdout"].get("average_return") if item["holdout"].get("average_return") is not None else -999,
        item["holdout"].get("profit_factor", 0.0)), reverse=True)
    policy_validation = (decision_policy or {}).get("walk_forward_validation") or {}
    return {
        "status": "observed" if results else "insufficient_regime_strategy_history",
        "method": "existing_strategy_heads_plus_chronological_cohort_holdout",
        "existing_supervised_strategy_heads": len(heads),
        "walk_forward_policy_status": policy_validation.get("status", "unavailable"),
        "experts": results[:100],
        "limitations": [
            "Strategy cohorts are observational and may overlap.",
            "Cohort holdout is not a substitute for an isolated strategy backtest.",
            "No expert can change Champion decisions or promote itself."
        ]
    }


def candidate_uncertainty_report(watchlist, drift=None, max_items=100):
    """Expose disagreement between Champion and existing auxiliary heads."""
    output = []
    for row in (watchlist or [])[:max_items]:
        diagnostics = row.get("multi_head_diagnostics") or {}
        champion_p = _finite(row.get("model_probability"))
        auxiliary_p = _finite(diagnostics.get("profit_probability"))
        expected = _finite(diagnostics.get("expected_net_return"))
        adverse = _finite(diagnostics.get("predicted_adverse_pct"))
        disagreement = (abs(champion_p - auxiliary_p)
                        if champion_p is not None and auxiliary_p is not None else None)
        conflicts = []
        if (auxiliary_p is not None and expected is not None
                and ((auxiliary_p >= 0.5 and expected < 0)
                     or (auxiliary_p < 0.5 and expected > 0))):
            conflicts.append("profit_probability_vs_expected_return")
        if disagreement is not None and disagreement >= 0.20:
            conflicts.append("champion_vs_auxiliary_probability")
        if expected is not None and expected <= 0:
            conflicts.append("non_positive_expected_net_return")
        ratio = _finite(diagnostics.get("return_to_adverse_ratio"))
        if ratio is not None and ratio < 1.0:
            conflicts.append("expected_return_below_predicted_adverse_risk")
        has_uncertainty_evidence = (champion_p is not None and auxiliary_p is not None
                                    and expected is not None)
        level = ("unavailable" if not has_uncertainty_evidence else
                 "high" if len(conflicts) >= 2 or disagreement is not None and disagreement >= 0.30 else
                 "moderate" if conflicts or disagreement is not None and disagreement >= 0.15 else "low")
        output.append({
            "symbol": row.get("symbol"), "timeframe": row.get("timeframe"),
            "champion_probability": champion_p, "auxiliary_profit_probability": auxiliary_p,
            "expected_net_return": expected, "predicted_adverse_pct": adverse,
            "return_to_adverse_ratio": ratio, "probability_disagreement": disagreement,
            "uncertainty": level, "conflicts": conflicts,
            "advisory_only": True
        })
    counts = {level: sum(item["uncertainty"] == level for item in output)
              for level in ("low", "moderate", "high", "unavailable")}
    drift_status = (drift or {}).get("outcome_drift", {}).get("status", "unknown")
    return {"status": "observed" if output else "no_candidates",
            "candidate_count": len(output), "uncertainty_counts": counts,
            "outcome_drift_status": drift_status, "candidates": output,
            "live_entry_gate_changed": False}


def diversification_advisory(watchlist, correlations=None, limit=10,
                             max_abs_correlation=0.85):
    """Build a diversified research shortlist without replacing live top-ten ranking."""
    ranked = sorted((row for row in (watchlist or [])
                     if isinstance(row, dict) and row.get("symbol")),
                    key=lambda row: _finite(row.get("score"), -1e9), reverse=True)
    pairs = {}
    for pair in (correlations or {}).get("high_correlation_pairs", []):
        a, b = pair.get("symbol_a"), pair.get("symbol_b")
        value = _finite(pair.get("correlation"))
        if a and b and value is not None:
            pairs[(str(a), str(b))] = abs(value)
            pairs[(str(b), str(a))] = abs(value)
    chosen, skipped = [], []
    used = set()
    for original_rank, row in enumerate(ranked, start=1):
        symbol = str(row["symbol"])
        if symbol in used:
            continue
        related = [(item["symbol"], pairs.get((symbol, item["symbol"]), 0.0))
                   for item in chosen]
        strongest = max((value for _, value in related), default=0.0)
        if strongest >= float(max_abs_correlation):
            skipped.append({"symbol": symbol, "reason": "high_correlation_with_advisory_selection",
                            "correlation": strongest,
                            "related_to": max(related, key=lambda item: item[1])[0]})
            continue
        chosen.append({"symbol": symbol, "timeframe": row.get("timeframe"),
                       "score": _finite(row.get("score")),
                       "model_probability": _finite(row.get("model_probability")),
                       "rank_in_existing_watchlist": original_rank})
        used.add(symbol)
        if len(chosen) >= max(1, int(limit)):
            break
    return {
        "status": "observed" if ranked else "no_candidates",
        "method": "greedy_correlation_aware_research_shortlist",
        "existing_live_ranking_unchanged": True,
        "live_top_ten_replaced": False,
        "max_abs_correlation": float(max_abs_correlation),
        "advisory_selection": chosen, "correlation_skips": skipped,
        "candidates_examined": len(ranked)
    }


def execution_realism_audit(samples, execution_signals=None):
    """Audit realized execution costs and exit outcomes from stored paper records."""
    signal_rows = [row for row in (execution_signals or [])
                   if isinstance(row, dict) and row.get("status") == "CLOSED"]
    rows = signal_rows if signal_rows else [row for row in (samples or []) if isinstance(row, dict)]
    cost_values, gross_values, net_values, paired_costs = [], [], [], []
    by_exit = defaultdict(list)
    missing_cost = 0
    for row in rows:
        net = _finite(row.get("net_return"))
        gross = _finite(row.get("gross_return"))
        cost = _finite(row.get("total_cost_pct"))
        if net is not None:
            net_values.append(net)
        if gross is not None:
            gross_values.append(gross)
        if cost is not None:
            cost_values.append(cost)
        elif net is not None and gross is not None:
            cost = gross - net
            cost_values.append(cost)
        else:
            missing_cost += 1
        if net is not None and gross is not None:
            paired_costs.append(gross - net)
        reason = str(row.get("exit_reason") or "unknown")
        if net is not None:
            by_exit[reason].append(net)
    cost_array = np.asarray(cost_values, dtype=float)
    result = {
        "status": "observed" if rows else "awaiting_closed_signals",
        "closed_samples": len(rows), "samples_with_cost_data": len(cost_values),
        "samples_missing_cost_data": missing_cost,
        "average_execution_cost_pct": float(cost_array.mean()) if len(cost_array) else None,
        "median_execution_cost_pct": float(np.median(cost_array)) if len(cost_array) else None,
        "average_gross_return": float(np.mean(gross_values)) if gross_values else None,
        "average_net_return": float(np.mean(net_values)) if net_values else None,
        "cost_impact_on_average_return": (
            float(np.mean(paired_costs)) if paired_costs else None),
        "execution_source": "closed_signal_records" if signal_rows else "closed_sample_fallback",
        "exit_outcomes": {name: _metrics([{"net_return": value} for value in values])
                          for name, values in sorted(by_exit.items())},
        "execution_assumptions": {
            "paper_execution_only": True, "fees_and_slippage": "stored_actualized_estimates",
            "same_candle_stop_priority": "stop_first",
            "stop_gap_fill": "adverse_open_fill",
            "partial_fills_and_order_book_queue": "not_available_in_historical_records"
        },
        "limitations": [
            "This audit cannot reconstruct historical order-book depth or latency.",
            "No execution parameter is changed by this report."
        ]
    }
    return result


def segment_stability_report(samples, min_samples=12):
    """Show weak symbol/timeframe/regime cohorts without triggering automatic changes."""
    dimensions = ("symbol", "timeframe", "market_regime")
    output = {}
    for dimension in dimensions:
        groups = defaultdict(list)
        for row in samples or []:
            if not isinstance(row, dict) or not row.get(dimension):
                continue
            if _finite(row.get("net_return")) is not None:
                groups[str(row[dimension])].append(row)
        cohorts = []
        for name, rows in groups.items():
            if len(rows) < int(min_samples):
                continue
            metric = _metrics(_chronological(rows))
            cohorts.append({dimension: name, **metric,
                            "status": "weak_observed" if metric["average_return"] < 0
                                      or metric["profit_factor"] < 1.0 else "positive_observed"})
        cohorts.sort(key=lambda item: (item["average_return"], item["profit_factor"]))
        output[dimension] = cohorts[:50]
    return {"status": "observed" if any(output.values()) else "insufficient_segment_history",
            "minimum_samples_per_segment": int(min_samples), "segments": output,
            "automatic_degradation_action_changed": False}


def level_and_entry_research(samples, decision_policy=None):
    """Report readiness of existing excursion and smart-entry supervised heads."""
    valid = [row for row in (samples or []) if isinstance(row, dict)]
    favorable = sum(1 for row in valid if _finite(row.get("max_favorable_pct")) is not None)
    adverse = sum(1 for row in valid if _finite(row.get("max_adverse_pct")) is not None)
    def valid_timing_label(row):
        try:
            return (int(row.get("entry_timing_label_version", 0) or 0) == 1
                    and _finite(row.get("best_entry_pullback_pct")) is not None
                    and int(row.get("entry_timing_observed_bars", 0) or 0) >= 12)
        except (TypeError, ValueError, OverflowError):
            return False
    timing = sum(1 for row in valid if valid_timing_label(row))
    policy = decision_policy or {}
    return {
        "status": "observed" if valid else "awaiting_closed_samples",
        "excursion_samples": {"favorable": favorable, "adverse": adverse},
        "valid_smart_entry_labels": timing,
        "existing_levels_head_samples": int((policy.get("levels") or {}).get("samples", 0) or 0),
        "existing_entry_timing_head_samples": int((policy.get("entry_timing") or {}).get("samples", 0) or 0),
        "entry_timing_walk_forward": ((policy.get("walk_forward_validation") or {}).get("heads") or {}).get("entry_timing", {}),
        "exit_path_ordering_available": False,
        "limitation": "MFE/MAE alone cannot establish whether TP or SL was touched first; do not optimize exits from unordered excursions."
    }


def build_advanced_research(samples, watchlist=None, correlations=None,
                            decision_policy=None, drift=None, evolution=None,
                            execution_signals=None):
    """Compose read-only research diagnostics; never feeds a live decision."""
    return {
        "version": 1,
        "operating_mode": "shadow_research_only",
        "live_decisions_modified": False,
        "champion_authority_modified": False,
        "regime_experts": regime_expert_report(samples, decision_policy),
        "candidate_uncertainty": candidate_uncertainty_report(watchlist, drift),
        "portfolio_diversification": diversification_advisory(watchlist, correlations),
        "execution_realism": execution_realism_audit(samples, execution_signals),
        "entry_exit_learning": level_and_entry_research(samples, decision_policy),
        "segment_stability": segment_stability_report(samples),
        "genetic_evolution": {
            "existing_status": evolution or {},
            "promotion_requires_existing_independent_validation": True
        }
    }


def counterfactual_opportunity_shortlist(candidates, open_symbols=None, selected=None,
                                         top_n=10, limit=5):
    """Select a bounded shadow cohort from Champion-approved ranks below live top-N.

    These opportunities are observational only: callers must keep their ledger
    separate from live open-symbol and pending-entry guards.
    """
    blocked = set(open_symbols or ())
    blocked.update(str(row.get("symbol")) for row in (selected or []) if row.get("symbol"))
    ranked = sorted((row for row in (candidates or [])
                     if isinstance(row, dict)
                     and row.get("decision_source") == "validated_champion_model"
                     and not row.get("_shadow_only")),
                    key=lambda row: float(row.get("score") or 0.0), reverse=True)
    result = []
    seen = set()
    frozen_top_n = max(0, int(top_n))
    for rank, row in enumerate(ranked, start=1):
        if rank <= frozen_top_n:
            if row.get("symbol"):
                blocked.add(str(row.get("symbol")))
            continue
        if row.get("decision_source") != "validated_champion_model" or row.get("_shadow_only"):
            continue
        symbol = str(row.get("symbol") or "")
        if not symbol or symbol in blocked or symbol in seen:
            continue
        seen.add(symbol)
        result.append({**row, "_counterfactual_rank": rank})
        if len(result) >= max(0, int(limit)):
            break
    return result
