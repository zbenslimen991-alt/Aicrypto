"""Independent, conservative walk-forward backtests for entry-candle pattern rules."""
import math
import numpy as np
from .patterns import detect_entry_patterns


PATTERN_RULES = (
    "hammer_candidate", "shooting_star_candidate",
    "bullish_engulfing", "bearish_engulfing",
    "inside_bar", "outside_bar", "piercing_line", "dark_cloud_cover",
    "morning_star", "evening_star", "three_white_soldiers", "three_black_crows"
)


def _profit_factor(values):
    values = np.asarray(values, dtype=float)
    gains = float(values[values > 0].sum())
    losses = float(-values[values < 0].sum())
    return (999.0 if gains > 0 else 0.0) if losses <= 0 else gains / losses


def _stats(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"trades": 0, "win_rate": None, "average_return": None, "profit_factor": 0.0}
    return {"trades": int(len(values)), "win_rate": float((values > 0).mean()),
            "average_return": float(values.mean()), "profit_factor": float(_profit_factor(values))}


def _simulate_fold(candles, start, end, pattern, fee, slippage, horizon, tp_pct, sl_pct, pattern_hits=None):
    returns = []
    next_available = max(20, start)
    for index in range(max(20, start), max(20, end - 1)):
        if index < next_available or index + 1 >= end:
            continue
        names = (pattern_hits[index] if pattern_hits is not None else
                 {row.get("name") for row in detect_entry_patterns(candles[:index + 1], 20)})
        if pattern not in names:
            continue
        entry_index = index + 1
        entry_reference = float(candles[entry_index]["open"])
        if not math.isfinite(entry_reference) or entry_reference <= 0:
            continue
        entry_fill = entry_reference * (1.0 + max(0.0, slippage))
        target = entry_reference * (1.0 + tp_pct)
        stop = entry_reference * (1.0 - sl_pct)
        last_index = min(end - 1, entry_index + max(1, horizon) - 1)
        exit_reference = None
        exit_index = last_index
        for future_index in range(entry_index, last_index + 1):
            bar = candles[future_index]
            open_price = float(bar["open"])
            if float(bar["low"]) <= stop:
                exit_reference = min(stop, open_price)
                exit_index = future_index
                break
            if float(bar["high"]) >= target:
                exit_reference = target
                exit_index = future_index
                break
        if exit_reference is None:
            exit_reference = float(candles[last_index]["close"])
        exit_fill = max(0.0, exit_reference * (1.0 - max(0.0, slippage)))
        net_return = exit_fill / entry_fill - 1.0 - 2.0 * max(0.0, fee)
        if math.isfinite(net_return):
            returns.append(net_return)
        next_available = exit_index + 1
    return returns


def backtest_pattern_strategies(market, tickers=None, fee_rate=0.001,
                                slippage_rate=0.0005, max_symbols=50,
                                timeframes=("1H", "4H"), horizon=12):
    """Test fixed long-only pattern rules on three chronological, non-overlapping folds."""
    volumes = tickers or {}
    symbols = sorted(
        (symbol for symbol, frames in (market or {}).items()
         if any(tf in frames and len(frames[tf]) >= 100 for tf in timeframes)),
        key=lambda symbol: float((volumes.get(symbol) or {}).get("quote_volume_24h", 0.0)),
        reverse=True
    )[:max_symbols]
    # Detect each closed-candle pattern once per symbol/timeframe. The previous
    # implementation repeated this identical 20-bar scan for every one of the
    # 12 strategy rules, multiplying CPU work without changing backtest results.
    pattern_cache = {}
    for symbol in symbols:
        frames = market.get(symbol) or {}
        for timeframe in timeframes:
            candles = frames.get(timeframe) or []
            n = len(candles)
            if n < 100:
                continue
            hits = [set() for _ in range(n)]
            for index in range(20, n):
                hits[index] = {row.get("name") for row in
                               detect_entry_patterns(candles[:index + 1], 20)}
            pattern_cache[(symbol, timeframe)] = hits

    results = []
    for pattern in PATTERN_RULES:
        fold_returns = [[], [], []]
        for symbol in symbols:
            frames = market.get(symbol) or {}
            for timeframe in timeframes:
                candles = frames.get(timeframe) or []
                n = len(candles)
                if n < 100:
                    continue
                folds = ((int(n * .50), int(n * .65)),
                         (int(n * .65), int(n * .80)),
                         (int(n * .80), n))
                for fold_index, (start, end) in enumerate(folds):
                    fold_returns[fold_index].extend(
                        _simulate_fold(candles, start, end, pattern, fee_rate,
                                       slippage_rate, horizon, .03, .015,
                                       pattern_cache.get((symbol, timeframe)))
                    )
        fold_stats = [_stats(values) for values in fold_returns]
        all_returns = [value for values in fold_returns for value in values]
        overall = _stats(all_returns)
        enough = all(item["trades"] >= 3 for item in fold_stats) and overall["trades"] >= 15
        passed = (enough and all(item["average_return"] is not None
                                 and item["average_return"] > 0
                                 and item["profit_factor"] > 1.05 for item in fold_stats))
        results.append({
            "strategy": pattern,
            "status": "validated_candidate" if passed else ("pending_data" if not enough else "rejected"),
            "trades": overall["trades"], "win_rate": overall["win_rate"],
            "average_return": overall["average_return"], "profit_factor": overall["profit_factor"],
            "folds": fold_stats,
            "promotion": "manual_champion_comparison_required"
        })
    results.sort(key=lambda row: (row["status"] == "validated_candidate",
                                  row["average_return"] or -1.0,
                                  row["profit_factor"]), reverse=True)
    return {
        "status": "observed" if symbols else "insufficient_market_data",
        "universe_symbols": len(symbols), "timeframes": list(timeframes),
        "horizon_bars": int(horizon), "strategies": results,
        "execution_model": {"entry": "next_candle_open", "fees": "round_trip",
                            "slippage": "configured_estimate", "same_candle_priority": "stop_first",
                            "stop_gap": "adverse_open_fill"},
        "limitations": ["Universe selected by current 24h quote volume; survivorship/selection bias remains",
                        "Historical bid-ask spread, order-book depth, partial fills and latency are unavailable",
                        "Fixed 3% target and 1.5% stop; results are research candidates, not live rules"]
    }
