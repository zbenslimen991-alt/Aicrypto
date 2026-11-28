"""One bounded market scan cycle."""
import logging,math
from datetime import datetime,timezone
from config import SETTINGS
from .okx import OKXClient
from .features import build_registry,vectorize,mutate_candidates
from .patterns import detect_patterns
from .paper import create_signal,update_signal

log=logging.getLogger(__name__)

def run_cycle(state):
    cfg=SETTINGS;client=OKXClient(cfg.base_url,cfg.timeout,cfg.workers)
    symbols=client.instruments();market,errors=client.snapshot(symbols,cfg.timeframes,cfg.candle_limit)
    registry=state.get("features") or build_registry(cfg.feature_count)
    if len(registry)<cfg.feature_count:registry=build_registry(cfg.feature_count)
    state["features"]=registry
    closed=[];open_keys={(s["symbol"],s["timeframe"]) for s in state["signals"] if s["status"]=="OPEN"}
    for symbol,frames in market.items():
        for tf,candles in frames.items():
            if len(candles)<30:continue
            for pat in detect_patterns(candles,cfg.pattern_window):
                key=f"{symbol}:{tf}:{pat['name']}"
                if key not in state["patterns"]:state["patterns"].append(key)
            vector=vectorize(candles,registry)
            # Baseline warm-up scorer; learned model integration follows after enough closed labels.
            score=.5+.25*math.tanh(float(vector[0])*20)
            key=(symbol,tf)
            active=sum(x["status"]=="OPEN" for x in state["signals"])
            if key not in open_keys and score>=cfg.min_signal_score and active<cfg.max_open_signals:
                state["signals"].append(create_signal(symbol,tf,candles[-1],score,vector))
                open_keys.add(key)
            bar=candles[-1]
            for sig in state["signals"]:
                if sig["status"]=="OPEN" and sig["symbol"]==symbol and sig["timeframe"]==tf and bar["ts"]>sig["created_ts"]:
                    sample=update_signal(sig,bar,cfg.fee_rate,cfg.slippage_rate,cfg.trailing_start_progress,
                      cfg.trailing_initial_lock,cfg.trailing_step_progress,cfg.trailing_step_lock)
                    if sample:closed.append(sample)
    state.setdefault("closed_samples",[]).extend(closed)
    state["closed_samples"]=state["closed_samples"][-10000:]
    state["mutation_candidates"]=mutate_candidates(registry,cfg.mutation_batch_size)
    state["stats"].update({"cycles":state["stats"].get("cycles",0)+1,"symbols_seen":len(symbols),
      "streams_seen":sum(len(v) for v in market.values()),"errors":len(errors),
      "new_closed_signals":len(closed),"last_cycle_utc":datetime.now(timezone.utc).isoformat()})
    log.info("Cycle stats: %s",state["stats"])
    return state
