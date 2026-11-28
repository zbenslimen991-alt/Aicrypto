"""One bounded market scan cycle."""
import logging,math
import numpy as np
from datetime import datetime,timezone
from config import SETTINGS
from .okx import OKXClient
from .features import build_registry,vectorize,mutate_candidates
from .patterns import detect_patterns
from .paper import create_signal,update_signal
from .news import fetch_and_analyze,market_news_adjustment
from .model import DeepSignalModel

log=logging.getLogger(__name__)

def run_cycle(state):
    cfg=SETTINGS
    try:
        news_data=fetch_and_analyze()
        state["news"]=news_data["news"]
        state["economic_events"]=news_data["economic_events"]
        state["news_stats"]=news_data["news_stats"]
    except Exception as exc:
        log.exception("News ingestion failed: %s",exc)
        state.setdefault("news",[]);state.setdefault("economic_events",[])
        state.setdefault("news_stats",{})["last_error"]=str(exc)[:300]
    news_adjustment,news_features=market_news_adjustment(state.get("news",[]),state.get("economic_events",[]))
    client=OKXClient(cfg.base_url,cfg.timeout,cfg.workers)
    symbols=client.instruments();market,errors=client.snapshot(symbols,cfg.timeframes,cfg.candle_limit)
    registry=state.get("features") or build_registry(cfg.feature_count)
    if len(registry)<cfg.feature_count:registry=build_registry(cfg.feature_count)
    state["features"]=registry
    model=DeepSignalModel(len(registry)+len(news_features),layers=cfg.model_layers,width=cfg.model_width,
                          learning_rate=cfg.learning_rate)
    model_connected=model.load_state_dict(state.get("model_weights",{})) and bool(state.get("model_connected",False))
    state["model_connected"]=model_connected
    closed=[];open_keys={(s["symbol"],s["timeframe"]) for s in state["signals"] if s["status"]=="OPEN"}
    for symbol,frames in market.items():
        for tf,candles in frames.items():
            if len(candles)<30:continue
            for pat in detect_patterns(candles,cfg.pattern_window):
                key=f"{symbol}:{tf}:{pat['name']}"
                if key not in state["patterns"]:state["patterns"].append(key)
            base_vector=vectorize(candles,registry)
            # News/macro context is appended to the feature vector and stored with each signal.
            vector=np.concatenate((np.asarray(base_vector,dtype=np.float32),np.asarray(news_features,dtype=np.float32)))
            # News is deliberately a bounded adjustment; technical price structure remains dominant.
            technical_score=max(0.0,min(1.0,.5+.25*math.tanh(float(base_vector[0])*20)+news_adjustment))
            model_probability=model.predict(vector) if model_connected else None
            score=(.80*technical_score+.20*model_probability) if model_probability is not None else technical_score
            key=(symbol,tf)
            active=sum(x["status"]=="OPEN" for x in state["signals"])
            if key not in open_keys and score>=cfg.min_signal_score and active<cfg.max_open_signals:
                signal=create_signal(symbol,tf,candles[-1],score,vector)
                signal["news_context"]={"adjustment":round(news_adjustment,6),"features":news_features,
                    "model_probability":model_probability,
                    "news_items_24h":len(state.get("news",[])),"economic_events_24h":len(state.get("economic_events",[]))}
                state["signals"].append(signal)
                open_keys.add(key)
            bar=candles[-1]
            for sig in state["signals"]:
                if sig["status"]=="OPEN" and sig["symbol"]==symbol and sig["timeframe"]==tf and bar["ts"]>sig["created_ts"]:
                    sample=update_signal(sig,bar,cfg.fee_rate,cfg.slippage_rate,cfg.trailing_start_progress,
                      cfg.trailing_initial_lock,cfg.trailing_step_progress,cfg.trailing_step_lock)
                    if sample:closed.append(sample)
    state.setdefault("closed_samples",[]).extend(closed)
    state["closed_samples"]=state["closed_samples"][-10000:]

    # Train each closed signal once. Replaying the rolling history every cycle would
    # overweight old examples and corrupt the persistent feature-scaling statistics.
    trained_ids = set(state.get("model_trained_signal_ids", []))
    if model_connected and "model_trained_signal_ids" not in state:
        # Existing checkpoints predate per-signal tracking; treat their current history
        # as already consumed and learn only from subsequently closed signals.
        just_closed_ids = {str(sample.get("signal_id")) for sample in closed if sample.get("signal_id")}
        trained_ids.update(
            str(sample.get("signal_id")) for sample in state["closed_samples"]
            if sample.get("signal_id") and str(sample.get("signal_id")) not in just_closed_ids
        )
    pending = [
        sample for sample in state["closed_samples"]
        if sample.get("signal_id") and str(sample["signal_id"]) not in trained_ids
    ]
    if not model_connected and len(state["closed_samples"]) >= cfg.min_train_samples:
        # Bootstrap a fresh model from a bounded historical window exactly once.
        pending = state["closed_samples"][-1000:]
    if len(pending) >= 2:
        training = model.train_closed_samples(pending, epochs=1)
        if training.get("trained", 0):
            trained_ids.update(
                str(sample["signal_id"]) for sample in pending if sample.get("signal_id")
            )
            state["model_trained_signal_ids"] = sorted(trained_ids)[-10000:]
            state["model_weights"] = model.state_dict()
            state["model_connected"] = True
            state["model_training"] = {
                **training,
                "trained_at": datetime.now(timezone.utc).isoformat(),
                "feature_count": len(registry) + len(news_features),
                "total_closed_samples": len(state["closed_samples"]),
                "new_samples_this_cycle": len(pending),
            }
    elif model_connected:
        state["model_trained_signal_ids"] = sorted(trained_ids)[-10000:]
    state["mutation_candidates"]=mutate_candidates(registry,cfg.mutation_batch_size)
    state["stats"].update({"cycles":state["stats"].get("cycles",0)+1,"symbols_seen":len(symbols),
      "streams_seen":sum(len(v) for v in market.values()),"errors":len(errors),
      "new_closed_signals":len(closed),"news_items_24h":len(state.get("news",[])),
      "economic_events_24h":len(state.get("economic_events",[])),
      "news_sources_ok":state.get("news_stats",{}).get("successful_sources",0),
      "last_cycle_utc":datetime.now(timezone.utc).isoformat()})
    log.info("Cycle stats: %s",state["stats"])
    return state
