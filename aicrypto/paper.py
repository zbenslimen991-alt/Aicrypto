"""Paper-only signal lifecycle. Stop moves monotonically in the profitable direction."""
import uuid

def create_signal(symbol,timeframe,candle,score,features,tp_pct=.03,sl_pct=.015,spread_pct=0.0):
    entry=candle["close"]
    return {"id":str(uuid.uuid4()),"symbol":symbol,"timeframe":timeframe,"created_ts":candle["ts"],
      "last_processed_ts":candle["ts"],"entry":entry,"tp":entry*(1+tp_pct),
      "sl":entry*(1-sl_pct),"initial_sl":entry*(1-sl_pct),
      "status":"OPEN","score":float(score),"features":features.tolist() if hasattr(features,"tolist") else list(features),"high_watermark":entry,"lowest_price_seen":entry,"highest_price_seen":entry,"estimated_spread_pct":max(0.0,float(spread_pct or 0.0))}

def update_signal(sig,candle,fee=.001,slippage=.0005,start=.30,initial_lock=.01,step=.05,step_lock=.05):
    if sig["status"]!="OPEN" or candle["ts"]<=sig.get("last_processed_ts",sig["created_ts"]):return None
    sig["last_processed_ts"]=candle["ts"]
    entry,tp=sig["entry"],sig["tp"]; distance=tp-entry
    # First evaluate the stop that was active before this candle. A high in this
    # candle cannot retroactively trigger a newly raised trailing stop.
    old_sl=sig["sl"]
    # Track the full post-entry excursion path for future supervised level learning.
    sig["lowest_price_seen"]=min(float(sig.get("lowest_price_seen",entry)),float(candle["low"]))
    sig["highest_price_seen"]=max(float(sig.get("highest_price_seen",entry)),float(candle["high"]))
    reason=None; price=None
    half_spread=max(0.0,float(sig.get("estimated_spread_pct",0.0)))/2.0
    exit_cost=min(0.99,max(0.0,float(slippage))+half_spread)
    entry_cost=min(0.99,max(0.0,float(slippage))+half_spread)
    if candle["low"]<=old_sl:
        reason="TRAILING_STOP" if old_sl>sig["initial_sl"] else "STOP_LOSS"
        # A stop-market order can fill worse than its stop after a gap down.
        stop_fill=min(float(old_sl),float(candle.get("open",old_sl)))
        price=stop_fill*(1-exit_cost)
    elif candle["high"]>=tp:
        reason="TAKE_PROFIT"; price=tp*(1-exit_cost)
    if reason:
        # Include estimated entry and exit slippage plus both trading fees.
        entry_fill=entry*(1+entry_cost)
        net=price/entry_fill-1-2*fee
        sig.update({"status":"CLOSED","exit_reason":reason,"exit_price":price,
                    "entry_fill_estimate":entry_fill,"exit_slippage_rate":slippage,
                    "closed_ts":candle["ts"],"net_return":net,"label":int(net>0)})
        entry_price=float(entry)
        sample={"x":sig["features"],"label":sig["label"],"net_return":net,"signal_id":sig["id"],"closed_ts":int(candle["ts"]),"entry_ts":int(sig.get("created_ts",0)),"strategy_tags":sig.get("strategy_tags",[]),"market_regime":sig.get("market_regime"),"timeframe":sig.get("timeframe"),"max_favorable_pct":max(0.0,float(sig.get("highest_price_seen",entry))/entry_price-1.0),"max_adverse_pct":max(0.0,1.0-float(sig.get("lowest_price_seen",entry))/entry_price),"best_entry_pullback_pct":max(0.0,1.0-float(sig.get("lowest_price_seen",entry))/entry_price),"feature_schema_hash":sig.get("feature_schema_hash")}
        return sample
    high=max(sig.get("high_watermark",entry),candle["high"]); sig["high_watermark"]=high
    progress=max(0.,min(1.,(high-entry)/max(distance,1e-12)))
    if progress+1e-12>=start:
        steps=int((progress-start+1e-12)//step)
        sig["sl"]=max(old_sl,entry+distance*(initial_lock+steps*step_lock))
    return None
