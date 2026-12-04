"""Paper-only signal lifecycle. Stop moves monotonically in the profitable direction."""
import math
import uuid


def _finite_rate(value, default=0.0):
    try:
        rate=float(value)
        return max(0.0, min(0.99, rate)) if math.isfinite(rate) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _execution_side_cost(slippage, spread_pct):
    return min(.99, _finite_rate(slippage) + _finite_rate(spread_pct) / 2.0)


def _net_return_at_price(entry, reference_price, fee, side_cost):
    entry_fill=float(entry)*(1.0+side_cost)
    exit_fill=max(0.0,float(reference_price)*(1.0-side_cost))
    fee_rate=_finite_rate(fee)
    return (exit_fill*(1.0-fee_rate))/(entry_fill*(1.0+fee_rate))-1.0


def _price_for_net_return(entry, net_return, fee, side_cost):
    fee_rate=_finite_rate(fee)
    denominator=(1.0-side_cost)*(1.0-fee_rate)
    if denominator <= 0:
        return float("inf")
    return (float(entry)*(1.0+side_cost)*(1.0+fee_rate)*(1.0+float(net_return)))/denominator


def create_signal(symbol,timeframe,candle,score,features,tp_pct=.03,sl_pct=.015,spread_pct=0.0,
                  fee=.001,slippage=.0005,min_net_tp_pct=.04):
    entry=float(candle["close"])
    spread=max(0.0,float(spread_pct or 0.0))
    side_cost=_execution_side_cost(slippage,spread)
    planned_tp=entry*(1.0+max(0.0,float(tp_pct)))
    min_net_tp=_price_for_net_return(entry,max(.0,float(min_net_tp_pct)),fee,side_cost)
    tp=max(planned_tp,min_net_tp)
    return {"id":str(uuid.uuid4()),"symbol":symbol,"timeframe":timeframe,"created_ts":candle["ts"],
      "last_processed_ts":candle["ts"],"entry":entry,"tp":tp,
      "tp_min_net_pct":max(.0,float(min_net_tp_pct)),
      "tp_net_target_pct":max(0.0,_net_return_at_price(entry,tp,fee,side_cost)),
      "sl":entry*(1-sl_pct),"initial_sl":entry*(1-sl_pct),
      "status":"OPEN","score":float(score),"features":features.tolist() if hasattr(features,"tolist") else list(features),"entry_timing_low":entry,"entry_timing_bars":0,"entry_timing_horizon_bars":12,"entry_timing_tracking_valid":True,"high_watermark":entry,"lowest_price_seen":entry,"highest_price_seen":entry,"estimated_spread_pct":spread,"estimated_fee_rate":_finite_rate(fee),"estimated_slippage_rate":_finite_rate(slippage)}


def refresh_open_signal_levels(sig, fee=.001, slippage=.0005, min_net_tp_pct=.04,
                               start=.30, initial_lock=.01, step=.05, step_lock=.05):
    """Upgrade an already-open legacy signal to current net TP/trailing rules."""
    if sig.get("status") != "OPEN":
        return False
    entry=float(sig["entry"])
    spread=_finite_rate(sig.get("estimated_spread_pct",0.0))
    side_cost=_execution_side_cost(slippage,spread)
    fee_rate=_finite_rate(fee)
    slip_rate=_finite_rate(slippage)
    minimum=max(0.0,float(min_net_tp_pct))
    floor=_price_for_net_return(entry,minimum,fee_rate,side_cost)
    old_tp=float(sig["tp"])
    sig["tp"]=max(old_tp,floor)
    sig["tp_min_net_pct"]=minimum
    sig["estimated_fee_rate"]=fee_rate
    sig["estimated_slippage_rate"]=slip_rate
    target_net=max(0.0,_net_return_at_price(entry,sig["tp"],fee_rate,side_cost))
    high=max(float(sig.get("high_watermark",entry)),
             float(sig.get("highest_price_seen",entry)),entry)
    high_net=_net_return_at_price(entry,high,fee_rate,side_cost)
    progress=max(0.0,min(1.0,high_net/max(target_net,1e-12)))
    changed=sig["tp"] != old_tp
    sig["tp_net_target_pct"]=target_net
    if progress+1e-12>=start:
        steps=int((progress-start+1e-12)//max(step,1e-12))
        locked_net=max(0.0,float(initial_lock))+steps*max(0.0,float(step_lock))*target_net
        desired_sl=_price_for_net_return(entry,locked_net,fee_rate,side_cost)
        old_sl=float(sig["sl"])
        sig["sl"]=max(old_sl,desired_sl)
        actual_locked=max(locked_net,_net_return_at_price(entry,sig["sl"],fee_rate,side_cost))
        sig["trailing_progress_net_pct"]=high_net
        sig["trailing_progress_ratio"]=progress
        sig["trailing_locked_net_pct"]=actual_locked
        changed=changed or sig["sl"] != old_sl
    return changed


def update_signal(sig,candle,fee=.001,slippage=.0005,start=.30,initial_lock=.01,step=.05,step_lock=.05,exit_reason_override=None):
    if sig["status"]!="OPEN" or candle["ts"]<=sig.get("last_processed_ts",sig["created_ts"]):return None
    sig["last_processed_ts"]=candle["ts"]
    entry,tp=sig["entry"],sig["tp"]; distance=tp-entry
    # True timing target: lowest price during the first 12 confirmed 5m bars.
    if "entry_timing_tracking_valid" not in sig:
        # Legacy open signals cannot reconstruct their first-hour path reliably.
        sig["entry_timing_tracking_valid"]=False
        sig["entry_timing_bars"]=12
        sig["entry_timing_low"]=entry
    if sig.get("entry_timing_tracking_valid") and int(sig.get("entry_timing_bars",0))<12:
        sig["entry_timing_low"]=min(float(sig.get("entry_timing_low",entry)),float(candle["low"]))
        sig["entry_timing_bars"]=int(sig.get("entry_timing_bars",0))+1
    # First evaluate the stop that was active before this candle. A high in this
    # candle cannot retroactively trigger a newly raised trailing stop.
    old_sl=sig["sl"]
    # Track the full post-entry excursion path for future supervised level learning.
    sig["lowest_price_seen"]=min(float(sig.get("lowest_price_seen",entry)),float(candle["low"]))
    sig["highest_price_seen"]=max(float(sig.get("highest_price_seen",entry)),float(candle["high"]))
    reason=None; reference_exit=None
    half_spread=_finite_rate(sig.get("estimated_spread_pct",0.0))/2.0
    slip_rate=_finite_rate(slippage)
    # Keep the combined execution adjustment bounded while retaining a transparent
    # split between slippage and the observed half-spread on each side.
    side_cost=min(.99,slip_rate+half_spread)
    effective_slippage=min(slip_rate,side_cost)
    effective_spread=max(0.0,side_cost-effective_slippage)
    fee_rate=_finite_rate(fee)
    if candle["low"]<=old_sl:
        reason="TRAILING_STOP" if old_sl>sig["initial_sl"] else "STOP_LOSS"
        # A stop-market order can fill worse than its stop after a gap down.
        reference_exit=min(float(old_sl),float(candle.get("open",old_sl)))
    elif candle["high"]>=tp:
        reason="TAKE_PROFIT"
        reference_exit=float(tp)
    elif exit_reason_override:
        # Time-based expiry uses the confirmed 5m candle close as its observable exit.
        reason=str(exit_reason_override)
        reference_exit=float(candle["close"])
    if reason:
        # Model adverse execution on both sides, then charge fees on the actual
        # executed notionals. This is more accurate than subtracting 2*fee from
        # the price return, especially when entry/exit prices differ materially.
        entry_fill=float(entry)*(1.0+side_cost)
        exit_fill=max(0.0,float(reference_exit)*(1.0-side_cost))
        net=(exit_fill*(1.0-fee_rate))/(entry_fill*(1.0+fee_rate))-1.0
        entry_slippage_cost=effective_slippage
        exit_slippage_cost=(float(reference_exit)/float(entry))*effective_slippage
        entry_spread_cost=effective_spread
        exit_spread_cost=(float(reference_exit)/float(entry))*effective_spread
        entry_fee_cost=(entry_fill*fee_rate)/float(entry)
        exit_fee_cost=(exit_fill*fee_rate)/float(entry)
        gross=float(reference_exit)/float(entry)-1.0
        sig.update({
            "status":"CLOSED","exit_reason":reason,"exit_price":exit_fill,
            "gross_exit_price":float(reference_exit),
            "entry_fill_estimate":entry_fill,
            "fee_rate":fee_rate,"slippage_rate":slip_rate,
            "entry_slippage_cost_pct":entry_slippage_cost,
            "exit_slippage_cost_pct":exit_slippage_cost,
            "entry_spread_cost_pct":entry_spread_cost,
            "exit_spread_cost_pct":exit_spread_cost,
            "entry_fee_cost_pct":entry_fee_cost,
            "exit_fee_cost_pct":exit_fee_cost,
            "spread_cost_pct":entry_spread_cost+exit_spread_cost,
            "fee_cost_pct":entry_fee_cost+exit_fee_cost,
            "execution_cost_pct":(entry_fill-float(entry))/float(entry)+(float(reference_exit)-exit_fill)/float(entry),
            "gross_return":gross,"total_cost_pct":gross-net,
            "closed_ts":int(candle["ts"])+{"1m":60000,"3m":180000,"5m":300000,"15m":900000,"30m":1800000,"1H":3600000,"2H":7200000,"4H":14400000,"6H":21600000,"12H":43200000,"1D":86400000,"1W":604800000}.get(sig.get("monitor_timeframe","5m"),300000),"closed_ts_is_close_time":True,"net_return":net,"label":int(net>0)
        })
        entry_price=float(entry)
        sample={"x":sig["features"],"label":sig["label"],"net_return":net,"signal_id":sig["id"],"symbol":sig.get("symbol"),"strategy_selected":sig.get("strategy_selected"),"closed_ts":int(sig["closed_ts"]),"entry_ts":int(sig.get("created_ts",0)),"strategy_tags":sig.get("strategy_tags",[]),"market_regime":sig.get("market_regime"),"timeframe":sig.get("timeframe"),"max_favorable_pct":max(0.0,float(sig.get("highest_price_seen",entry))/entry_price-1.0),"max_adverse_pct":max(0.0,1.0-float(sig.get("lowest_price_seen",entry))/entry_price),"best_entry_pullback_pct":(max(0.0,1.0-float(sig.get("entry_timing_low",entry))/entry_price) if sig.get("entry_timing_tracking_valid") and int(sig.get("entry_timing_bars",0))>=12 else None),"entry_timing_label_version":1 if sig.get("entry_timing_tracking_valid") and int(sig.get("entry_timing_bars",0))>=12 else 0,"entry_timing_observed_bars":int(sig.get("entry_timing_bars",0)),"feature_schema_hash":sig.get("feature_schema_hash"),"exit_reason":sig.get("exit_reason"),"entry_price":float(entry),"entry_region":sig.get("entry_region"),"entry_range_position":sig.get("entry_range_position"),"entry_zone_low":sig.get("entry_zone_low"),"entry_zone_high":sig.get("entry_zone_high"),"entry_preferred":sig.get("entry_preferred"),"atr_at_entry":sig.get("atr_at_entry"),"predicted_pullback_pct":sig.get("predicted_pullback_pct"),"entry_timing_tracking_valid":bool(sig.get("entry_timing_tracking_valid"))}
        return sample
    high=max(sig.get("high_watermark",entry),candle["high"]); sig["high_watermark"]=high
    target_net=max(0.0,_net_return_at_price(entry,tp,fee_rate,side_cost))
    high_net=_net_return_at_price(entry,high,fee_rate,side_cost)
    progress=max(0.0,min(1.0,high_net/max(target_net,1e-12)))
    sig["tp_net_target_pct"]=target_net
    if progress+1e-12>=start:
        steps=int((progress-start+1e-12)//max(step,1e-12))
        locked_net=max(0.0,float(initial_lock))+steps*max(0.0,float(step_lock))*target_net
        desired_sl=_price_for_net_return(entry,locked_net,fee_rate,side_cost)
        sig["sl"]=max(old_sl,desired_sl)
        sig["trailing_progress_net_pct"]=high_net
        sig["trailing_progress_ratio"]=progress
        sig["trailing_locked_net_pct"]=max(locked_net,_net_return_at_price(entry,sig["sl"],fee_rate,side_cost))
    return None
