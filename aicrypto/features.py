"""3,000 deterministic feature specifications and mutation candidates."""
import math
from itertools import product
import numpy as np

BASES=("return","log_return","range_pct","body_pct","upper_wick","lower_wick","close_location",
"volume_change","volume_z","sma_distance","ema_distance","rsi","atr_pct","realized_vol","momentum",
"drawdown","high_breakout","low_breakdown","vpt","obv","trend_efficiency","candle_direction",
"gap_pct","vwap_distance","range_expansion","price_acceleration","close_rank","body_to_range","wick_imbalance","volume_momentum","range_position")
WINDOWS=(3,5,8,10,14,20,30,50,75,100)
TRANSFORMS=("raw","abs","signed_log","tanh")

# Shared cross-market model context; no symbol IDs, so the model learns transferable
# price/volume behaviour rather than memorising individual coins.
MARKET_CONTEXT_TIMEFRAMES=("5m","15m","1H","4H","1D")
MARKET_CONTEXT_FEATURE_NAMES=tuple(f"market_context_timeframe_{tf}" for tf in MARKET_CONTEXT_TIMEFRAMES)

def market_context_vector(timeframe):
    """Encode timeframe for one global model across all spot assets."""
    current=str(timeframe or "")
    return np.asarray([float(current==tf) for tf in MARKET_CONTEXT_TIMEFRAMES],dtype=np.float32)

def build_registry(target=3000):
    specs=[]
    for base,window,transform in product(BASES,WINDOWS,TRANSFORMS):
        specs.append({"id":f"{base}_{window}_{transform}","base":base,"window":window,
                      "transform":transform,"origin":"seed","status":"active"})
    ops=("mul","difference","sum","ratio","signed_max")
    i=0
    while len(specs)<target:
        left=BASES[i%len(BASES)]
        right=BASES[(i*11+7)%len(BASES)]
        window=WINDOWS[(i//len(BASES))%len(WINDOWS)]
        op=ops[(i//(len(BASES)*len(WINDOWS)))%len(ops)]
        transform=TRANSFORMS[(i//(len(BASES)*len(WINDOWS)*len(ops)))%len(TRANSFORMS)]
        specs.append({"id":f"interaction_{left}_{op}_{right}_{window}_{i}",
                      "base":left,"other":right,"operation":op,"window":window,
                      "transform":transform,"origin":"seed_interaction","status":"active"})
        i+=1
    return specs[:target]

def _rsi(c,n=14):
    d=np.diff(c[-(n+1):])
    if not len(d): return .5
    g=np.maximum(d,0).mean(); l=np.maximum(-d,0).mean()
    return 1.0 if l==0 and g>0 else (g/(g+l) if g+l else .5)

def base_values(rows):
    if len(rows)<3: return {}
    o=np.array([x["open"] for x in rows]); h=np.array([x["high"] for x in rows])
    l=np.array([x["low"] for x in rows]); c=np.array([x["close"] for x in rows])
    v=np.array([x["volume"] for x in rows]); p=max(c[-1],1e-12)
    ret=np.diff(c)/np.maximum(c[:-1],1e-12)
    tr=np.maximum(h[1:]-l[1:],np.maximum(abs(h[1:]-c[:-1]),abs(l[1:]-c[:-1])))
    typical=(h+l+c)/3; vwap=np.sum(typical[-20:]*v[-20:])/max(v[-20:].sum(),1e-12)
    bh=max(o[-1],c[-1]); bl=min(o[-1],c[-1]); rng=max(h[-1]-l[-1],1e-12)
    return {"return":c[-1]/max(c[-2],1e-12)-1,"log_return":math.log(p/max(c[-2],1e-12)),
      "range_pct":rng/p,"body_pct":(c[-1]-o[-1])/p,"upper_wick":(h[-1]-bh)/p,
      "lower_wick":(bl-l[-1])/p,"close_location":(c[-1]-l[-1])/rng,
      "volume_change":v[-1]/max(v[-2],1e-12)-1,
      "volume_z":(v[-1]-v[-20:].mean())/(v[-20:].std()+1e-12),
      "sma_distance":p/(c[-20:].mean()+1e-12)-1,"ema_distance":p/(c[-min(50,len(c)):].mean()+1e-12)-1,
      "rsi":_rsi(c),"atr_pct":tr[-14:].mean()/p,"realized_vol":ret[-20:].std(),
      "momentum":p/(c[-min(11,len(c))]+1e-12)-1,"drawdown":p/(c[-20:].max()+1e-12)-1,
      "high_breakout":p/(h[-20:].max()+1e-12)-1,"low_breakdown":p/(l[-20:].min()+1e-12)-1,
      "vpt":float(np.sum(ret[-19:]*v[-19:])) if len(ret)>=19 else 0.,
      "obv":float(np.sum(np.sign(ret[-19:])*v[-19:])) if len(ret)>=19 else 0.,
      "trend_efficiency":abs(p-c[-min(20,len(c))])/(np.abs(np.diff(c[-20:])).sum()+1e-12),
      "candle_direction":float(np.sign(c[-1]-o[-1])),"gap_pct":o[-1]/max(c[-2],1e-12)-1,
      "vwap_distance":p/(vwap+1e-12)-1,"range_expansion":rng/(np.mean(h[-20:]-l[-20:])+1e-12),
      "price_acceleration":float(np.diff(ret[-3:]).mean()) if len(ret)>=3 else 0.,
      "close_rank":(c[-1]-l[-1])/rng,"body_to_range":abs(c[-1]-o[-1])/rng,
      "wick_imbalance":((h[-1]-bh)-(bl-l[-1]))/p,
      "volume_momentum":float(np.mean(np.diff(v[-5:]))/(np.mean(v[-5:])+1e-12)),
      "range_position":(p-l[-20:].min())/(h[-20:].max()-l[-20:].min()+1e-12)}

def ensure_pattern_features(registry):
    """Append a stable candle-pattern vocabulary without changing existing feature order."""
    rows=list(registry or [])
    known={str(item.get("id")) for item in rows if isinstance(item,dict)}
    for name in ("doji_like","hammer_candidate","shooting_star_candidate",
                 "bullish_engulfing","bearish_engulfing","inside_bar","outside_bar",
                 "piercing_line","dark_cloud_cover","morning_star","evening_star",
                 "three_white_soldiers","three_black_crows"):
        feature_id="candle_pattern_"+name
        if feature_id not in known:
            rows.append({"id":feature_id,"kind":"candle_pattern","pattern":name,
                         "window":20,"origin":"candle_pattern","status":"active"})
    return rows


def vectorize(rows,registry):
    """Build core, candle-pattern, and discovered interaction features deterministically."""
    cache={}; out=[]
    try:
        from .patterns import detect_entry_patterns
        detected={item.get("name") for item in detect_entry_patterns(rows,20)}
    except Exception:
        detected=set()
    indexes={str(spec.get("id")):i for i,spec in enumerate(registry or []) if isinstance(spec,dict)}
    for index,s in enumerate(registry):
        kind=s.get("kind")
        if kind=="candle_pattern":
            x=float(str(s.get("pattern")) in detected)
        elif kind=="pattern_gate":
            li=indexes.get(str(s.get("left_feature"))); ri=indexes.get(str(s.get("right_feature")))
            if li is None or ri is None or li>=len(out) or ri>=len(out):
                x=0.0
            else:
                left_bin=int(s.get("left_bin",-1)); right_bin=int(s.get("right_bin",-1))
                left_value=float(out[li]); right_value=float(out[ri])
                left_edges=np.asarray(s.get("left_thresholds",[]),dtype=float)
                right_edges=np.asarray(s.get("right_thresholds",[]),dtype=float)
                if len(left_edges)!=2 or len(right_edges)!=2:
                    x=0.0
                else:
                    x=float(int(np.digitize(left_value,left_edges))==left_bin and
                            int(np.digitize(right_value,right_edges))==right_bin)
        else:
            n=int(s["window"])
            if n not in cache: cache[n]=base_values(rows[-n:])
            b=cache[n]; x=float(b.get(s["base"],0.))
            if s.get("other"):
                y=float(b.get(s["other"],0.)); op=s["operation"]
                if op=="mul": x=x*y
                elif op=="difference": x=x-y
                elif op=="sum": x=x+y
                elif op=="ratio": x=x/(abs(y)+1e-8)
                elif op=="signed_max": x=math.copysign(max(abs(x),abs(y)),x if abs(x)>=abs(y) else y)
            t=s.get("transform","raw")
            if t=="abs": x=abs(x)
            elif t=="signed_log": x=math.copysign(math.log1p(abs(x)),x)
            elif t=="tanh": x=math.tanh(x)
        out.append(x if math.isfinite(x) else 0.)
    return np.asarray(out,dtype=np.float32)

def mutate_candidates(registry,batch_size=50,generation=0,parents=None,stagnation=0):
    """Diverse deterministic evolution with stronger exploration after stagnation."""
    import random
    import hashlib
    if not registry:
        registry=build_registry()
    transforms=("raw","abs","signed_log","tanh")
    ops=("mul","difference","sum","ratio","signed_max")
    batch=max(0,int(batch_size)); generation=max(0,int(generation)); stagnation=max(0,int(stagnation))
    seed_material=f"{generation}:{len(registry)}:{batch}:{stagnation}"
    seed=int(hashlib.sha256(seed_material.encode()).hexdigest()[:16],16)
    rng=random.Random(seed)
    seen={(s.get("base"),s.get("other"),s.get("operation"),int(s.get("window",0)),s.get("transform")) for s in registry}
    pool=[]
    for parent in parents or []:
        if not isinstance(parent,dict):
            continue
        try:
            # A rejected candidate is useful evidence for ranking and diagnostics,
            # but its exact feature recipe must not be regenerated indefinitely.
            seen.add((parent.get("base"),parent.get("other"),parent.get("operation"),
                      int(parent.get("window",0)),parent.get("transform")))
        except (TypeError,ValueError,OverflowError):
            pass
        if parent.get("base") not in BASES or parent.get("other") not in BASES:
            continue
        if parent.get("status") not in {"validated_candidate","rejected"}:
            continue
        walk=parent.get("walk_forward") or {}
        if parent.get("status")=="rejected" and walk.get("average_return") is None:
            continue
        pool.append(parent)
    pool.sort(key=lambda p:(p.get("status")=="validated_candidate",
        float((p.get("walk_forward") or {}).get("average_return") or -1.0),
        float((p.get("walk_forward") or {}).get("profit_factor") or 0.0),
        float((p.get("walk_forward") or {}).get("auc") or 0.0)),reverse=True)
    elite=pool[:max(8,min(40,len(pool)))]
    explore_ratio=.85 if stagnation>=30 else .75 if stagnation>=20 else .65 if stagnation>=10 else .55 if stagnation>=5 else .40
    candidates=[]; attempts=0
    while len(candidates)<batch and attempts<batch*30+30:
        index=len(candidates);attempts+=1;parent=None
        if (index > 0 and rng.random()<explore_ratio) or not elite:
            base=rng.choice(BASES);other=rng.choice([v for v in BASES if v!=base])
            window=rng.choice(WINDOWS);op=rng.choice(ops);transform=rng.choice(transforms)
            origin="breakthrough_exploration" if stagnation>=30 else ("adaptive_exploration" if stagnation>=5 else "genetic_exploration")
        else:
            parent=rng.choice(elite[:max(1,min(len(elite),12 if stagnation<10 else 30))])
            base=str(parent["base"]);other=str(parent["other"])
            if rng.random()<.5:base,other=other,base
            old_window=int(parent.get("window",WINDOWS[0]))
            window=rng.choice([w for w in WINDOWS if w!=old_window] or list(WINDOWS))
            old_op=parent.get("operation","mul");op=rng.choice([v for v in ops if v!=old_op] or list(ops))
            old_transform=parent.get("transform","raw")
            transform=rng.choice([v for v in transforms if v!=old_transform] or list(transforms))
            origin="elite_recombination" if parent.get("status")=="validated_candidate" else "promising_candidate_mutation"
        signature=(base,other,op,window,transform)
        if signature in seen:continue
        seen.add(signature);token=hashlib.sha256(repr(signature).encode()).hexdigest()[:10]
        candidates.append({"id":f"mutation_g{generation}_{index}_{token}","base":base,"other":other,
            "operation":op,"window":window,"transform":transform,"origin":origin,
            "parent_id":parent.get("id") if parent else None,"generation":generation,
            "stagnation_at_generation":stagnation,"requires_walk_forward_validation":True})
    return candidates
