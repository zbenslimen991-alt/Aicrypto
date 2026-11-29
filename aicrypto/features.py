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

def vectorize(rows,registry):
    cache={}; out=[]
    for s in registry:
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
        t=s["transform"]
        if t=="abs": x=abs(x)
        elif t=="signed_log": x=math.copysign(math.log1p(abs(x)),x)
        elif t=="tanh": x=math.tanh(x)
        out.append(x if math.isfinite(x) else 0.)
    return np.asarray(out,dtype=np.float32)

def mutate_candidates(registry,batch_size=50,generation=0,parents=None):
    """Create reproducible mutations, recombining validated parents without auto-promotion."""
    if not registry:
        registry=build_registry()
    transforms=("raw","abs","signed_log","tanh")
    ops=("mul","difference","sum","ratio","signed_max")
    candidates=[]
    seed=len(registry)+max(0,int(generation))*max(1,int(batch_size))
    parent_pool=[p for p in (parents or [])
                 if p.get("status")=="validated_candidate" and p.get("base") in BASES
                 and p.get("other") in BASES]
    for i in range(max(0,int(batch_size))):
        parent=None
        if parent_pool:
            parent=parent_pool[i % len(parent_pool)]
            base=str(parent["base"])
            other=str(parent["other"])
            if i % 2:
                base,other=other,base
            parent_window=int(parent.get("window",WINDOWS[0]))
            window_index=WINDOWS.index(parent_window) if parent_window in WINDOWS else 0
            window=WINDOWS[(window_index + 1 + (i // max(1,len(parent_pool)))) % len(WINDOWS)]
            old_op=parent.get("operation","mul")
            op=ops[(ops.index(old_op) + 1 + i) % len(ops)] if old_op in ops else ops[i % len(ops)]
            old_transform=parent.get("transform","raw")
            transform=transforms[(transforms.index(old_transform) + 1 + i) % len(transforms)] if old_transform in transforms else transforms[i % len(transforms)]
        else:
            base=BASES[(seed+i*7)%len(BASES)]
            other=BASES[(seed+i*13+3)%len(BASES)]
            window=WINDOWS[(seed+i*5)%len(WINDOWS)]
            op=ops[(seed+i)%len(ops)]
            transform=transforms[(seed+i//len(ops))%len(transforms)]
        candidate={
            "id":f"mutation_g{int(generation)}_{seed+i}_{base}_{op}_{other}_{window}",
            "base":base,"other":other,"operation":op,"window":window,
            "transform":transform,"origin":"genetic_recombination" if parent else "genetic_mutation",
            "parent_id":parent.get("id") if parent else None,
            "generation":int(generation),
            "status":"candidate","requires_walk_forward_validation":True
        }
        candidates.append(candidate)
    return candidates
