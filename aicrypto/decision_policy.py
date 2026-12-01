"""Supervised strategy and analytical-level policy trained only on closed signals."""
import base64
import pickle
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestRegressor

_CACHE = {}

def _valid_rows(samples, expected_features=None, expected_schema_hash=None):
    rows=[]
    seen_ids=set()
    for row in samples or []:
        try:
            if not isinstance(row, dict):
                continue
            sid=row.get("signal_id")
            if sid is not None and sid in seen_ids:
                continue
            if sid is not None:
                seen_ids.add(sid)
            x=np.asarray(row["x"],dtype=np.float32).reshape(-1)
            ret=float(row["net_return"])
            if x.size and np.isfinite(x).all() and np.isfinite(ret):
                rows.append((row,x,ret))
        except (KeyError,TypeError,ValueError,OverflowError):
            continue
    # Old feature-schema samples can coexist in persisted history. Train each
    # head only on the dominant vector width to prevent ragged-array failures.
    if expected_schema_hash is not None:
        rows=[item for item in rows if item[0].get("feature_schema_hash")==expected_schema_hash]
    if not rows:
        return []
    widths={}
    for _,x,_ in rows:
        widths[len(x)]=widths.get(len(x),0)+1
    expected=int(expected_features) if expected_features is not None else max(widths,key=widths.get)
    return [item for item in rows if len(item[1])==expected]

def train_decision_policy(samples, expected_features=None, expected_schema_hash=None):
    """Fit expected-return strategy heads and excursion/entry-pullback regression."""
    source_samples=list(samples or [])
    rows=_valid_rows(source_samples, expected_features, expected_schema_hash)
    unique_ids=[row.get("signal_id") for row in source_samples if isinstance(row,dict) and row.get("signal_id") is not None]
    duplicate_samples=max(0,len(unique_ids)-len(set(unique_ids)))
    schema_excluded_samples=(sum(1 for row in source_samples if isinstance(row,dict)
                                 and expected_schema_hash is not None
                                 and row.get("feature_schema_hash") != expected_schema_hash))
    strategies={}
    contexts=sorted({(tag,str(row.get("timeframe") or "unknown"),
                       str(row.get("market_regime") or "unknown"))
                      for row,_,_ in rows for tag in (row.get("strategy_tags") or [])})
    for name,timeframe,regime in contexts:
        subset=[(row,x,ret) for row,x,ret in rows
                if name in (row.get("strategy_tags") or [])
                and str(row.get("timeframe") or "unknown")==timeframe
                and str(row.get("market_regime") or "unknown")==regime]
        if len(subset)<25:
            continue
        X=np.stack([x for _,x,_ in subset])
        y=np.asarray([ret for _,_,ret in subset],dtype=float)
        if len(np.unique(np.sign(y)))<2:
            continue
        model=HistGradientBoostingRegressor(max_iter=80,learning_rate=.05,max_leaf_nodes=7,
                                             l2_regularization=2.0,early_stopping=False,
                                             random_state=23)
        model.fit(X,y)
        key=f"{name}|{timeframe}|{regime}"
        strategies[key]={
            "model":base64.b64encode(pickle.dumps(model,protocol=4)).decode("ascii"),
            "samples":len(subset),"mean_return":float(y.mean()),
            "strategy":name,"timeframe":timeframe,"market_regime":regime
        }
    level_rows=[]
    for row,x,_ in rows:
        try:
            targets=[float(row["max_favorable_pct"]),float(row["max_adverse_pct"])]
            if np.isfinite(targets).all() and min(targets)>=0:
                level_rows.append((x,targets))
        except (KeyError,TypeError,ValueError,OverflowError):
            continue
    levels=None
    if len(level_rows)>=40:
        X=np.stack([x for x,_ in level_rows])
        Y=np.asarray([y for _,y in level_rows],dtype=float)
        model=RandomForestRegressor(n_estimators=80,max_depth=6,min_samples_leaf=4,
                                    random_state=29,n_jobs=1)
        model.fit(X,Y)
        levels={"model":base64.b64encode(pickle.dumps(model,protocol=4)).decode("ascii"),
                "samples":len(level_rows),"targets":["max_favorable_pct","max_adverse_pct",
                                                       "best_entry_pullback_pct"]}
    entry_timing=None
    timing_rows=[]
    for row,x,_ in rows:
        try:
            pullback=float(row["best_entry_pullback_pct"])
            if (int(row.get("entry_timing_label_version",0))==1
                    and int(row.get("entry_timing_observed_bars",0))>=12
                    and np.isfinite(pullback) and pullback>=0):
                timing_rows.append((x,pullback))
        except (KeyError,TypeError,ValueError,OverflowError):
            continue
    if len(timing_rows)>=40:
        timing_model=RandomForestRegressor(n_estimators=80,max_depth=6,min_samples_leaf=4,
                                           random_state=43,n_jobs=1)
        timing_model.fit(np.stack([x for x,_ in timing_rows]),
                         np.asarray([v for _,v in timing_rows],dtype=float))
        entry_timing={"model":base64.b64encode(pickle.dumps(timing_model,protocol=4)).decode("ascii"),
                      "samples":len(timing_rows),"horizon_bars":12,"horizon_minutes":60,
                      "label_version":1}
    heads={}
    head_status={"profitability":{"status":"insufficient_data","samples":0},
                 "expected_return":{"status":"insufficient_data","samples":0},
                 "downside_risk":{"status":"insufficient_data","samples":0},
                 "entry_timing":{"status":"insufficient_data","samples":len(timing_rows)}}
    # Diagnostic heads learn from unique, schema-compatible closed signals only.
    # They do not change live entry decisions until separately walk-forward validated.
    if len(rows)>=40:
        X=np.stack([x for _,x,_ in rows])
        returns=np.asarray([ret for _,_,ret in rows],dtype=float)
        labels=(returns>0).astype(int)
        if int(labels.sum())>=5 and int((1-labels).sum())>=5:
            classifier=HistGradientBoostingClassifier(max_iter=80,learning_rate=.05,
                max_leaf_nodes=7,l2_regularization=2.0,early_stopping=False,random_state=31)
            classifier.fit(X,labels)
            heads["profitability"]={"model":base64.b64encode(
                pickle.dumps(classifier,protocol=4)).decode("ascii"),
                "samples":len(rows),"positive_samples":int(labels.sum()),
                "negative_samples":int((1-labels).sum())}
            head_status["profitability"]={"status":"trained","samples":len(rows),
                "positive_samples":int(labels.sum()),"negative_samples":int((1-labels).sum())}
        expected=HistGradientBoostingRegressor(max_iter=80,learning_rate=.05,
            max_leaf_nodes=7,l2_regularization=2.0,early_stopping=False,random_state=37)
        expected.fit(X,returns)
        heads["expected_return"]={"model":base64.b64encode(
            pickle.dumps(expected,protocol=4)).decode("ascii"),"samples":len(rows)}
        head_status["expected_return"]={"status":"trained","samples":len(rows)}
        risk_rows=[]
        for row,x,_ in rows:
            try:
                adverse=float(row["max_adverse_pct"])
                if np.isfinite(adverse) and adverse>=0:
                    risk_rows.append((x,adverse))
            except (KeyError,TypeError,ValueError,OverflowError):
                continue
        if len(risk_rows)>=40:
            risk=HistGradientBoostingRegressor(max_iter=80,learning_rate=.05,
                max_leaf_nodes=7,l2_regularization=2.0,early_stopping=False,random_state=41)
            risk.fit(np.stack([x for x,_ in risk_rows]),
                     np.asarray([v for _,v in risk_rows],dtype=float))
            heads["downside_risk"]={"model":base64.b64encode(
                pickle.dumps(risk,protocol=4)).decode("ascii"),"samples":len(risk_rows)}
            head_status["downside_risk"]={"status":"trained","samples":len(risk_rows)}
    if entry_timing:
        head_status["entry_timing"]={"status":"trained","samples":entry_timing["samples"],
                                     "horizon_minutes":60,"label_version":1}
    return {"version":3,"input_size":(len(rows[0][1]) if rows else expected_features),
            "input_samples":len(source_samples),"trained_samples":len(rows),
            "duplicate_samples":duplicate_samples,
            "schema_incompatible_samples":schema_excluded_samples,
            "feature_schema_hash":expected_schema_hash,
            "strategies":strategies,"levels":levels,"entry_timing":entry_timing,"heads":heads,"head_status":head_status,
            "strategy_heads":len(strategies)}

def _load(encoded):
    if encoded not in _CACHE:
        _CACHE[encoded]=pickle.loads(base64.b64decode(encoded))
    return _CACHE[encoded]

def select_strategy(candidates, features, policy, samples, timeframe, regime):
    names=list(dict.fromkeys(str(x) for x in (candidates or []) if x))
    if not names:
        names=["TREND_FOLLOW","PULLBACK"] if regime in ("bullish_trend","uptrend") else ["BREAKOUT","RANGE_BOUNCE"]
    heads=(policy or {}).get("strategies") or {}
    scored=[]
    x=np.asarray(features,dtype=np.float32).reshape(1,-1)
    for name in names:
        head=heads.get(f"{name}|{timeframe}|{regime}") or heads.get(name)
        if head:
            try:
                expected=float(_load(head["model"]).predict(x)[0])
                scored.append((expected,name,"supervised_expected_return"))
                continue
            except Exception:
                pass
        matched=[float(r.get("net_return",0.0)) for r in (samples or [])
                 if name in (r.get("strategy_tags") or []) and r.get("timeframe")==timeframe
                 and (not r.get("market_regime") or r.get("market_regime")==regime)]
        if matched:
            scored.append((float(np.mean(matched)),name,"historical_mean_fallback"))
    if scored:
        expected,name,source=max(scored,key=lambda item:item[0])
        return name,source,{"expected_return":expected,"candidates_scored":len(scored)}
    return names[0],"regime_fallback",None


def predict_decision_heads(features, policy):
    """Return multi-head diagnostics without changing the live entry gate."""
    x=np.asarray(features,dtype=np.float32).reshape(1,-1)
    result={"profit_probability":None,"expected_net_return":None,
            "predicted_adverse_pct":None,"predicted_pullback_pct":None,
            "return_to_adverse_ratio":None,"available_heads":[]}
    heads=(policy or {}).get("heads") or {}
    for name,key in (("profitability","profit_probability"),
                     ("expected_return","expected_net_return"),
                     ("downside_risk","predicted_adverse_pct")):
        head=heads.get(name)
        if not head:
            continue
        try:
            model=_load(head["model"])
            if name=="profitability":
                probabilities=np.asarray(model.predict_proba(x)[0],dtype=float)
                classes=list(model.classes_)
                result[key]=float(probabilities[classes.index(1)]) if 1 in classes else 0.0
            else:
                value=float(model.predict(x)[0])
                if np.isfinite(value):
                    result[key]=max(0.0,value) if name=="downside_risk" else value
            if result[key] is not None:
                result["available_heads"].append(name)
        except Exception:
            continue
    timing_head=(policy or {}).get("entry_timing")
    if timing_head:
        try:
            value=float(_load(timing_head["model"]).predict(x)[0])
            if np.isfinite(value):
                result["predicted_pullback_pct"]=max(0.0,value)
                result["available_heads"].append("entry_timing")
        except Exception:
            pass
    adverse=result["predicted_adverse_pct"]
    expected=result["expected_net_return"]
    if adverse is not None and expected is not None:
        result["return_to_adverse_ratio"]=float(expected/max(adverse,0.001))
    result["status"]="supervised_diagnostics" if result["available_heads"] else "collecting_closed_signal_history"
    return result

def predict_levels(features, close, atr, policy, regime):
    """Predict favorable/adverse excursions and future pullback from current features."""
    x=np.asarray(features,dtype=np.float32).reshape(1,-1)
    level_head=(policy or {}).get("levels")
    predicted=None
    if level_head:
        try:
            values=np.asarray(_load(level_head["model"]).predict(x)[0],dtype=float)
            if values.size>=3 and np.isfinite(values[:3]).all():
                predicted=np.maximum(values[:3],0.0)
        except Exception:
            predicted=None
    if predicted is None:
        favorable=max(atr/close*3.0,0.006)
        adverse=max(atr/close*1.5,0.003)
        pullback=atr/close*0.15
        source="atr_fallback"
    else:
        favorable=float(predicted[0]); adverse=float(predicted[1]); pullback=float(predicted[2])
        source="supervised_excursion_model"
    # The pullback target is trained only from the first 12 confirmed 5m bars.
    timing_head=(policy or {}).get("entry_timing")
    if timing_head:
        try:
            value=float(_load(timing_head["model"]).predict(x)[0])
            if np.isfinite(value):
                pullback=float(np.clip(value,0.0,0.04))
        except Exception:
            pass
    # Bound predictions to avoid unstable extrapolation beyond observed price scales.
    favorable=float(np.clip(favorable,0.002,0.12))
    adverse=float(np.clip(adverse,0.001,0.08))
    pullback=float(np.clip(pullback,0.0,0.04))
    risk_pct=max(adverse,atr/close*0.5,0.001)
    reward_pct=max(favorable*0.75,risk_pct*1.3)
    if regime in ("high_volatility","volatile","uncertain"):
        reward_pct=max(reward_pct,risk_pct*1.5)
    preferred=close
    zone_low=close*(1.0-pullback)
    zone_high=close+atr*0.05
    return {"entry":close,"entry_zone_low":zone_low,"entry_zone_high":zone_high,
            "entry_preferred":preferred,"atr":atr,"stop_loss":close*(1-risk_pct),
            "take_profit":close*(1+reward_pct),"risk_reward":reward_pct/risk_pct,
            "risk_pct":risk_pct,"predicted_favorable_pct":favorable,
            "predicted_adverse_pct":adverse,"predicted_pullback_pct":pullback,
            "plan_source":source}
