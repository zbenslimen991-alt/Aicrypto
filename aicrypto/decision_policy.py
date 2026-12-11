"""Supervised strategy and analytical-level policy trained only on closed signals."""
import base64
import pickle
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import roc_auc_score, brier_score_loss, mean_absolute_error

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


def _walk_forward_validation(rows, min_train=40, min_test=10, gap_ms=4*60*60*1000):
    """Chronological 60/20/20 validation with a four-hour close-to-next-entry embargo."""
    ordered=[]
    for row,x,ret in rows:
        try:
            entry=int(row.get("entry_ts") or 0)
            closed=int(row.get("closed_ts") or 0)
            if entry>0 and closed>=entry:
                ordered.append((row,x,ret,entry,closed))
        except (TypeError,ValueError,OverflowError):
            continue
    ordered.sort(key=lambda item:(item[3],str(item[0].get("signal_id",""))))
    n=len(ordered)
    required_heads=("profitability","expected_return","downside_risk","entry_timing")
    result={"status":"insufficient_temporal_data","method":"purged_chronological_60_20_20",
            "gap_hours":4,"samples":n,"train_samples":0,"tune_samples":0,"test_samples":0,
            "heads":{},"validated_heads":[],"all_heads_validated":False,
            "head_status":{name:{"status":"not_evaluated","validated":False,
                "reason_code":"insufficient_temporal_data"} for name in required_heads}}
    if n < min_train+min_test+10:
        return result
    train_end=max(min_train,int(n*.60))
    tune_end=max(train_end+5,int(n*.80))
    tune_end=min(tune_end,n-min_test)
    train_raw=ordered[:train_end]
    tune_raw=ordered[train_end:tune_end]
    test_raw=ordered[tune_end:]
    if not tune_raw or not test_raw:
        return result
    tune_start=min(item[3] for item in tune_raw)
    train=[item for item in train_raw if item[4] <= tune_start-gap_ms]
    test_start=min(item[3] for item in test_raw)
    tune=[item for item in tune_raw if item[4] <= test_start-gap_ms]
    test=test_raw
    result.update({"train_samples":len(train),"tune_samples":len(tune),
                   "test_samples":len(test),"train_to_tune_gap_ms":
                   tune_start-max((item[4] for item in train),default=0),
                   "tune_to_test_gap_ms":
                   test_start-max((item[4] for item in tune),default=0)})
    if len(train)<min_train or len(tune)<5 or len(test)<min_test:
        reason=("insufficient_after_temporal_embargo" if len(train)<min_train or len(tune)<5
                else "insufficient_test_samples")
        result["head_status"]={name:{"status":"not_evaluated","validated":False,
            "reason_code":reason} for name in required_heads}
        return result
    X=np.stack([item[1] for item in train])
    y=np.asarray([item[2] for item in train],dtype=float)
    Xtu=np.stack([item[1] for item in tune])
    ytu=np.asarray([item[2] for item in tune],dtype=float)
    Xt=np.stack([item[1] for item in test])
    yt=np.asarray([item[2] for item in test],dtype=float)
    metrics={}
    labels=(y>0).astype(int)
    tune_labels=(ytu>0).astype(int)
    test_labels=(yt>0).astype(int)
    if (len(np.unique(labels))==2 and len(np.unique(tune_labels))==2
            and len(np.unique(test_labels))==2):
        model=HistGradientBoostingClassifier(max_iter=80,learning_rate=.05,
            max_leaf_nodes=7,l2_regularization=2.0,early_stopping=False,random_state=101)
        model.fit(X,labels)
        class_index=list(model.classes_).index(1)
        tune_probs=model.predict_proba(Xtu)[:,class_index]
        probs=model.predict_proba(Xt)[:,class_index]
        # Choose the probability cut-off on Tune only; Test remains untouched.
        threshold_candidates=np.unique(np.concatenate(([0.0,0.5,1.0],tune_probs)))
        def _balanced_accuracy(cut):
            predicted=(tune_probs>=float(cut)).astype(int)
            recalls=[]
            for label in (0,1):
                mask=tune_labels==label
                recalls.append(float(np.mean(predicted[mask]==label)))
            return float(np.mean(recalls))
        threshold=max((float(value) for value in threshold_candidates),
                      key=lambda value:(_balanced_accuracy(value),-abs(value-0.5)))
        tune_balanced_accuracy=_balanced_accuracy(threshold)
        auc=float(roc_auc_score(test_labels,probs))
        brier=float(brier_score_loss(test_labels,probs))
        baseline=float(brier_score_loss(test_labels,np.full(len(test_labels),labels.mean())))
        metrics["profitability"]={"auc":auc,"brier":brier,"baseline_brier":baseline,
            "threshold":threshold,"tune_balanced_accuracy":tune_balanced_accuracy,
            "validated":bool(auc>0.52 and brier<baseline and tune_balanced_accuracy>0.50),
            "samples":len(test),"tune_samples":len(tune)}
    else:
        metrics["profitability"]={"validated":False,"reason_code":"both_classes_required",
            "train_positive":int(labels.sum()),"train_negative":int((1-labels).sum()),
            "tune_positive":int(tune_labels.sum()),"tune_negative":int((1-tune_labels).sum()),
            "test_positive":int(test_labels.sum()),"test_negative":int((1-test_labels).sum()),
            "samples":len(test),"tune_samples":len(tune)}
    model=HistGradientBoostingRegressor(max_iter=80,learning_rate=.05,
        max_leaf_nodes=7,l2_regularization=2.0,early_stopping=False,random_state=103)
    model.fit(X,y)
    pred=np.asarray(model.predict(Xt),dtype=float)
    mae=float(mean_absolute_error(yt,pred))
    baseline_mae=float(mean_absolute_error(yt,np.full(len(yt),float(np.mean(y)))))
    metrics["expected_return"]={"mae":mae,"baseline_mae":baseline_mae,
        "validated":bool(mae<baseline_mae),"samples":len(test)}
    risk_train=[]; risk_test=[]
    for item in train:
        try:
            v=float(item[0]["max_adverse_pct"])
            if np.isfinite(v) and v>=0:risk_train.append((item[1],v))
        except (KeyError,TypeError,ValueError,OverflowError):pass
    for item in test:
        try:
            v=float(item[0]["max_adverse_pct"])
            if np.isfinite(v) and v>=0:risk_test.append((item[1],v))
        except (KeyError,TypeError,ValueError,OverflowError):pass
    if len(risk_train)>=min_train and len(risk_test)>=min_test:
        rx=np.stack([x for x,_ in risk_train]); ry=np.asarray([v for _,v in risk_train])
        rtx=np.stack([x for x,_ in risk_test]); rty=np.asarray([v for _,v in risk_test])
        risk_model=HistGradientBoostingRegressor(max_iter=80,learning_rate=.05,
            max_leaf_nodes=7,l2_regularization=2.0,early_stopping=False,random_state=107)
        risk_model.fit(rx,ry)
        risk_mae=float(mean_absolute_error(rty,risk_model.predict(rtx)))
        risk_base=float(mean_absolute_error(rty,np.full(len(rty),float(np.median(ry)))))
        metrics["downside_risk"]={"mae":risk_mae,"baseline_mae":risk_base,
            "risk_limit_pct":float(np.quantile(ry,0.75)),
            "risk_limit_source":"75th_percentile_of_walk_forward_train_labels",
            "validated":bool(risk_mae<risk_base),"samples":len(risk_test)}
    else:
        metrics["downside_risk"]={"validated":False,"reason_code":"insufficient_excursion_labels",
            "train_samples":len(risk_train),"test_samples":len(risk_test)}
    timing_train=[]; timing_test=[]
    for item,target in ((train,timing_train),(test,timing_test)):
        for row,x,_,_,_ in item:
            try:
                v=float(row["best_entry_pullback_pct"])
                if int(row.get("entry_timing_label_version",0))==1 and int(row.get("entry_timing_observed_bars",0))>=12 and np.isfinite(v) and v>=0:
                    target.append((x,v))
            except (KeyError,TypeError,ValueError,OverflowError):pass
    if len(timing_train)>=min_train and len(timing_test)>=min_test:
        tx=np.stack([x for x,_ in timing_train]); ty=np.asarray([v for _,v in timing_train])
        ttx=np.stack([x for x,_ in timing_test]); tty=np.asarray([v for _,v in timing_test])
        timing_model=RandomForestRegressor(n_estimators=80,max_depth=6,min_samples_leaf=4,random_state=109,n_jobs=1)
        timing_model.fit(tx,ty)
        timing_mae=float(mean_absolute_error(tty,timing_model.predict(ttx)))
        timing_base=float(mean_absolute_error(tty,np.full(len(tty),float(np.median(ty)))))
        metrics["entry_timing"]={"mae":timing_mae,"baseline_mae":timing_base,
            "validated":bool(timing_mae<timing_base),"samples":len(timing_test)}
    else:
        metrics["entry_timing"]={"validated":False,"reason_code":"insufficient_entry_timing_labels",
            "train_samples":len(timing_train),"test_samples":len(timing_test)}
    result["heads"]=metrics
    result["validated_heads"]=[name for name in required_heads
                               if bool((metrics.get(name) or {}).get("validated"))]
    result["head_status"]={}
    for name in required_heads:
        item=metrics.get(name) or {}
        passed=bool(item.get("validated"))
        result["head_status"][name]={"status":"validated" if passed else "not_validated",
            "validated":passed,"reason_code":item.get("reason_code") or (
                "validated_against_walk_forward_baseline" if passed else "did_not_beat_walk_forward_baseline"),
            "samples":item.get("samples",item.get("test_samples",0))}
    result["all_heads_validated"]=len(result["validated_heads"])==len(required_heads)
    result["status"]=("validated" if result["all_heads_validated"] else
                      ("partially_validated" if result["validated_heads"] else "not_validated"))
    return result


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
    walk_forward=_walk_forward_validation(rows)
    return {"version":4,"walk_forward_validation":walk_forward,
            "input_size":(len(rows[0][1]) if rows else expected_features),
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


def decision_policy_readiness(policy):
    """Fail closed unless all four heads are trained and walk-forward validated."""
    policy=policy if isinstance(policy,dict) else {}
    validation=policy.get("walk_forward_validation") or {}
    metrics=validation.get("heads") or {}
    head_status=policy.get("head_status") or {}
    required=("profitability","expected_return","downside_risk","entry_timing")
    missing=[]
    for name in required:
        trained=(head_status.get(name) or {}).get("status")=="trained"
        validated=bool((metrics.get(name) or {}).get("validated"))
        model_present=(bool((policy.get("entry_timing") or {}).get("model"))
                       if name=="entry_timing" else
                       bool(((policy.get("heads") or {}).get(name) or {}).get("model")))
        if not trained:
            missing.append(name+":not_trained")
        elif not model_present:
            missing.append(name+":model_missing")
        elif not validated:
            missing.append(name+":not_walk_forward_validated")
    risk_limit=(metrics.get("downside_risk") or {}).get("risk_limit_pct")
    threshold=(metrics.get("profitability") or {}).get("threshold")
    try:
        if risk_limit is None or not np.isfinite(float(risk_limit)):
            missing.append("downside_risk:limit_unavailable")
    except (TypeError,ValueError,OverflowError):
        missing.append("downside_risk:limit_unavailable")
    try:
        if threshold is None or not np.isfinite(float(threshold)):
            missing.append("profitability:threshold_unavailable")
    except (TypeError,ValueError,OverflowError):
        missing.append("profitability:threshold_unavailable")
    return {"ready":not missing,"required_heads":list(required),
            "validated_heads":[name for name in required
                               if (metrics.get(name) or {}).get("validated")],
            "missing_requirements":missing,
            "validation_status":validation.get("status","not_validated")}


def evaluate_decision_heads(diagnostics, policy):
    """Mandatory live-entry gate: all four independently validated heads must approve."""
    readiness=decision_policy_readiness(policy)
    result={"accepted":False,"reason":"mandatory_heads_unavailable",
            "readiness":readiness,"checks":{}}
    if not readiness["ready"]:
        result["reason"]="mandatory_heads_not_ready"
        return result
    diagnostics=diagnostics if isinstance(diagnostics,dict) else {}
    values={
        "profitability":diagnostics.get("profit_probability"),
        "expected_return":diagnostics.get("expected_net_return"),
        "downside_risk":diagnostics.get("predicted_adverse_pct"),
        "entry_timing":diagnostics.get("predicted_pullback_pct")
    }
    if any(value is None for value in values.values()):
        result["reason"]="mandatory_head_prediction_missing"
        result["missing_predictions"]=[name for name,value in values.items() if value is None]
        return result
    try:
        values={name:float(value) for name,value in values.items()}
    except (TypeError,ValueError,OverflowError):
        result["reason"]="mandatory_head_prediction_invalid"
        return result
    if not np.isfinite(list(values.values())).all():
        result["reason"]="mandatory_head_prediction_non_finite"
        return result
    validation=(policy.get("walk_forward_validation") or {}).get("heads") or {}
    probability_threshold=float(validation["profitability"]["threshold"])
    risk_limit=float(validation["downside_risk"]["risk_limit_pct"])
    checks={
        "profitability":{"value":values["profitability"],"threshold":probability_threshold,
                         "passed":values["profitability"]>=probability_threshold},
        "expected_return":{"value":values["expected_return"],"minimum_net_return":0.0,
                           "passed":values["expected_return"]>0.0},
        "downside_risk":{"value":values["downside_risk"],"maximum_adverse_pct":risk_limit,
                         "passed":values["downside_risk"]<=risk_limit},
        "entry_timing":{"predicted_pullback_pct":values["entry_timing"],
                        "passed":0.0<=values["entry_timing"]<=0.04}
    }
    failed=[name for name,item in checks.items() if not item["passed"]]
    result.update({"accepted":not failed,"reason":"all_four_heads_approved" if not failed else
                   "mandatory_head_rejected","failed_heads":failed,"checks":checks})
    return result


def predict_decision_heads(features, policy):
    """Return predictions from all four supervised decision heads."""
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
            if values.size>=2 and np.isfinite(values[:2]).all():
                predicted=np.maximum(values[:2],0.0)
        except Exception:
            predicted=None
    if predicted is None:
        favorable=max(atr/close*3.0,0.006)
        adverse=max(atr/close*1.5,0.003)
        pullback=atr/close*0.15
        source="atr_fallback"
    else:
        favorable=float(predicted[0]); adverse=float(predicted[1]); pullback=atr/close*0.15
        source="supervised_excursion_model"
    # The pullback target is trained only from the first 12 confirmed 5m bars.
    timing_head=(policy or {}).get("entry_timing")
    timing_validation=(((policy or {}).get("walk_forward_validation") or {}).get("heads") or {}).get("entry_timing") or {}
    timing_validated=bool(timing_validation.get("validated"))
    # A fitted timing head is not trusted for live entry placement until it beats
    # the chronological holdout baseline; otherwise retain the ATR fallback.
    if timing_head and timing_validated:
        try:
            value=float(_load(timing_head["model"]).predict(x)[0])
            if np.isfinite(value):
                pullback=float(np.clip(value,0.0,0.04))
        except Exception:
            timing_validated=False
    # Bound predictions to avoid unstable extrapolation beyond observed price scales.
    favorable=float(np.clip(favorable,0.002,0.12))
    adverse=float(np.clip(adverse,0.001,0.08))
    # A zero/near-zero learned pullback must not collapse the execution zone
    # into a single price. Keep a small ATR-scaled tolerance while respecting
    # the model's larger predicted retracement when one is supported by history.
    min_zone_pullback=min(0.04,max(0.0,(atr/close)*0.10))
    pullback=float(np.clip(max(pullback,min_zone_pullback),0.0,0.04))
    risk_pct=max(adverse,atr/close*0.5,0.001)
    reward_pct=max(favorable*0.75,risk_pct*1.3)
    if regime in ("high_volatility","volatile","uncertain"):
        reward_pct=max(reward_pct,risk_pct*1.5)
    zone_low=close*(1.0-pullback)
    zone_high=close+atr*0.05
    # For a candle-crossing trigger, prefer the lower third of the zone rather
    # than buying at the original signal close.
    preferred=zone_low+(zone_high-zone_low)*0.35
    return {"entry":close,"entry_zone_low":zone_low,"entry_zone_high":zone_high,
            "entry_preferred":preferred,"atr":atr,"stop_loss":close*(1-risk_pct),
            "take_profit":close*(1+reward_pct),"risk_reward":reward_pct/risk_pct,
            "risk_pct":risk_pct,"predicted_favorable_pct":favorable,
            "predicted_adverse_pct":adverse,"predicted_pullback_pct":pullback,
            "entry_timing_validated":timing_validated,
            "entry_timing_source":"validated_closed_signal_model" if timing_validated else "atr_fallback",
            "plan_source":source}
