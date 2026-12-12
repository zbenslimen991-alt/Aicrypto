"""One bounded market scan cycle."""
import logging,math,hashlib,time
import numpy as np
from datetime import datetime,timezone
from config import SETTINGS
from .okx import OKXClient,summarize_api_errors
from .features import (build_registry,vectorize,mutate_candidates,ensure_pattern_features,
                       MARKET_CONTEXT_FEATURE_NAMES,market_context_vector)
from .patterns import detect_patterns,detect_entry_patterns
from .paper import create_signal,update_signal,refresh_open_signal_levels
from .news import fetch_and_analyze,market_news_adjustment
from .model import DeepSignalModel
from .training import ModelTournament
from .champion_monitor import build_champion_performance_monitor

def _validate_champion_inference(artifact, model, input_size):
    """Validate every component needed by the selected live inference path."""
    try:
        probe=np.zeros(int(input_size),dtype=np.float32)
        probability=ModelTournament.predict(artifact,probe,model)
        if not math.isfinite(float(probability)):
            raise ValueError("non_finite_champion_probability")
        return True,None
    except Exception as exc:
        return False,str(exc)[:400]


def _restore_model_checkpoint(input_size, checkpoints, learning_rate=.0002):
    """Restore a checkpoint using its own saved architecture, not today's defaults."""
    errors=[]
    for source, checkpoint in checkpoints:
        if not isinstance(checkpoint,dict) or not checkpoint:
            continue
        try:
            saved_input=int(checkpoint.get("input_size",-1))
            layers=int(checkpoint.get("layers",50))
            width=int(checkpoint.get("width",16))
            if saved_input != int(input_size) or layers < 1 or width < 1:
                errors.append(source+":architecture_or_input_size_mismatch")
                continue
            restored=DeepSignalModel(saved_input,layers=layers,width=width,
                                     learning_rate=float(checkpoint.get("learning_rate",learning_rate)))
            if restored.load_state_dict(checkpoint):
                return restored, True, source, None
            errors.append(source+":checkpoint_validation_failed")
        except (TypeError,ValueError,OverflowError) as exc:
            errors.append(source+":"+str(exc)[:160])
    return DeepSignalModel(input_size,layers=50,width=16,learning_rate=learning_rate),False,None,(
        ";".join(errors) if errors else "no_usable_checkpoint"
    )

from .decision_policy import (train_decision_policy,select_strategy,predict_levels,predict_decision_heads,
                                decision_policy_readiness,evaluate_decision_heads)
from .pattern_discovery import discover_feature_interactions
from .adaptive_learning import (build_adaptive_learning,build_entry_learning,
                                entry_learning_adjustment,strategy_learning_adjustment)
from .strategy_lab import backtest_pattern_strategies
from .intelligence import (validate_mutations,build_ai_intelligence,market_correlations,market_regime,
                            market_memory,signal_quality,portfolio_risk_monitor,outcome_learning_insights,model_drift)
from .advanced_research import build_advanced_research, counterfactual_opportunity_shortlist

log=logging.getLogger(__name__)


def _migrate_samples_to_schema(samples, feature_schemas, feature_names, expected_hash):
    """Map historical vectors by stable feature ID with one projection per old schema."""
    migrated=[]; incompatible=0
    schemas=feature_schemas if isinstance(feature_schemas,dict) else {}
    current_names=[str(name) for name in feature_names]
    current_name_set=set(current_names)
    projection_cache={}
    for original in samples or []:
        if not isinstance(original,dict): continue
        if original.get("feature_schema_hash")==expected_hash:
            migrated.append(original); continue
        old_hash=str(original.get("feature_schema_hash") or "")
        try:
            old_x=np.asarray(original.get("x"),dtype=np.float32).reshape(-1)
            projection=projection_cache.get(old_hash)
            if projection is None:
                old_names=schemas.get(old_hash)
                old_names=list(old_names) if isinstance(old_names,(list,tuple)) else []
                if not old_names or len(old_names)==0: raise ValueError("missing_schema_manifest")
                old_index={str(name):i for i,name in enumerate(old_names)}
                overlap=sum(1 for name in old_index if name in current_name_set)
                if overlap/max(1,len(old_names))<0.80:
                    raise ValueError("insufficient_historical_schema_overlap")
                indices=np.asarray([old_index.get(name,-1) for name in current_names],dtype=np.int64)
                projection=(len(old_names),indices)
                projection_cache[old_hash]=projection
            old_size,indices=projection
            if len(old_x)!=old_size: raise ValueError("schema_vector_length_mismatch")
            mapped=np.zeros(len(current_names),dtype=np.float32)
            valid=indices>=0
            mapped[valid]=old_x[indices[valid]]
            row=dict(original)
            row["x"]=mapped.tolist()
            row["feature_schema_hash"]=expected_hash
            migrated.append(row)
        except (TypeError,ValueError,OverflowError):
            incompatible+=1
    return migrated,incompatible


def _build_decision_policy_training_cohort(live_samples, shadow_samples, feature_schemas,
                                             feature_names, expected_hash):
    """Build a deduplicated, schema-compatible cohort from live and shadow outcomes.

    Shadow rows are observed against real subsequent market candles, so they can
    teach/validate challenger decision heads. They remain tagged as shadow and are
    never added to the live Champion performance monitor.
    """
    combined, duplicates = _combine_training_samples(live_samples, shadow_samples)
    compatible, incompatible = _migrate_samples_to_schema(
        combined, feature_schemas, feature_names, expected_hash
    )
    return compatible, {
        "live_samples": len(live_samples or []),
        "shadow_samples": len(shadow_samples or []),
        "combined_unique_samples": len(combined),
        "compatible_samples": len(compatible),
        "schema_incompatible_samples": incompatible,
        "duplicate_samples": duplicates,
        "sample_sources": ["live", "shadow"],
        "shadow_used_for_training_only": True,
        "shadow_excluded_from_live_performance": True,
    }


def _project_pattern_discovery_samples(samples, core_indices, evolved_indices,
                                       news_feature_count, feature_names, registry):
    """Project canonical vectors to registry order, excluding news and market context."""
    core=list(core_indices or [])
    evolved=list(evolved_indices or [])
    names=[registry[i].get("id",f"feature_{i}") for i in core+evolved]
    core_end=len(core)
    evolved_end=core_end+int(news_feature_count)+len(evolved)
    projected=[]
    invalid=0
    expected_width=len(feature_names or [])
    for original in samples or []:
        if not isinstance(original,dict):
            continue
        row=dict(original)
        try:
            x=np.asarray(row.get("x",[]),dtype=np.float32).reshape(-1)
            if len(x)!=expected_width or not np.isfinite(x).all():
                invalid+=1
                continue
            row["x"]=np.concatenate((x[:core_end],
                x[core_end+int(news_feature_count):evolved_end])).tolist()
            if len(row["x"])!=len(names):
                invalid+=1
                continue
            projected.append(row)
        except (TypeError,ValueError,OverflowError):
            invalid+=1
    return projected,names,invalid


class _CycleProfiler:
    """Low-overhead stage timing for the bounded scanner cycle."""
    def __init__(self):
        self.started=time.perf_counter()
        self.last=self.started
        self.rows=[]

    def mark(self, stage):
        now=time.perf_counter()
        row={"stage":str(stage),"seconds":round(now-self.last,3),
             "total_seconds":round(now-self.started,3)}
        self.rows.append(row)
        self.last=now
        log.info("CYCLE_STAGE_TIMING stage=%s seconds=%.3f total_seconds=%.3f",
                 row["stage"],row["seconds"],row["total_seconds"])
        return row


def _mutation_rejection_summary(candidates):
    counts={}
    for candidate in candidates or []:
        walk=candidate.get("walk_forward") or {}
        reasons=walk.get("rejection_reasons") or ([{"code":walk.get("reason_code","unknown")}] if candidate.get("status")=="rejected" else [])
        for reason in reasons:
            code=str(reason.get("code") or "unknown")
            counts[code]=counts.get(code,0)+1
    return [{"code":key,"count":value} for key,value in sorted(counts.items(),key=lambda item:(-item[1],item[0]))]


def _next_genetic_architecture(state,cfg):
    """Mutate the width and learning rate of the fixed 50-layer network per tournament."""
    current=state.get("genetic_architecture_candidate") or {}
    if current.get("status")=="pending": return dict(current)
    if current.get("status")=="rejected": parent=current
    else: parent=(state.get("model_artifact") or {}).get("nn_state") or {}
    widths=(12,16,20,24,32); rates=(0.0001,0.0002,0.0003,0.0004)
    try: parent_width=int(parent.get("width",cfg.model_width))
    except (TypeError,ValueError): parent_width=int(cfg.model_width)
    try: parent_rate=float(parent.get("learning_rate",cfg.learning_rate))
    except (TypeError,ValueError): parent_rate=float(cfg.learning_rate)
    width=widths[(widths.index(parent_width)+1)%len(widths)] if parent_width in widths else widths[0]
    nearest=min(range(len(rates)),key=lambda i:abs(rates[i]-parent_rate))
    rate=rates[(nearest+1)%len(rates)]
    generation=int(state.get("genetic_architecture_generation",0))+1
    return {"generation":generation,"layers":50,"width":width,"learning_rate":rate,
            "parent_width":parent_width,"parent_learning_rate":parent_rate,
            "origin":"genetic_architecture_mutation","status":"pending"}


def _open_signal_symbols(signals, pending_entries=None):
    """Return assets with an OPEN or PENDING_ENTRY signal, ignoring timeframe."""
    opened={s.get("symbol") for s in signals if s.get("status") == "OPEN" and s.get("symbol")}
    pending={s.get("symbol") for s in (pending_entries or [])
             if s.get("status","PENDING_ENTRY")=="PENDING_ENTRY" and s.get("symbol")}
    return opened | pending


def _attach_signal_metadata(signal, candidate):
    """Copy Champion decision and entry-plan diagnostics onto a materialized signal."""
    plan=candidate["trade_plan"]; quality=candidate["quality"]
    signal["monitor_timeframe"]="5m"
    signal["entry_zone_low"]=plan["entry_zone_low"]
    signal["entry_zone_high"]=plan["entry_zone_high"]
    signal["entry_region"]=plan.get("entry_region","unknown")
    signal["entry_range_position"]=plan.get("entry_range_position")
    signal["entry_learning_adjustment"]=candidate.get("entry_learning_adjustment",{})
    signal["entry_preferred"]=plan["entry_preferred"]
    signal["atr_at_entry"]=plan["atr"]
    signal["risk_reward"]=plan["risk_reward"]
    signal["risk_pct"]=plan["risk_pct"]
    signal["plan_source"]=plan.get("plan_source","atr_fallback")
    signal["predicted_favorable_pct"]=plan.get("predicted_favorable_pct")
    signal["predicted_adverse_pct"]=plan.get("predicted_adverse_pct")
    signal["predicted_pullback_pct"]=plan.get("predicted_pullback_pct")
    signal["entry_timing_validated"]=bool(plan.get("entry_timing_validated",False))
    signal["entry_timing_source"]=plan.get("entry_timing_source","atr_fallback")
    signal["strategy_selected"]=plan["strategy"]
    signal["strategy_selection_source"]=plan["strategy_source"]
    signal["strategy_selection_stats"]=plan["strategy_stats"]
    signal["entry_tier"]=candidate["entry_tier"]
    signal["decision_source"]=candidate["decision_source"]
    signal["decision_probability"]=candidate["decision_probability"]
    signal["decision_explanation"]=candidate["decision_explanation"]
    signal["multi_head_diagnostics"]=candidate["multi_head_diagnostics"]
    signal["validated_head_ranking"]=candidate["validated_head_ranking"]
    signal["model_probability"]=candidate["model_probability"]
    signal["model_id"]=candidate.get("model_id")
    signal["model_version"]=candidate.get("model_version")
    signal["champion_accepted_at"]=candidate.get("champion_accepted_at")
    signal["baseline_technical_score"]=candidate["baseline_technical_score"]
    signal["model_threshold"]=candidate["model_threshold"]
    signal["technical_score_diagnostic"]=candidate["baseline_technical_score"]
    signal["quality_decision"]=quality.get("decision","reject")
    signal["quality_warnings"]=list(quality.get("quality_flags") or [])
    signal["strategy_tags"]=[plan["strategy"]]
    signal["market_regime"]=candidate["market_regime"]
    signal["feature_schema_hash"]=candidate["feature_schema_hash"]
    signal["signal_quality"]=quality
    signal["raw_score"]=candidate["raw_score"]
    signal["quality_adjusted_score"]=candidate["score"]
    signal["top_10_selection"]=True
    signal["selection_rank"]=candidate.get("_selection_rank")
    signal["entry_mode"]="wait_for_smart_zone"
    return signal


def _make_pending_entry(candidate, now_ms):
    """Persist a Champion-approved opportunity without opening a paper signal."""
    plan=candidate["trade_plan"]
    return {
        "id":hashlib.sha256((candidate["symbol"]+"|"+candidate["timeframe"]+"|"+
            str(now_ms)+"|"+str(candidate.get("model_id"))).encode("utf-8")).hexdigest()[:24],
        "symbol":candidate["symbol"],"timeframe":candidate["timeframe"],
        "status":"PENDING_ENTRY","created_ts":int(now_ms),
        "expires_at":int(now_ms)+12*60*60*1000,
        "last_checked_ts":int(now_ms),
        "entry_zone_low":float(plan["entry_zone_low"]),
        "entry_zone_high":float(plan["entry_zone_high"]),
        "entry_preferred":float(plan["entry_preferred"]),
        "initial_market_price":float(candidate["entry_price"]),
        "score":float(candidate["score"]),
        "model_id":candidate.get("model_id"),
        "model_probability":candidate.get("model_probability"),
        "selection_rank":candidate.get("_selection_rank"),
        "candidate":{**candidate,"vector":np.asarray(candidate["vector"],dtype=np.float32).tolist()}
    }


def _activate_pending_entry(pending, execution_price, execution_ts, cfg):
    """Create the actual OPEN signal only after the smart entry zone is touched."""
    candidate=dict(pending["candidate"])
    quality=candidate["quality"]
    plan=candidate["trade_plan"]
    signal=create_signal(
        pending["symbol"],pending["timeframe"],
        {"ts":int(execution_ts),"close":float(execution_price)},
        candidate["score"],candidate["vector"],
        tp_pct=(plan["take_profit"]/plan["entry"])-1.0,
        sl_pct=1.0-(plan["stop_loss"]/plan["entry"]),
        spread_pct=quality.get("top_of_book_spread_pct") or 0.0,
        fee=cfg.fee_rate,slippage=cfg.slippage_rate,
        min_net_tp_pct=cfg.min_net_tp_pct
    )
    signal["expires_at"]=int(execution_ts)+48*60*60*1000
    signal=_attach_signal_metadata(signal,candidate)
    signal["entry_trigger"]="smart_entry_zone_touch"
    signal["entry_trigger_price"]=float(execution_price)
    signal["pending_entry_id"]=pending["id"]
    signal["market_memory"]=candidate.get("market_memory")
    signal["news_context"]=candidate.get("news_context")
    return signal


def _advance_pending_entries(pending_entries, market, tickers, now_ms, cfg, active_model_id=None, champion_active=True, require_champion=True):
    """Activate zone touches, retain untouched opportunities, and expire stale intents.

    Shadow observations are deliberately independent of Champion availability;
    this flag must remain false for the isolated shadow ledger only.
    """
    remaining=[]; activated=[]; expired=[]
    for pending in pending_entries or []:
        if pending.get("status","PENDING_ENTRY")!="PENDING_ENTRY":
            continue
        pending_model_id=(pending.get("model_id") or (pending.get("candidate") or {}).get("model_id"))
        if require_champion and (not champion_active or (active_model_id is not None and pending_model_id!=active_model_id)):
            expired.append({**pending,"status":"CANCELLED","expired_ts":int(now_ms),
                            "cancel_reason":"champion_unavailable_or_changed"})
            continue
        # Enforce the 12h pending lifetime even for entries persisted by an
        # older run with a 48h expires_at. The actual OPEN signal still keeps
        # its separate 48h holding-time limit from the real fill timestamp.
        created_ts=int(pending.get("created_ts",0))
        expires_at=min(int(pending.get("expires_at",created_ts+12*60*60*1000)),
                       created_ts+12*60*60*1000)
        pending["expires_at"]=expires_at
        if int(now_ms)>=expires_at:
            expired.append({**pending,"status":"CANCELLED","expired_ts":int(now_ms),
                            "cancel_reason":"entry_zone_not_reached_within_12h"})
            continue
        symbol=pending.get("symbol")
        low=float(pending.get("entry_zone_low",0.0))
        high=float(pending.get("entry_zone_high",0.0))
        if low<=0 or high<low:
            expired.append({**pending,"status":"CANCELLED","expired_ts":int(now_ms),
                            "cancel_reason":"invalid_entry_zone"})
            continue
        ticker=tickers.get(symbol) or {}
        try:
            live=float(ticker.get("last") or 0.0)
            if not math.isfinite(live) or live<=0:
                bid=float(ticker.get("bid") or 0.0); ask=float(ticker.get("ask") or 0.0)
                live=(bid+ask)/2.0 if bid>0 and ask>0 else 0.0
        except (TypeError,ValueError,OverflowError):
            live=0.0
        trigger_price=None; trigger_ts=int(now_ms)
        if low<=live<=high:
            trigger_price=live
        else:
            bars=(market.get(symbol) or {}).get("5m") or []
            for bar in bars:
                bar_ts=int(bar.get("ts",0))
                if bar_ts<=int(pending.get("last_checked_ts",pending.get("created_ts",0))):
                    continue
                pending["last_checked_ts"]=max(int(pending.get("last_checked_ts",0)),bar_ts)
                bar_low=float(bar.get("low",0.0)); bar_high=float(bar.get("high",0.0))
                if bar_low<=high and bar_high>=low:
                    # Fill only at a price proven to have traded inside both
                    # the candle's range and the planned smart-entry zone.
                    touched_low=max(low,bar_low)
                    touched_high=min(high,bar_high)
                    preferred=float(pending.get("entry_preferred",low))
                    trigger_price=min(touched_high,max(touched_low,preferred))
                    trigger_ts=bar_ts+5*60*1000
                    break
        if trigger_price is not None:
            activated.append(_activate_pending_entry(pending,trigger_price,trigger_ts,cfg))
        else:
            remaining.append(pending)
    return remaining,activated,expired

def _select_pre_champion_candidates(candidates, open_symbols, limit=10):
    """Rank all candidates, freeze top-N, then skip open/duplicate assets without backfilling."""
    open_symbols=set(open_symbols or ())
    ranked=sorted(candidates,key=lambda row:float(row.get("score",0.0)),reverse=True)
    top_ranked=ranked[:max(0,int(limit))]
    selected=[]
    seen=set()
    skipped_open=0
    skipped_duplicate=0
    for rank,row in enumerate(top_ranked,start=1):
        symbol=row.get("symbol")
        if not symbol:
            continue
        if symbol in open_symbols:
            skipped_open+=1
            continue
        if symbol in seen:
            skipped_duplicate+=1
            continue
        seen.add(symbol)
        selected.append({**row,"_selection_rank":rank})
    return selected, {
        "limit_per_cycle":int(limit), "ranked_top_n":len(top_ranked),
        "selected_this_cycle":len(selected), "candidates_available":len(ranked),
        "skipped_open_assets":skipped_open,
        "skipped_duplicate_timeframes":skipped_duplicate,
        "backfill_enabled":False
    }




def _validated_head_rank_adjustment(diagnostics, policy):
    """Bounded ranking-only use of heads that beat their chronological holdout baseline."""
    validation=(policy or {}).get("walk_forward_validation") or {}
    heads=validation.get("heads") or {}
    factors={}
    value=1.0
    if heads.get("profitability",{}).get("validated") and diagnostics.get("profit_probability") is not None:
        p=float(np.clip(diagnostics["profit_probability"],0.0,1.0))
        factors["profitability"]=float(np.clip(0.90+0.20*p,0.90,1.10))
        value*=factors["profitability"]
    if heads.get("expected_return",{}).get("validated") and diagnostics.get("expected_net_return") is not None:
        r=float(diagnostics["expected_net_return"])
        factors["expected_return"]=float(np.clip(1.0+0.10*np.tanh(r/0.04),0.90,1.10))
        value*=factors["expected_return"]
    if heads.get("downside_risk",{}).get("validated") and diagnostics.get("predicted_adverse_pct") is not None:
        risk=max(0.0,float(diagnostics["predicted_adverse_pct"]))
        factors["downside_risk"]=float(np.clip(1.0-1.5*risk,0.88,1.0))
        value*=factors["downside_risk"]
    if heads.get("entry_timing",{}).get("validated") and diagnostics.get("predicted_pullback_pct") is not None:
        pullback=max(0.0,float(diagnostics["predicted_pullback_pct"]))
        factors["entry_timing"]=float(np.clip(1.0-2.0*pullback,0.92,1.0))
        value*=factors["entry_timing"]
    return float(np.clip(value,0.75,1.25)),{
        "applied":bool(factors),"multiplier":float(np.clip(value,0.75,1.25)),
        "validated_heads":list(factors),"factors":factors,
        "validation_status":validation.get("status","not_validated")
    }


def _quality_entry_tier(quality, score, cfg):
    """Return STANDARD/CAUTIOUS only when all hard execution gates remain safe."""
    decision = quality.get("decision")
    if decision == "pass" and score >= cfg.min_signal_score:
        return "STANDARD"
    if decision != "watch" or score < cfg.watch_min_signal_score:
        return None
    if float(quality.get("quality_score", 0.0)) < cfg.watch_min_quality_score:
        return None
    spread = quality.get("top_of_book_spread_pct")
    quote_volume = quality.get("quote_volume_24h_usdt")
    if spread is None or float(spread) > cfg.max_signal_spread_pct:
        return None
    if quote_volume is None or float(quote_volume) < cfg.min_quote_volume_24h:
        return None
    if (quality.get("trend") or {}).get("status") == "bearish":
        return None
    if (quality.get("higher_timeframe") or {}).get("status") == "bearish":
        return None
    volatility = quality.get("realized_volatility_20")
    if volatility is None or float(volatility) >= 0.05:
        return None
    return "CAUTIOUS"


def _model_entry_tier(probability, artifact, quality, cfg):
    """The model alone decides whether an analytical signal is emitted.

    Market-quality metrics remain attached to the signal as diagnostics; they
    must not act as portfolio/execution risk gates in this signal-only system.
    """
    if probability is None or not isinstance(artifact, dict) or not artifact:
        return None
    try:
        probability = float(probability)
        threshold = float(artifact.get("threshold", cfg.min_signal_score))
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(probability) or not math.isfinite(threshold):
        return None
    # The Champion's validated threshold is the only probability gate.
    return "STANDARD" if probability >= threshold else None

def _baseline_entry_tier(probability, cfg):
    """Compatibility shim: technical analysis is never allowed to authorize entries."""
    return None


def _champion_connection_status(artifact, model_connected, expected_schema_hash, schema_compatible=False):
    """Return an auditable readiness state and a user-facing failure reason."""
    if not isinstance(artifact, dict) or not artifact:
        return {"active":False,"status":"missing","reason_code":"no_champion_artifact",
                "reason":"Aucun modèle Champion approuvé n'est enregistré."}
    selected=str(artifact.get("selected_model") or "").lower()
    if selected not in {"gbm","nn","ens"}:
        return {"active":False,"status":"invalid","reason_code":"invalid_selected_model",
                "reason":"Le type du modèle Champion est absent ou non pris en charge.",
                "selected_model":selected or None}
    try: threshold=float(artifact.get("threshold"))
    except (TypeError,ValueError,OverflowError): threshold=float("nan")
    if not math.isfinite(threshold) or not 0.0<=threshold<=1.0:
        return {"active":False,"status":"invalid","reason_code":"invalid_threshold",
                "reason":"Le seuil de décision du Champion est invalide.","selected_model":selected}
    saved_schema=artifact.get("feature_schema_hash")
    if not saved_schema:
        return {"active":False,"status":"schema_missing","reason_code":"champion_schema_missing",
                "reason":"L'empreinte des caractéristiques du Champion est absente.","selected_model":selected}
    if str(saved_schema)!=str(expected_schema_hash) and not schema_compatible:
        return {"active":False,"status":"schema_mismatch","reason_code":"champion_schema_mismatch",
                "reason":"Le schéma des caractéristiques du Champion ne correspond pas au marché actuel.",
                "selected_model":selected,"saved_schema":saved_schema,"expected_schema":expected_schema_hash}
    if not model_connected:
        return {"active":False,"status":"disconnected","reason_code":"champion_weights_not_loaded",
                "reason":"Les poids ou l'état du Champion n'ont pas pu être chargés.",
                "selected_model":selected,"feature_schema_hash":saved_schema}
    return {"active":True,"status":"active","reason_code":None,
            "reason":"Champion approuvé, schéma compatible et poids chargés.",
            "selected_model":selected,"model_id":artifact.get("model_id"),
            "model_version":artifact.get("model_version") or selected,
            "threshold":threshold,"feature_schema_hash":saved_schema,
            "expected_feature_schema_hash":expected_schema_hash,
            "schema_compatible":bool(schema_compatible or str(saved_schema)==str(expected_schema_hash)),
            "accepted_at":artifact.get("accepted_at") or artifact.get("trained_at")}



def _champion_identity_matches(artifact, status, expected_schema_hash):
    """Fail closed unless the loaded inference artifact is exactly the active Champion."""
    if not isinstance(artifact,dict) or not isinstance(status,dict) or not status.get("active"):
        return False
    model_id=artifact.get("model_id")
    if not model_id or status.get("model_id")!=model_id:
        return False
    if status.get("feature_schema_hash")!=artifact.get("feature_schema_hash"):
        return False
    if status.get("expected_feature_schema_hash",expected_schema_hash)!=expected_schema_hash:
        return False
    if artifact.get("feature_schema_hash")!=expected_schema_hash and not status.get("schema_compatible"):
        return False
    try:
        artifact_threshold=float(artifact.get("threshold"))
        status_threshold=float(status.get("threshold"))
    except (TypeError,ValueError,OverflowError):
        return False
    return (math.isfinite(artifact_threshold) and math.isfinite(status_threshold)
            and artifact_threshold==status_threshold)


def _migrate_legacy_champion_schema(artifact, feature_names, feature_schema_hash, feature_schemas):
    """Attach a missing legacy schema hash only when the saved schema proves an exact match."""
    if not isinstance(artifact, dict) or not artifact:
        return artifact
    saved_hash = artifact.get("feature_schema_hash")
    if saved_hash:
        return artifact
    if not isinstance(feature_schemas, dict):
        return artifact
    expected_names = list(feature_names or [])
    matches = [
        str(schema_hash) for schema_hash, names in feature_schemas.items()
        if isinstance(names, list) and names == expected_names
    ]
    if len(matches) != 1 or matches[0] != str(feature_schema_hash):
        return artifact
    nn_state = artifact.get("nn_state")
    try:
        expected_size = len(expected_names)
        artifact_size = int(artifact.get("input_size", -1))
        nn_size = int((nn_state or {}).get("input_size", -1))
    except (TypeError, ValueError, OverflowError):
        return artifact
    if expected_size <= 0 or artifact_size != expected_size or nn_size != expected_size:
        return artifact
    # Legacy Champion was saved without the fingerprint field. The persisted,
    # unique ordered schema and both checkpoint dimensions now prove compatibility.
    return {
        **artifact,
        "feature_schema_hash": matches[0],
        "schema_migration": "verified_legacy_exact_feature_schema",
    }


def _combine_training_samples(real_samples, shadow_samples):
    """Combine actual and shadow closed outcomes without mutating either source."""
    combined=[]
    seen=set()
    duplicates=0
    for source,rows in (("live",real_samples),("shadow",shadow_samples)):
        for original in rows or []:
            if not isinstance(original,dict):
                continue
            row=dict(original)
            sid=str(row.get("signal_id") or "")
            if not sid:
                # Legacy rows without IDs remain eligible; derive a stable dedupe key
                # from their immutable training payload instead of discarding them.
                identity="|".join((str(row.get("symbol") or ""),str(row.get("timeframe") or ""),
                    str(row.get("entry_ts") or ""),str(row.get("closed_ts") or ""),
                    str(row.get("label")),str(row.get("net_return")),repr(row.get("x"))))
                sid="legacy:"+hashlib.sha256(identity.encode("utf-8")).hexdigest()
            if sid in seen:
                duplicates+=1
                continue
            seen.add(sid)
            row.setdefault("sample_source",source)
            combined.append(row)
    def _sort_timestamp(row,key):
        try:return int(row.get(key) or 0)
        except (TypeError,ValueError,OverflowError):return 0
    combined.sort(key=lambda row:(_sort_timestamp(row,"entry_ts"),_sort_timestamp(row,"closed_ts"),str(row.get("signal_id") or "")))
    return combined,duplicates


def _build_recovery_status(monitor, shadow_signals, shadow_pending, shadow_samples, training_status, champion_available=True):
    """Expose the independent shadow/retraining loop without granting it live authority.

    Shadow outcomes are learning evidence only; Champion remains the sole live-entry
    authority and promotion still passes through the normal chronological tournament.
    """
    degraded=bool((monitor or {}).get("pause_new_entries"))
    champion_available=bool(champion_available)
    paused=bool(degraded or not champion_available)
    open_count=sum(1 for row in shadow_signals or [] if row.get("status")=="OPEN")
    pending_count=sum(1 for row in shadow_pending or [] if row.get("status","PENDING_ENTRY")=="PENDING_ENTRY")
    return {
        "mode":"shadow_validation" if paused else "normal_monitoring",
        "live_entries_paused":paused,
        "champion_available":champion_available,
        "recovery_reason":"performance_degradation" if degraded else ("champion_unavailable" if not champion_available else "healthy"),
        "live_entry_authority":"champion_only",
        "shadow_open_signals":open_count,
        "shadow_pending_entries":pending_count,
        "shadow_closed_samples":len(shadow_samples or []),
        "training_samples_live_and_shadow":int((training_status or {}).get("closed_samples_seen",0)),
        "training_status":(training_status or {}).get("status","unknown"),
        "training_due":bool((training_status or {}).get("training_due")),
        "challenger_models":["gbm","nn","ens"],
        "promotion_rule":"forward_test_passed_and_beats_incumbent_on_same_window",
        "resume_rule":"only_after_a_new_validated_champion_is_activated",
        "shadow_is_not_live_performance":True,
        "existing_live_signals_continue_to_be_managed":True
    }


def _training_schedule(prior_training, closed_count, has_champion=False, needs_report_refresh=False):
    """Make the first Champion attempt observable and retry rejected candidates every 10 closes."""
    prior_training = prior_training if isinstance(prior_training, dict) else {}
    try:
        last_count = int(prior_training.get("closed_samples_seen", prior_training.get("samples", 0)) or 0)
    except (TypeError, ValueError, OverflowError):
        last_count = 0
    delta = max(0, int(closed_count) - last_count)
    first_attempt_missing = (
        int(closed_count) > 0 and not has_champion
        and not bool(prior_training.get("first_champion_attempted", False))
    )
    if needs_report_refresh:
        reason = "training_report_refresh"
    elif first_attempt_missing:
        reason = "first_champion_attempt"
    elif delta >= 10:
        reason = "ten_new_closed_signals"
    else:
        reason = "waiting_for_new_closed_signals"
    due = bool(needs_report_refresh or first_attempt_missing or delta >= 10)
    if int(closed_count) <= 0 and not has_champion:
        status = "waiting_for_first_closed_signal"
    elif due:
        status = "training_due"
    elif has_champion:
        status = "champion_active_waiting_for_batch"
    else:
        status = "waiting_for_10_new_closed_signals"
    return {
        "training_due": due, "status": status, "reason": reason,
        "closed_samples_seen": int(closed_count),
        "last_training_closed_count": last_count,
        "new_closed_since_last_training": delta,
        "new_signals_until_retry": max(0, 10 - delta),
        "has_champion": bool(has_champion),
    }


def _build_model_trade_plan(candles, timeframe, candidate_strategies, closed_samples, regime, features=None, policy=None):
    """Select a strategy from realized historical outcomes and derive volatility-aware levels."""
    if not candles:
        return None
    close = float(candles[-1]["close"])
    if not math.isfinite(close) or close <= 0:
        return None
    ranges = []
    for bar, previous in zip(candles[-15:], candles[-16:-1]):
        ranges.append(max(float(bar["high"])-float(bar["low"]),
                          abs(float(bar["high"])-float(previous["close"])),
                          abs(float(bar["low"])-float(previous["close"]))))
    atr = float(np.mean(ranges)) if ranges else 0.0
    # Signal generation must not be blocked by a flat/zero-range market snapshot.
    # Use a small price-relative fallback solely to construct display levels.
    if not math.isfinite(atr) or atr <= 0:
        atr = close * 0.003
    candidates = list(dict.fromkeys(str(x) for x in (candidate_strategies or []) if x))
    if not candidates:
        candidates = (["TREND_FOLLOW", "PULLBACK"] if regime in ("bullish_trend", "uptrend")
                      else ["BREAKOUT", "RANGE_BOUNCE"])
    feature_vector = np.asarray(features if features is not None else [], dtype=np.float32)
    selected, source, strategy_stats = select_strategy(
        candidates, feature_vector, policy or {}, closed_samples, timeframe, regime
    )
    if features is None:
        # Backward-compatible deterministic ATR plan for direct callers/tests.
        risk_distance = max(atr * (1.2 if regime in ("high_volatility", "volatile", "uncertain") else 1.5), close * 0.003)
        rr = 1.8 if regime in ("high_volatility", "volatile", "uncertain") else 2.0
        zone_width = atr * 0.15
        levels = {"entry": close, "entry_zone_low": max(0.0, close-zone_width),
                  "entry_zone_high": close+zone_width, "entry_preferred": close,
                  "atr": atr, "stop_loss": close-risk_distance,
                  "take_profit": close+risk_distance*rr, "risk_reward": rr,
                  "risk_pct": risk_distance/close, "plan_source": "atr_fallback"}
    else:
        levels = predict_levels(feature_vector, close, atr, policy or {}, regime)
    recent=candles[-20:]
    recent_high=max(float(x["high"]) for x in recent)
    recent_low=min(float(x["low"]) for x in recent)
    range_position=float(np.clip((close-recent_low)/max(recent_high-recent_low,close*1e-12),0.0,1.0))
    entry_region="low" if range_position<=0.33 else ("middle" if range_position<=0.66 else "high")
    return {
        "strategy": selected, "strategy_source": source, "strategy_stats": strategy_stats,
        "entry_region":entry_region,"entry_range_position":range_position,
        **levels
    }


def _advance_signals_on_5m(signals, market, cfg, tickers=None, now_ms=None):
    """Advance 5m exits and enforce the 48h wall-clock limit even without candles."""
    closed = []
    tickers = tickers if isinstance(tickers, dict) else {}
    enforce_wall_clock_expiry = now_ms is not None
    now_ms = int(now_ms) if enforce_wall_clock_expiry else 0
    for sig in signals:
        if sig.get("status") != "OPEN":
            continue
        refresh_open_signal_levels(
            sig, cfg.fee_rate, cfg.slippage_rate,
            getattr(cfg, "min_net_tp_pct", 0.04),
            getattr(cfg, "trailing_start_progress", 0.30),
            getattr(cfg, "trailing_initial_lock", 0.01),
            getattr(cfg, "trailing_step_progress", 0.05),
            getattr(cfg, "trailing_step_lock", 0.05)
        )
        candles = (market.get(sig.get("symbol")) or {}).get("5m") or []
        for bar in candles:
            if sig.get("status") != "OPEN":
                break
            bar_ts = int(bar.get("ts", 0))
            if bar_ts <= int(sig.get("last_processed_ts", sig.get("created_ts", 0))):
                continue
            if bar_ts <= int(sig.get("created_ts", 0)):
                continue
            expires_at = int(sig.get("expires_at") or (
                int(sig.get("created_ts", 0)) + 48 * 60 * 60 * 1000
            ))
            bar_close_ts = bar_ts + 5 * 60 * 1000
            expiry_reason = "EXPIRED_48H" if bar_close_ts >= expires_at else None
            sample = update_signal(
                sig, bar, cfg.fee_rate, cfg.slippage_rate,
                cfg.trailing_start_progress, cfg.trailing_initial_lock,
                cfg.trailing_step_progress, cfg.trailing_step_lock,
                exit_reason_override=expiry_reason
            )
            if sample:
                closed.append(sample)

        # Candle-driven exits remain preferred. This fallback prevents an asset
        # with a missing/empty 5m stream from staying OPEN indefinitely.
        if sig.get("status") == "OPEN" and enforce_wall_clock_expiry:
            expires_at = int(sig.get("expires_at") or (
                int(sig.get("created_ts", 0)) + 48 * 60 * 60 * 1000
            ))
            if now_ms >= expires_at:
                ticker = tickers.get(sig.get("symbol")) or {}
                try:
                    live = float(ticker.get("last") or 0.0)
                    if not math.isfinite(live) or live <= 0:
                        bid = float(ticker.get("bid") or 0.0)
                        ask = float(ticker.get("ask") or 0.0)
                        live = (bid + ask) / 2.0 if bid > 0 and ask > 0 else 0.0
                except (TypeError, ValueError, OverflowError):
                    live = 0.0
                price_source = "live_ticker"
                if live <= 0:
                    live = float(sig.get("last_market_price") or sig.get("entry") or 0.0)
                    price_source = "last_known_or_entry_fallback"
                if live > 0:
                    expiry_bar = {"ts": now_ms, "open": live, "high": live,
                                  "low": live, "close": live}
                    sample = update_signal(
                        sig, expiry_bar, cfg.fee_rate, cfg.slippage_rate,
                        cfg.trailing_start_progress, cfg.trailing_initial_lock,
                        cfg.trailing_step_progress, cfg.trailing_step_lock,
                        exit_reason_override="EXPIRED_48H"
                    )
                    if sample:
                        sig["closed_ts"] = now_ms
                        sig["expiry_price_source"] = price_source
                        sample["closed_ts"] = now_ms
                        closed.append(sample)
    return closed

def run_cycle(state):
    cfg=SETTINGS
    profiler=_CycleProfiler()
    try:
        news_data=fetch_and_analyze()
        state["news"]=news_data["news"]
        state["economic_events"]=news_data["economic_events"]
        state["upcoming_economic_events"]=news_data.get("upcoming_economic_events",[])
        state["news_stats"]=news_data["news_stats"]
    except Exception as exc:
        log.exception("News ingestion failed: %s",exc)
        state.setdefault("news",[]);state.setdefault("economic_events",[]);state.setdefault("upcoming_economic_events",[])
        state.setdefault("news_stats",{})["last_error"]=str(exc)[:300]
    profiler.mark("news_ingestion")
    news_adjustment,news_features=market_news_adjustment(state.get("news",[]),state.get("economic_events",[]))
    client=OKXClient(cfg.base_url,cfg.timeout,cfg.workers)
    symbols=client.instruments()
    try:
        tickers=client.tickers()
    except Exception as exc:
        log.warning("Spot ticker snapshot unavailable: %s",exc)
        tickers={}
    market,errors=client.snapshot(symbols,cfg.timeframes,cfg.candle_limit)
    profiler.mark("okx_market_snapshot")
    current_regime=market_regime(market)
    strategy_lab_report=backtest_pattern_strategies(market,tickers,cfg.fee_rate,cfg.slippage_rate)
    profiler.mark("strategy_lab_backtest")
    registry=state.get("features") or build_registry(cfg.feature_count)
    if len(registry)<cfg.feature_count:registry=build_registry(cfg.feature_count)
    registry=ensure_pattern_features(registry)
    mutation_archive=state.get("mutation_archive",[])
    mutation_ids={str(spec.get("id")) for spec in registry}
    mutation_promotions=0
    for item in mutation_archive:
        if not isinstance(item,dict) or not item.get("id"): continue
        if item.get("promotion_status")=="active":
            if str(item["id"]) not in mutation_ids:
                registry.append({"id":str(item["id"]),"base":item.get("base"),"other":item.get("other"),
                    "operation":item.get("operation"),"window":item.get("window"),"transform":item.get("transform","raw"),
                    "origin":"genetic_mutation","mutation_id":str(item["id"]),"status":"active"})
                mutation_ids.add(str(item["id"]))
            continue
        w=item.get("walk_forward") or {}
        if (mutation_promotions<1 and item.get("status")=="validated_candidate"
                and w.get("average_return") is not None and float(w.get("average_return") or 0)>0
                and float(w.get("profit_factor") or 0)>1.05 and float(w.get("auc") or 0)>.52
                and int(w.get("trades") or 0)>=10
                and w.get("beats_same_period_baseline") is True
                and not (w.get("rejection_reasons") or [])
                and str(item["id"]) not in mutation_ids):
            registry.append({"id":str(item["id"]),"base":item.get("base"),"other":item.get("other"),
                "operation":item.get("operation"),"window":item.get("window"),"transform":item.get("transform","raw"),
                "origin":"genetic_mutation","mutation_id":str(item["id"]),"status":"active"})
            item["promotion_status"]="active"; item["promoted_at"]=datetime.now(timezone.utc).isoformat()
            mutation_ids.add(str(item["id"])); mutation_promotions+=1
    pattern_archive=state.get("pattern_feature_archive",[])
    pattern_promotions=0
    for item in pattern_archive:
        if not isinstance(item,dict) or not item.get("id"): continue
        if item.get("status")=="active":
            if str(item["id"]) not in mutation_ids: registry.append(dict(item)); mutation_ids.add(str(item["id"]))
            continue
        if pattern_promotions<2 and item.get("status")=="validated_candidate" and str(item["id"]) not in mutation_ids:
            promoted=dict(item); promoted["status"]="active"
            registry.append(promoted); item["status"]="active"
            item["promoted_at"]=datetime.now(timezone.utc).isoformat()
            mutation_ids.add(str(item["id"])); pattern_promotions+=1
    state["features"]=registry
    evolved_origins={"candle_pattern","genetic_mutation","discovered_pattern"}
    core_indices=[i for i,spec in enumerate(registry) if spec.get("origin") not in evolved_origins]
    evolved_indices=[i for i,spec in enumerate(registry) if spec.get("origin") in evolved_origins]
    feature_names=([registry[i].get("id",f"feature_{i}") for i in core_indices]
        +[f"news_context_{i}" for i in range(len(news_features))]
        +[registry[i].get("id",f"feature_{i}") for i in evolved_indices]
        +list(MARKET_CONTEXT_FEATURE_NAMES))
    feature_schema_hash=hashlib.sha256("|".join(feature_names).encode("utf-8")).hexdigest()[:20]
    # Keep one compact manifest per feature schema so older closed samples can
    # be remapped by feature ID instead of being silently discarded forever.
    feature_schemas=state.get("feature_schemas")
    if not isinstance(feature_schemas,dict):
        feature_schemas={}
    feature_schemas[feature_schema_hash]=list(feature_names)
    state["feature_schemas"]=feature_schemas
    current_artifact=state.get("model_artifact") if isinstance(state.get("model_artifact"),dict) else {}
    current_artifact=_migrate_legacy_champion_schema(
        current_artifact, feature_names, feature_schema_hash, feature_schemas
    )
    if current_artifact.get("schema_migration") == "verified_legacy_exact_feature_schema":
        state["model_artifact"] = current_artifact
        state["model_weights_feature_schema_hash"] = feature_schema_hash
        log.info("CHAMPION_SCHEMA_MIGRATED selected=%s schema=%s input_size=%s",
                 current_artifact.get("selected_model"), feature_schema_hash,
                 current_artifact.get("input_size"))
    accepted_at=(state.get("model_champion") or {}).get("accepted_at") or current_artifact.get("accepted_at") or current_artifact.get("trained_at")
    if current_artifact.get("selected_model") and accepted_at:
        current_artifact.setdefault("accepted_at",accepted_at)
        current_artifact.setdefault("model_version",current_artifact.get("selected_model"))
        current_artifact.setdefault("model_id",hashlib.sha256((str(current_artifact.get("selected_model"))+"|"+
            str(current_artifact.get("feature_schema_hash"))+"|"+str(accepted_at)).encode("utf-8")).hexdigest()[:16])
        state["model_artifact"]=current_artifact
        state.setdefault("model_champion",{}).setdefault("model_id",current_artifact["model_id"])
    artifact_schema_matches=current_artifact.get("feature_schema_hash")==feature_schema_hash
    saved_feature_names=feature_schemas.get(str(current_artifact.get("feature_schema_hash") or ""),[])
    try: saved_input_size=int(current_artifact.get("input_size",-1))
    except (TypeError,ValueError,OverflowError): saved_input_size=-1
    artifact_schema_compatible=(not artifact_schema_matches and isinstance(saved_feature_names,list)
        and len(saved_feature_names)>0 and len(saved_feature_names)<=len(feature_names)
        and feature_names[:len(saved_feature_names)]==saved_feature_names
        and saved_input_size==len(saved_feature_names))
    checkpoint_candidates=[]
    if artifact_schema_matches or artifact_schema_compatible:
        checkpoint_candidates.append(("champion_artifact_nn_state",current_artifact.get("nn_state")))
        if artifact_schema_matches and state.get("model_weights_feature_schema_hash")==feature_schema_hash:
            checkpoint_candidates.append(("persisted_model_weights",state.get("model_weights")))
    champion_input_size=(int(current_artifact.get("input_size")) if artifact_schema_compatible
                         else len(feature_names))
    model,model_connected,checkpoint_source,checkpoint_error=_restore_model_checkpoint(
        champion_input_size,checkpoint_candidates,cfg.learning_rate
    )
    state["champion_schema_compatible"]=bool(artifact_schema_compatible)
    inference_error=None
    if model_connected:
        # A loaded NN checkpoint alone is insufficient for GBM/ensemble Champions.
        # Validate the complete selected inference path before marking Champion active.
        inference_ok,inference_error=_validate_champion_inference(
            current_artifact,model,model.input_size
        )
        if not inference_ok:
            model_connected=False
            log.error("CHAMPION_INFERENCE_ARTIFACT_INVALID selected=%s reason=%s",
                      current_artifact.get("selected_model"),inference_error)
        else:
            # Normalize the runtime checkpoint only after full inference validation.
            if artifact_schema_matches:
                state["model_weights"]=model.state_dict()
                state["model_weights_feature_schema_hash"]=feature_schema_hash
            log.info("CHAMPION_WEIGHTS_RESTORED source=%s layers=%s width=%s input=%s",
                     checkpoint_source,model.layers,model.width,model.input_size)
    else:
        log.error("CHAMPION_WEIGHTS_RESTORE_FAILED reason=%s",checkpoint_error)
    state["model_connected"]=bool(model_connected)
    state["champion_status"]=_champion_connection_status(current_artifact,model_connected,feature_schema_hash,
        schema_compatible=artifact_schema_compatible)
    if inference_error:
        state["champion_status"]={**state["champion_status"],"status":"inference_artifact_missing",
            "reason_code":"champion_inference_artifact_invalid",
            "reason":"Les poids NN sont chargés, mais le composant GBM/ensemble est absent ou invalide : "+inference_error}
    # Close existing paper signals before model selection so their outcomes
    # can enter this cycle's training set. New signals are created only afterwards.
    closed=_advance_signals_on_5m(state["signals"],market,cfg,tickers=tickers,now_ms=int(datetime.now(timezone.utc).timestamp()*1000))
    state.setdefault("closed_samples",[]).extend(closed)

    # Shadow observations are persisted independently from live signals and SQLite.
    # Their outcomes can train candidates, but are never counted as live performance.
    state.setdefault("shadow_signals",[])
    state.setdefault("shadow_pending_entries",[])
    state.setdefault("shadow_pending_history",[])
    state.setdefault("shadow_closed_samples",[])
    # A separate counterfactual ledger observes Champion-approved opportunities
    # ranked below the live top ten. It never participates in live duplicate guards.
    state.setdefault("counterfactual_signals",[])
    state.setdefault("counterfactual_pending_entries",[])
    state.setdefault("counterfactual_pending_history",[])
    shadow_closed=_advance_signals_on_5m(
        state["shadow_signals"],market,cfg,tickers=tickers,
        now_ms=int(datetime.now(timezone.utc).timestamp()*1000)
    )
    known_shadow_ids={str(row.get("signal_id")) for row in state["shadow_closed_samples"]
                      if isinstance(row,dict) and row.get("signal_id")}
    for sample in shadow_closed:
        sample["sample_source"]="shadow"
        if str(sample.get("signal_id")) not in known_shadow_ids:
            state["shadow_closed_samples"].append(sample)
            known_shadow_ids.add(str(sample.get("signal_id")))
    counterfactual_closed=_advance_signals_on_5m(
        state["counterfactual_signals"],market,cfg,tickers=tickers,
        now_ms=int(datetime.now(timezone.utc).timestamp()*1000)
    )
    for sample in counterfactual_closed:
        sample["sample_source"]="counterfactual_shadow"
    if counterfactual_closed:
        log.info("COUNTERFACTUAL_OUTCOMES_CLOSED count=%s",len(counterfactual_closed))
    if shadow_closed or counterfactual_closed:
        known_shadow_ids={str(row.get("signal_id")) for row in state["shadow_closed_samples"]
                          if isinstance(row,dict) and row.get("signal_id")}
        for sample in shadow_closed+counterfactual_closed:
            sample.setdefault("sample_source","shadow")
            sid=str(sample.get("signal_id") or "")
            if not sid or sid not in known_shadow_ids:
                state["shadow_closed_samples"].append(sample)
                if sid: known_shadow_ids.add(sid)

    # Pending entries survive Action restarts in runtime.json. Their 48h timer is
    # separate from the 48h holding period, which starts only after actual entry.
    state.setdefault("pending_entries",[])
    state.setdefault("pending_entry_history",[])
    pending_now=int(datetime.now(timezone.utc).timestamp()*1000)
    # A pending order is still a live entry: cancel it unless every mandatory
    # decision head remains trained and independently walk-forward validated.
    pending_head_readiness=decision_policy_readiness(state.get("decision_policy",{}))
    if not pending_head_readiness.get("ready"):
        cancelled=[]
        for row in state["pending_entries"]:
            item=dict(row)
            item.update({"status":"CANCELLED",
                         "cancel_reason":"mandatory_decision_heads_not_ready",
                         "cancel_detail":pending_head_readiness.get("missing_requirements",[]),
                         "expired_ts":pending_now})
            cancelled.append(item)
        if cancelled:
            state["pending_entry_history"]=(state["pending_entry_history"]+cancelled)[-500:]
            state["pending_entries"]=[]
            log.warning("MANDATORY_HEAD_GUARD cancelled_pending=%s missing=%s",
                        len(cancelled),pending_head_readiness.get("missing_requirements"))
    pending_left,pending_activated,pending_expired=_advance_pending_entries(
        state["pending_entries"],market,tickers,pending_now,cfg,
        active_model_id=(state.get("model_artifact") or {}).get("model_id"),
        champion_active=bool((state.get("champion_status") or {}).get("active"))
    )
    state["pending_entries"]=pending_left
    state["pending_entry_history"]=(state["pending_entry_history"]+pending_expired)[-200:]
    if pending_activated:
        state["signals"].extend(pending_activated)
        log.info("SMART_ENTRY_ACTIVATED count=%s symbols=%s",
                 len(pending_activated),",".join(x["symbol"] for x in pending_activated))
    if pending_expired:
        log.info("SMART_ENTRY_EXPIRED count=%s",len(pending_expired))

    shadow_left,shadow_activated,shadow_expired=_advance_pending_entries(
        state["shadow_pending_entries"],market,tickers,pending_now,cfg,
        active_model_id=None,champion_active=True,require_champion=False
    )
    state["shadow_pending_entries"]=shadow_left
    if shadow_activated:
        for signal in shadow_activated:
            signal["signal_type"]="SHADOW"
            signal["decision_source"]="shadow_validation"
            signal["sample_source"]="shadow"
        state["shadow_signals"].extend(shadow_activated)
    if shadow_expired:
        state["shadow_pending_history"]=(state["shadow_pending_history"]+[
            {**row,"status":"EXPIRED","cancel_reason":row.get("cancel_reason") or "shadow_entry_expired"}
            for row in shadow_expired
        ])[-500:]
    if shadow_activated or shadow_expired:
        log.info("SHADOW_ENTRY_UPDATE activated=%s expired=%s pending=%s",
                 len(shadow_activated),len(shadow_expired),len(shadow_left))

    cf_left,cf_activated,cf_expired=_advance_pending_entries(
        state["counterfactual_pending_entries"],market,tickers,pending_now,cfg,
        active_model_id=None,champion_active=True,require_champion=False
    )
    state["counterfactual_pending_entries"]=cf_left
    for signal in cf_activated:
        signal["signal_type"]="SHADOW"
        signal["decision_source"]="counterfactual_shadow"
        signal["sample_source"]="counterfactual_shadow"
        signal["counterfactual_shadow"]=True
    if cf_activated:
        state["counterfactual_signals"].extend(cf_activated)
    if cf_expired:
        state["counterfactual_pending_history"]=(state["counterfactual_pending_history"]+[
            {**row,"status":"EXPIRED","cancel_reason":row.get("cancel_reason") or "counterfactual_entry_expired"}
            for row in cf_expired
        ])[-500:]

    # Run a chronological model tournament after new closed signals arrive.
    # The newest 20% remains untouched until the final test report is produced.
    prior_training=state.get("model_training") or {}
    prior_quality=prior_training.get("data_quality") or {}
    needs_training_report_refresh=(
        not prior_training
        or "invalid_samples_by_reason" not in prior_quality
        or not prior_quality.get("dataset_fingerprint")
    )
    if not model_connected and current_artifact and prior_training.get("feature_schema_hash") != feature_schema_hash:
        # A champion trained with a different feature order must never score live
        # candles. Trigger one replacement attempt for the new schema.
        prior_training={**prior_training,"first_champion_attempted":False}
    # Train once on first initialization, then only after each 10 newly closed signals.
    # A rejected candidate never replaces the current Champion; it is retried after
    # the next batch of 10 closed signals.
    training_samples,training_sample_duplicates=_combine_training_samples(
        state.get("closed_samples",[]),state.get("shadow_closed_samples",[])
    )
    closed_samples_seen = len(training_samples)
    state["recovery_training_data"]={
        "live_samples":len(state.get("closed_samples",[])),
        "shadow_samples":len(state.get("shadow_closed_samples",[])),
        "combined_samples":closed_samples_seen,
        "duplicate_or_invalid_source_rows":training_sample_duplicates
    }
    last_training_closed_count = int(prior_training.get(
        "closed_samples_seen", prior_training.get("samples", 0)) or 0)
    training_schedule = _training_schedule(
        prior_training, closed_samples_seen,
        has_champion=bool(state.get("model_artifact") and model_connected),
        needs_report_refresh=needs_training_report_refresh
    )
    state["model_training_status"] = {
        **training_schedule,
        "last_attempt_at": prior_training.get("trained_at"),
        "last_reason": prior_training.get("reason"),
        "last_reason_detail": prior_training.get("reason_detail")
    }
    if training_schedule["training_due"]:
        log.info(
            "MODEL_TRAINING_START status=%s reason=%s closed=%s previous=%s new_closed=%s",
            training_schedule["status"], training_schedule["reason"],
            closed_samples_seen, training_schedule["last_training_closed_count"],
            training_schedule["new_closed_since_last_training"]
        )
        architecture_candidate=_next_genetic_architecture(state,cfg)
        state["genetic_architecture_candidate"]=architecture_candidate
        state["genetic_architecture_generation"]=int(architecture_candidate.get("generation",0))
        tournament = ModelTournament(
            len(feature_names), layers=int(architecture_candidate["layers"]),
            width=int(architecture_candidate["width"]),
            learning_rate=float(architecture_candidate["learning_rate"]),
            feature_names=feature_names
        )
        try:
            # Append-only feature schemas keep every old Champion input at the same prefix,
            # allowing a fair same-window comparison before any replacement.
            previous_artifact=(current_artifact if (artifact_schema_matches or artifact_schema_compatible) else {})
            report, artifact = tournament.run(
                training_samples, previous=previous_artifact,
                feature_schemas=feature_schemas
            )
        except Exception as exc:
            log.exception("MODEL_TRAINING_FAILED: %s", exc)
            report, artifact = {
                "accepted": False, "reason": "training_exception",
                "reason_detail": "تعذر إكمال التدريب بسبب خطأ تقني: " + str(exc)[:500],
                "rejection_reasons": [{"code": "training_exception", "message": str(exc)[:500]}],
                "samples": 0, "data_quality": {}
            }, {}
        training_stamp = datetime.now(timezone.utc).isoformat()
        architecture_candidate.update({"status":"accepted" if report.get("accepted") else "rejected",
            "tested_at":training_stamp,"selected_model":report.get("selected_model"),
            "test_metrics":report.get("test",{}),"reason":report.get("reason"),
            "weight_mutation":(report.get("model_config",{}).get("nn",{}).get("weight_mutation") or {})})
        state["genetic_architecture_candidate"]=architecture_candidate
        state.setdefault("genetic_architecture_archive",[]).append(dict(architecture_candidate))
        state["genetic_architecture_archive"]=state["genetic_architecture_archive"][-100:]
        state["model_training"] = {
            **report, "trained_at": training_stamp,
            "genetic_architecture":dict(architecture_candidate),
            "feature_count": len(feature_names),
            "feature_schema_hash": feature_schema_hash,
            "closed_samples_seen": closed_samples_seen,
            "first_champion_attempted": bool(
                prior_training.get("first_champion_attempted", False)
                or not training_schedule["has_champion"]
            ),
            "attempt_status": "accepted" if report.get("accepted") else "rejected"
        }
        if report.get("accepted"):
            identity_seed=str(report.get("selected_model"))+"|"+str(feature_schema_hash)+"|"+training_stamp
            artifact={**artifact,"accepted_at":training_stamp,"model_version":report.get("selected_model"),
                      "model_id":hashlib.sha256(identity_seed.encode("utf-8")).hexdigest()[:16]}
            candidate_model,candidate_checkpoint_loaded,candidate_checkpoint_source,candidate_checkpoint_error=_restore_model_checkpoint(
                len(feature_names),
                [("candidate_nn_state",artifact.get("nn_state"))],
                cfg.learning_rate
            )
            candidate_inference_ok,candidate_inference_error=(
                _validate_champion_inference(artifact,candidate_model,len(registry)+len(news_features))
                if candidate_checkpoint_loaded else (False,candidate_checkpoint_error)
            )
            if candidate_checkpoint_loaded and candidate_inference_ok:
                # Activate only after both the saved NN architecture and the exact
                # selected NN/GBM/ensemble inference path pass validation.
                model=candidate_model
                current_artifact=artifact
                artifact_schema_matches=True
                model_connected=True
                state["model_artifact"] = artifact
                state["model_weights"] = model.state_dict()
                state["model_weights_feature_schema_hash"] = feature_schema_hash
                state["champion_schema_compatible"] = False
                state["model_connected"] = True
                state["model_champion"] = {
                    "selected_model": report["selected_model"],"model_version":report["selected_model"],
                    "model_id":artifact.get("model_id"),
                    "accepted_at": state["model_training"]["trained_at"],
                    "test": report.get("test", {})
                }
                state["champion_status"]=_champion_connection_status(artifact,True,feature_schema_hash)
                log.info("CHAMPION_ACTIVATED model=%s model_id=%s threshold=%.8f accepted_at=%s",
                    artifact.get("selected_model"),artifact.get("model_id"),
                    float(artifact.get("threshold")),artifact.get("accepted_at"))
            else:
                report={**report,"accepted":False,"reason":"champion_checkpoint_load_failed",
                        "reason_detail":"اجتاز المرشح الاختبارات لكن تعذر تحميل أوزانه؛ تم الاحتفاظ بالـ Champion السابق. السبب: "+str(candidate_inference_error or candidate_checkpoint_error or candidate_checkpoint_source or "unknown")}
                state["model_training"].update({"accepted":False,"attempt_status":"rejected",
                    "reason":report["reason"],"reason_detail":report["reason_detail"]})
                state["model_connected"]=bool(model_connected)
        elif not state.get("model_artifact") and not model_connected:
            state["model_connected"] = False
        state["model_training_status"] = {
            **training_schedule,
            "status": "champion_accepted" if report.get("accepted") else "candidate_rejected",
            "last_attempt_at": training_stamp,
            "last_reason": report.get("reason"),
            "last_reason_detail": report.get("reason_detail"),
            "new_signals_until_retry": 10
        }
        log.info(
            "MODEL_TRAINING_RESULT accepted=%s selected=%s samples=%s train=%s tune=%s test=%s auc=%s avg_return=%s profit_factor=%s reason=%s detail=%s",
            bool(report.get("accepted")), report.get("selected_model"),
            report.get("samples"), report.get("train_samples"),
            report.get("tune_samples"), report.get("test_samples"),
            report.get("auc"), (report.get("test") or {}).get("average_return"),
            (report.get("test") or {}).get("profit_factor"),
            report.get("reason"), report.get("reason_detail")
        )

    champion_id=(state.get("model_artifact") or {}).get("model_id")
    champion_test_baseline=(state.get("model_champion") or {}).get("test") or (state.get("model_training") or {}).get("test") or {}
    performance_monitor=build_champion_performance_monitor(
        state.get("signals",[]),champion_id,baseline=champion_test_baseline,
        rolling_window=100,minimum_global_trades=40,minimum_segment_trades=15
    )
    state["champion_performance_monitor"]=performance_monitor
    if performance_monitor.get("pause_new_entries"):
        # Do not allow unfilled pending entries to become new trades after a
        # degradation alert. Already-open signals remain under normal exit control.
        cancelled=[]
        for pending in state.get("pending_entries",[]):
            item=dict(pending)
            item.update({"status":"CANCELLED","cancel_reason":"champion_performance_degraded",
                         "expired_ts":int(datetime.now(timezone.utc).timestamp()*1000)})
            cancelled.append(item)
        if cancelled:
            state["pending_entry_history"]=(state.get("pending_entry_history",[])+cancelled)[-200:]
            state["pending_entries"]=[]
            log.warning("CHAMPION_PERFORMANCE_GUARD cancelled_pending_entries=%s",len(cancelled))
    if performance_monitor.get("pause_new_entries"):
        log.error("CHAMPION_PERFORMANCE_GUARD paused=true reasons=%s rolling=%s",
                  performance_monitor.get("reasons"),performance_monitor.get("rolling"))
    else:
        log.info("CHAMPION_PERFORMANCE_GUARD paused=false status=%s rolling=%s",
                 performance_monitor.get("status"),performance_monitor.get("rolling"))

    closed=[];quality_watchlist=[];pending_signal_candidates=[]
    # Learn from the complete canonical closed-signal history; no extra storage or truncation.
    adaptive_history=state.get("closed_history") or state.get("closed_samples",[])
    # Build strategy cohorts before scanning candidates so this cycle's validated
    # learning can refine Champion-approved candidate ranking immediately.
    adaptive_report=build_adaptive_learning(adaptive_history)
    entry_learning_report=build_entry_learning(adaptive_history)
    # Enforce one active signal per asset, regardless of timeframe.
    open_symbols=_open_signal_symbols(state["signals"],state.get("pending_entries",[]))
    open_symbols |= _open_signal_symbols(state["shadow_signals"],state.get("shadow_pending_entries",[]))
    for symbol,frames in market.items():
        for tf,candles in frames.items():
            if len(candles)<30:continue
            pattern_hits=detect_patterns(candles,cfg.pattern_window)
            for pat in pattern_hits:
                key=f"{symbol}:{tf}:{pat['name']}"
                if key not in state["patterns"]:state["patterns"].append(key)
            base_vector=vectorize(candles,registry)
            # Preserve the historical core+news prefix; all evolved features are appended after it.
            ordered_vector=np.concatenate((base_vector[core_indices],np.asarray(news_features,dtype=np.float32),
                                           base_vector[evolved_indices],market_context_vector(tf)))
            vector=np.asarray(ordered_vector,dtype=np.float32)
            decision_diagnostics=predict_decision_heads(vector,state.get("decision_policy",{}))
            artifact=state.get("model_artifact", {})
            champion_status=state.get("champion_status",{})
            champion_ready=_champion_identity_matches(artifact,champion_status,feature_schema_hash)
            if champion_status.get("active") and not champion_ready:
                state["champion_status"]={**champion_status,"active":False,
                    "status":"identity_mismatch","reason_code":"champion_identity_mismatch",
                    "reason":"L'identité, le seuil ou le schéma du modèle chargé ne correspond pas au Champion approuvé."}
                state["model_connected"]=False
            model_probability=None
            if champion_ready:
                try:
                    model_probability=ModelTournament.predict(artifact,vector,model)
                    if model_probability is None or not math.isfinite(float(model_probability)):
                        raise ValueError("Champion prediction is empty or non-finite")
                    model_probability=float(model_probability)
                except Exception as exc:
                    champion_ready=False
                    model_connected=False
                    state["model_connected"]=False
                    state["champion_status"]={"active":False,"status":"prediction_error",
                        "reason_code":"champion_prediction_failed",
                        "reason":"Échec de prédiction du Champion : "+str(exc)[:400],
                        "selected_model":artifact.get("selected_model"),
                        "feature_schema_hash":artifact.get("feature_schema_hash")}
                    log.exception("CHAMPION_PREDICTION_FAILED selected=%s",
                                  artifact.get("selected_model"))
            key=(symbol,tf)
            quality=signal_quality(candles,cfg.fee_rate,cfg.slippage_rate,ticker=tickers.get(symbol),
                higher_timeframes=frames,timeframe=tf,
                min_quality_score=cfg.signal_quality_min_score,
                min_quote_volume_24h=cfg.min_quote_volume_24h,
                max_spread_pct=cfg.max_signal_spread_pct)
            # Before the first Champion, use the technical-analysis composite as
            # the signal score. It evaluates trend, momentum, volume, candle shape,
            # volatility and timeframe context; liquidity/spread remain diagnostics,
            # not independent hard execution gates.
            technical_score=max(0.0,min(1.0,
                float(quality.get("quality_score",0.0))/100.0 + news_adjustment))
            decision_probability=float(model_probability) if champion_ready else None
            decision_source="validated_champion_model" if champion_ready else "champion_unavailable_no_entry"
            raw_score=decision_probability if decision_probability is not None else 0.0
            market_quality_score=float(np.clip(float(quality.get("quality_score",0.0)),0.0,100.0))
            market_quality_multiplier=0.75+0.25*market_quality_score/100.0
            ranking_adjustment,ranking_diagnostics=_validated_head_rank_adjustment(
                decision_diagnostics,state.get("decision_policy",{})
            )
            pre_learning_score=float(np.clip(raw_score*market_quality_multiplier*ranking_adjustment,0.0,1.0))
            score=pre_learning_score
            head_gate=evaluate_decision_heads(decision_diagnostics,state.get("decision_policy",{}))
            entry_tier=(_model_entry_tier(model_probability,artifact,quality,cfg)
                        if champion_ready and head_gate.get("accepted") else None)
            model_threshold=artifact.get("threshold") if champion_ready else None
            quality_watchlist.append({"symbol":symbol,"timeframe":tf,"raw_score":raw_score,
                                      "champion_probability":model_probability if champion_ready else None,
                                      "champion_threshold":model_threshold,
                                      "market_quality_score":market_quality_score,
                                      "market_quality_multiplier":market_quality_multiplier,
                                      "validated_heads_multiplier":ranking_adjustment,
                                      "pre_learning_score":pre_learning_score,
                                      "score":float(score),"final_ranking_score":float(score),
                                      "model_probability":model_probability,
                                      "baseline_score":technical_score,
                                      "model_threshold":model_threshold,
                                      "decision":quality.get("decision","unrated"),
                                      "decision_source":decision_source,
                                      "entry_eligibility":(
                                          "CHAMPION_PERFORMANCE_GUARD_PAUSED"
                                          if champion_ready and entry_tier is not None and performance_monitor.get("pause_new_entries")
                                          else entry_tier
                                          if entry_tier is not None
                                          else head_gate.get("reason","mandatory_heads_rejected")
                                          if champion_ready and not head_gate.get("accepted")
                                          else "CHAMPION_UNAVAILABLE" if not champion_ready
                                          else "BELOW_CHAMPION_THRESHOLD"
                                      ),
                                      "decision_explanation":{
                                          "accepted":entry_tier is not None,
                                          "reason":(
                                              "champion_performance_degraded"
                                              if champion_ready and entry_tier is not None and performance_monitor.get("pause_new_entries")
                                              else "all_four_heads_approved_and_champion_threshold_met"
                                              if champion_ready and entry_tier is not None
                                              else head_gate.get("reason") if champion_ready and not head_gate.get("accepted")
                                              else "champion_unavailable_no_entry" if not champion_ready
                                              else "below_champion_threshold"
                                          ),
                                          "probability":model_probability if champion_ready else None,
                                          "threshold":model_threshold,"source":decision_source,
                                          "champion_status":state.get("champion_status",{}),
                                          "mandatory_head_gate":head_gate
                                      },
                                      "multi_head_diagnostics":decision_diagnostics,
                                      "validated_head_ranking":ranking_diagnostics,
                                      "market_regime":current_regime.get("regime","unknown"),
                                      "quality":quality})
            active=sum(x["status"]=="OPEN" for x in state["signals"])
            shadow_observer_candidate=(
                not champion_ready
                and quality.get("decision")=="pass"
                and technical_score>=float(cfg.min_signal_score)
            )
            if (champion_ready and entry_tier is not None) or shadow_observer_candidate:
                entry_patterns=detect_entry_patterns(candles,cfg.pattern_window)
                candidate_strategies=sorted({str(pat.get("name")) for pat in entry_patterns if pat.get("name")})
                trade_plan=_build_model_trade_plan(
                    candles,tf,candidate_strategies,state.get("closed_samples",[]),
                    current_regime.get("regime","unknown"), features=vector,
                    policy=state.get("decision_policy",{})
                )
                if trade_plan:
                    entry_adjustment=entry_learning_adjustment(
                        entry_learning_report,symbol,tf,trade_plan.get("entry_region","unknown")
                    )
                    if entry_adjustment.get("applied"):
                        plan_entry=float(trade_plan["entry"])
                        original_pullback=max(0.0,(plan_entry-float(trade_plan["entry_zone_low"]))/plan_entry)
                        adjusted_pullback=min(0.04,original_pullback*float(entry_adjustment["pullback_multiplier"]))
                        trade_plan["entry_zone_low"]=max(plan_entry*(1.0-adjusted_pullback),1e-12)
                        trade_plan["entry_preferred"]=trade_plan["entry_zone_low"]+(float(trade_plan["entry_zone_high"])-trade_plan["entry_zone_low"])*0.35
                    strategy_adjustment=strategy_learning_adjustment(
                        adaptive_report,candidate_strategies,tf,
                        current_regime.get("regime","unknown")
                    )
                    # Strategy learning refines ranking only after Champion has
                    # approved the candidate; it cannot alter probability or threshold.
                    entry_score_multiplier=float(entry_adjustment.get("score_multiplier",1.0))
                    strategy_score_multiplier=float(strategy_adjustment.get("score_multiplier",1.0))
                    candidate_score=(float(score)*entry_score_multiplier*strategy_score_multiplier
                        if champion_ready else float(technical_score))
                    ranking_breakdown={
                        "champion_probability":model_probability if champion_ready else None,
                        "champion_threshold":model_threshold if champion_ready else None,
                        "market_quality_score":market_quality_score,
                        "market_quality_multiplier":market_quality_multiplier,
                        "validated_heads_multiplier":ranking_adjustment,
                        "pre_learning_score":float(score),
                        "entry_learning_multiplier":entry_score_multiplier,
                        "strategy_learning_multiplier":strategy_score_multiplier,
                        "final_ranking_score":float(candidate_score),
                        "ranking_formula":"Champion probability × market quality multiplier × validated-head multiplier × entry-learning multiplier × strategy-learning multiplier"
                    }
                    for watch_row in reversed(quality_watchlist):
                        if watch_row.get("symbol")==symbol and watch_row.get("timeframe")==tf:
                            watch_row.update(ranking_breakdown)
                            watch_row["score"]=float(candidate_score)
                            break
                    candidate_ranking={**ranking_diagnostics,
                        "entry_learning":entry_adjustment,
                        "strategy_learning":strategy_adjustment}
                    shadow_only=not champion_ready
                    candidate_model_id=artifact.get("model_id") if champion_ready else None
                    candidate_probability=float(model_probability) if champion_ready else float(technical_score)
                    candidate_threshold=float(model_threshold) if champion_ready else float(cfg.min_signal_score)
                    candidate_source="validated_champion_model" if champion_ready else "shadow_observer_technical"
                    ticker=tickers.get(symbol) or {}
                    try:
                        live_price=float(ticker.get("last") or 0.0)
                        if not math.isfinite(live_price) or live_price<=0:
                            bid=float(ticker.get("bid") or 0.0)
                            ask=float(ticker.get("ask") or 0.0)
                            live_price=(bid+ask)/2.0 if bid>0 and ask>0 else float(candles[-1]["close"])
                    except (TypeError,ValueError,OverflowError):
                        live_price=float(candles[-1]["close"])
                    pending_signal_candidates.append({
                        "symbol":symbol,"timeframe":tf,"entry_price":live_price,
                        "entry_ts":int(datetime.now(timezone.utc).timestamp()*1000),
                        "score":candidate_score,"raw_score":float(raw_score),
                        "ranking_breakdown":ranking_breakdown,
                        "decision_probability":candidate_probability,
                        "model_probability":candidate_probability,
                        "model_id":candidate_model_id,
                        "model_version":(artifact.get("model_version") or artifact.get("selected_model")) if champion_ready else "shadow_observer",
                        "champion_accepted_at":artifact.get("accepted_at") or (state.get("model_champion") or {}).get("accepted_at"),
                        "baseline_technical_score":float(technical_score),
                        "model_threshold":candidate_threshold,"entry_tier":entry_tier or "SHADOW",
                        "decision_source":candidate_source,"quality":quality,
                        "_shadow_only":shadow_only,
                        "decision_explanation":{
                            "accepted":True,
                            "reason":"all_four_heads_approved_and_champion_threshold_met" if champion_ready else "shadow_observer_technical_candidate",
                            "probability":candidate_probability,"threshold":candidate_threshold,
                            "source":candidate_source,
                            "mandatory_head_gate":head_gate
                        },
                        "multi_head_diagnostics":decision_diagnostics,
                        "mandatory_head_gate":head_gate,
                        "validated_head_ranking":candidate_ranking,
                        "entry_learning_adjustment":entry_adjustment,
                        "trade_plan":trade_plan,"vector":vector.copy(),
                        "feature_schema_hash":feature_schema_hash,
                        "market_regime":current_regime.get("regime","unknown"),
                        "news_adjustment":news_adjustment,"news_features":list(news_features),
                    })
    # Freeze the top 10 ranked candidates first. Skip open/duplicate assets afterward;
    # never backfill from rank 51+, whether or not a Champion is active.
    champion_active=bool(state.get("champion_status",{}).get("active"))
    selected_candidates,selection_budget=_select_pre_champion_candidates(
        pending_signal_candidates,open_symbols,limit=10
    )
    selected_rank_by_key={(row.get("symbol"),row.get("timeframe")):row.get("_selection_rank")
                          for row in selected_candidates}
    probability_order=sorted(quality_watchlist,key=lambda row:float(row.get("raw_score",0.0)),reverse=True)
    probability_rank_by_key={(row.get("symbol"),row.get("timeframe")):rank
                             for rank,row in enumerate(probability_order,start=1)}
    for watch_row in quality_watchlist:
        key=(watch_row.get("symbol"),watch_row.get("timeframe"))
        watch_row["champion_probability_rank"]=probability_rank_by_key.get(key)
        watch_row["final_score_rank"]=None
        watch_row["top_10_selection_rank"]=selected_rank_by_key.get(key)
        watch_row["rank_change_vs_champion"]=(
            probability_rank_by_key[key]-selected_rank_by_key[key]
            if key in probability_rank_by_key and key in selected_rank_by_key else None
        )
    # Observe a small, independent cohort just below the live top ten. These
    # shadow entries are excluded from live duplicate guards and live performance.
    counterfactual_blocked_symbols=set(open_symbols)
    counterfactual_blocked_symbols |= _open_signal_symbols(
        state["counterfactual_signals"],state["counterfactual_pending_entries"]
    )
    counterfactual_candidates=counterfactual_opportunity_shortlist(
        pending_signal_candidates,counterfactual_blocked_symbols,selected_candidates,top_n=10,limit=5
    ) if champion_active else []
    # Use a fresh timestamp after model inference/training, close to the actual
    # decision and ticker snapshot used to create each pending entry.
    pending_now=int(datetime.now(timezone.utc).timestamp()*1000)
    shadow_mode=bool(performance_monitor.get("pause_new_entries") or not champion_active)
    for candidate in counterfactual_candidates:
        pending=_make_pending_entry(candidate,pending_now)
        pending["counterfactual_shadow"]=True
        live=float(candidate.get("entry_price") or 0.0)
        low=float(pending["entry_zone_low"]); high=float(pending["entry_zone_high"])
        if low<=live<=high:
            signal=_activate_pending_entry(pending,live,pending_now,cfg)
            signal.update({"signal_type":"SHADOW","decision_source":"counterfactual_shadow",
                           "sample_source":"counterfactual_shadow","counterfactual_shadow":True,
                           "shadow_origin_model_id":candidate.get("model_id")})
            state["counterfactual_signals"].append(signal)
        else:
            state["counterfactual_pending_entries"].append(pending)
    if counterfactual_candidates:
        log.info("COUNTERFACTUAL_SHADOW_SELECTION selected=%s pending=%s open=%s live_authority=none",
                 len(counterfactual_candidates),len(state["counterfactual_pending_entries"]),
                 sum(1 for row in state["counterfactual_signals"] if row.get("status")=="OPEN"))
    # Closed counterfactual signals have already been converted to durable learning
    # samples above; retain only active positions here so a 48h hold is never truncated.
    state["counterfactual_signals"]=[
        row for row in state["counterfactual_signals"] if row.get("status")=="OPEN"
    ]
    for candidate in selected_candidates:
        symbol=candidate["symbol"]
        if symbol in open_symbols:
            continue
        plan=candidate["trade_plan"]
        quality=candidate["quality"]
        pending=_make_pending_entry(candidate,pending_now)
        live=float(candidate.get("entry_price") or 0.0)
        low=float(plan["entry_zone_low"]); high=float(plan["entry_zone_high"])
        if shadow_mode or candidate.get("_shadow_only"):
            pending["shadow_validation"]=True
            if low<=live<=high:
                signal=_activate_pending_entry(pending,live,pending_now,cfg)
                signal["signal_type"]="SHADOW"
                signal["decision_source"]="shadow_validation"
                signal["sample_source"]="shadow"
                signal["shadow_origin_model_id"]=candidate.get("model_id")
                state["shadow_signals"].append(signal)
                log.info("SHADOW_ENTRY_IMMEDIATE symbol=%s price=%s zone=[%s,%s]",
                         symbol,live,low,high)
            else:
                state["shadow_pending_entries"].append(pending)
                log.info("SHADOW_ENTRY_PENDING symbol=%s price=%s zone=[%s,%s] expires_at=%s",
                         symbol,live,low,high,pending["expires_at"])
            open_symbols.add(symbol)
            continue
        if low<=live<=high:
            signal=_activate_pending_entry(pending,live,pending_now,cfg)
            signal["market_memory"]=market_memory(
                candidate["vector"],state.get("closed_samples",[]),
                market_regime=candidate["market_regime"],timeframe=candidate["timeframe"]
            )
            signal["news_context"]={
                "adjustment":round(candidate["news_adjustment"],6),
                "features":candidate["news_features"],
                "model_probability":candidate["model_probability"],
                "news_items_24h":len(state.get("news",[])),
                "economic_events_24h":len(state.get("economic_events",[]))
            }
            state["signals"].append(signal)
            log.info("SMART_ENTRY_IMMEDIATE symbol=%s price=%s zone=[%s,%s]",
                     symbol,live,low,high)
        else:
            pending["candidate"]["market_memory"]=market_memory(
                candidate["vector"],state.get("closed_samples",[]),
                market_regime=candidate["market_regime"],timeframe=candidate["timeframe"]
            )
            pending["candidate"]["news_context"]={
                "adjustment":round(candidate["news_adjustment"],6),
                "features":candidate["news_features"],
                "model_probability":candidate["model_probability"],
                "news_items_24h":len(state.get("news",[])),
                "economic_events_24h":len(state.get("economic_events",[]))
            }
            state["pending_entries"].append(pending)
            log.info("SMART_ENTRY_PENDING symbol=%s price=%s zone=[%s,%s] expires_at=%s",
                     symbol,live,low,high,pending["expires_at"])
        open_symbols.add(symbol)
    state["recovery_engine"]=_build_recovery_status(
        performance_monitor,state["shadow_signals"],state["shadow_pending_entries"],
        state["shadow_closed_samples"],state.get("model_training_status",{}),
        champion_available=champion_active
    )
    state["recovery_engine"].update({
        "last_shadow_outcomes_closed":len(shadow_closed),
        "last_training_attempt_at":(state.get("model_training") or {}).get("trained_at"),
        "last_promotion_at":(state.get("model_champion") or {}).get("accepted_at"),
        "active_champion_model_id":(state.get("model_artifact") or {}).get("model_id"),
        "counterfactual_shadow_open":sum(1 for row in state.get("counterfactual_signals",[]) if row.get("status")=="OPEN"),
        "counterfactual_shadow_pending":sum(1 for row in state.get("counterfactual_pending_entries",[]) if row.get("status","PENDING_ENTRY")=="PENDING_ENTRY"),
        "counterfactual_closed_total":sum(1 for row in state.get("shadow_closed_samples",[]) if row.get("sample_source")=="counterfactual_shadow"),
        "counterfactual_candidates_this_cycle":len(counterfactual_candidates),
        "counterfactual_live_authority":"none",
        "counterfactual_live_duplicate_guard":"excluded"
    })
    state["pre_champion_signal_selection"]={
        "enabled":True,"champion_required":True,
        "champion_active":champion_active,"no_champion_action":"no_new_signals",
        "limit_per_cycle":10,
        "candidates_this_cycle":len(pending_signal_candidates),
        "selected_this_cycle":len(selected_candidates),
        "selection_details":selection_budget,
        "open_asset_rule":"one_open_or_pending_entry_per_asset_across_all_timeframes",
        "entry_execution":"wait_for_smart_zone_touch",
        "pending_entries":len(state.get("pending_entries",[])),
        "ranking":"quality_adjusted_score_desc_top_10_no_backfill",
        "live_entry_gate":"champion_threshold_and_all_four_walk_forward_validated_heads",
        "mandatory_decision_heads":decision_policy_readiness(state.get("decision_policy",{}))
    }
    # Existing signals were advanced before Champion selection and market scoring.
    # Keep the complete closed-signal history; SQLite is the durable canonical store.
    # Migrate the complete canonical history before any feature-dependent learner.
    # This preserves every original row while giving current-schema consumers a
    # consistent feature vector; incompatible rows remain in canonical storage.
    all_mutation_samples=[row for row in state.get("closed_samples",[]) if isinstance(row,dict)]
    compatible_closed_samples,schema_migration_failures=_migrate_samples_to_schema(
        all_mutation_samples,feature_schemas,feature_names,feature_schema_hash)
    schema_migration_report={
        "source_samples":len(all_mutation_samples),
        "compatible_samples":len(compatible_closed_samples),
        "incompatible_samples":schema_migration_failures,
        "current_schema_samples":sum(1 for row in all_mutation_samples
                                     if row.get("feature_schema_hash")==feature_schema_hash),
        "migrated_samples":max(0,len(compatible_closed_samples)-sum(
            1 for row in all_mutation_samples if row.get("feature_schema_hash")==feature_schema_hash))
    }

    # Decision heads must keep learning while live entries are paused. Use the
    # independent shadow ledger as additional labelled market outcomes; keep source
    # tags and never feed these rows into the live Champion performance monitor.
    policy_input_size=len(feature_names)
    current_policy=state.get("decision_policy") or {}
    policy_training_samples,policy_training_data=_build_decision_policy_training_cohort(
        state.get("closed_samples",[]),state.get("shadow_closed_samples",[]),
        feature_schemas,feature_names,feature_schema_hash
    )
    policy_sample_delta=len(policy_training_samples)-int(current_policy.get("input_samples",0) or 0)
    policy_training_data.update({
        "previous_policy_input_samples":int(current_policy.get("input_samples",0) or 0),
        "new_samples_since_policy_training":policy_sample_delta,
        "training_due":bool(
            not current_policy or int(current_policy.get("version",0) or 0)<5
            or current_policy.get("input_size") != policy_input_size
            or current_policy.get("feature_schema_hash") != feature_schema_hash
            or current_policy.get("schema_incompatible_samples",0)>0
            or policy_sample_delta>=10 or policy_sample_delta<0
        )
    })
    state["decision_policy_training_data"]=policy_training_data
    if policy_training_data["training_due"]:
        state["decision_policy"]=train_decision_policy(
            policy_training_samples, expected_features=policy_input_size,
            expected_schema_hash=feature_schema_hash
        )
        state["decision_policy"]["trained_at"]=datetime.now(timezone.utc).isoformat()
        state["decision_policy"]["schema_migration"]={
            **dict(schema_migration_report),
            "policy_training_live_samples":policy_training_data["live_samples"],
            "policy_training_shadow_samples":policy_training_data["shadow_samples"],
            "policy_training_compatible_samples":policy_training_data["compatible_samples"],
            "policy_training_schema_incompatible_samples":policy_training_data["schema_incompatible_samples"]
        }
        state["decision_policy"]["training_data_sources"]=["live","shadow"]

    # Deep Pattern Discovery uses every closed sample, but runs in batches instead
    # of repeating an expensive full-history search after every single closure.
    prior_patterns=state.get("pattern_discovery") or {}
    current_learning_count=len(state.get("closed_samples",[]))
    prior_pattern_count=int(prior_patterns.get("source_samples",prior_patterns.get("samples",0)) or 0)
    new_discovery_samples=current_learning_count-prior_pattern_count
    discovery_due=(not prior_patterns
        or prior_patterns.get("feature_schema_hash") != feature_schema_hash
        or new_discovery_samples >= 25
        or new_discovery_samples < 0
        or str(prior_patterns.get("status","")).startswith("insufficient"))
    if discovery_due:
        # Interaction discovery requires identical feature semantics, not merely equal vector width.
        # Use isolated rows: discovery removes the inserted news feature block,
        # while mutation validation still needs the full current feature vector.
        pattern_samples=[dict(sample) for sample in compatible_closed_samples]
        profiler.mark("sample_schema_migration")
        # Strip both inserted news features and the trailing market-context
        # one-hot block, preserving exact registry feature order.
        pattern_samples,registry_feature_names,pattern_projection_invalid=(
            _project_pattern_discovery_samples(
                pattern_samples,core_indices,evolved_indices,len(news_features),
                feature_names,registry
            )
        )
        state["pattern_discovery"]=discover_feature_interactions(
            pattern_samples, registry_feature_names,
            max_features=18, min_total_samples=120,
            min_train=20, min_validation=8, min_test=12, max_patterns=12
        )
        state["pattern_discovery"]["feature_schema_hash"]=feature_schema_hash
        state["pattern_discovery"]["source_samples"]=current_learning_count
        state["pattern_discovery"]["schema_migration_incompatible_samples"]=schema_migration_failures
        state["pattern_discovery"]["schema_migration_compatible_samples"]=len(pattern_samples)
        state["pattern_discovery"]["projection_invalid_samples"]=pattern_projection_invalid
        state["pattern_discovery"]["updated_at"]=datetime.now(timezone.utc).isoformat()
        pattern_archive={item.get("id"):item for item in state.get("pattern_feature_archive",[]) if item.get("id")}
        for pattern in (state["pattern_discovery"].get("validated_patterns") or []):
            conditions=pattern.get("condition") or []; thresholds=pattern.get("feature_thresholds") or {}
            if len(conditions)!=2 or not thresholds.get("left") or not thresholds.get("right"): continue
            effect=float(pattern.get("test_effect_vs_baseline") or 0)
            if int(pattern.get("samples") or 0)<30: continue
            if pattern.get("type")=="winning" and (effect<=0 or float(pattern.get("average_return") or 0)<=0
                    or float(pattern.get("profit_factor") or 0)<=1.05): continue
            if pattern.get("type")=="loss_risk" and (effect>=0 or float(pattern.get("average_return") or 0)>=0): continue
            seed=(str(conditions)+str(thresholds)+str(pattern.get("type")))
            pattern_id="discovered_pattern_"+hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]
            pattern_archive[pattern_id]={"id":pattern_id,"kind":"pattern_gate",
                "left_feature":conditions[0].get("feature"),"left_bin":["low","medium","high"].index(conditions[0].get("bin")),
                "right_feature":conditions[1].get("feature"),"right_bin":["low","medium","high"].index(conditions[1].get("bin")),
                "left_thresholds":thresholds["left"],"right_thresholds":thresholds["right"],
                "pattern_type":pattern.get("type"),"origin":"discovered_pattern",
                "samples":pattern.get("samples"),"average_return":pattern.get("average_return"),
                "profit_factor":pattern.get("profit_factor"),"test_effect_vs_baseline":pattern.get("test_effect_vs_baseline"),
                "status":"validated_candidate"}
        state["pattern_feature_archive"]=list(pattern_archive.values())[-200:]

    training_record=state.get("model_training",{})
    trained_at=training_record.get("trained_at")
    history=state.get("ai_history")
    if not isinstance(history,list):
        history=[]
    last_history_stamp=history[-1].get("trained_at") if history and isinstance(history[-1],dict) else None
    if trained_at and last_history_stamp!=trained_at:
        history.append({
            "trained_at":trained_at,"samples":training_record.get("samples",0),
            "selected_model":training_record.get("selected_model"),
            "accepted":bool(training_record.get("accepted",False)),
            "auc":(training_record.get("test") or {}).get("auc"),
            "average_return":(training_record.get("test") or {}).get("average_return"),
            "profit_factor":(training_record.get("test") or {}).get("profit_factor"),
            "brier":(training_record.get("test") or {}).get("brier"),
            "calibration_status":(training_record.get("calibration") or {}).get("status"),
            "dataset_fingerprint":(training_record.get("data_quality") or {}).get("dataset_fingerprint")
        })
        state["ai_history"]=history[-200:]
    profiler.mark("pattern_discovery")
    previous_generations=state.get("mutation_history",[])
    stagnation=0
    for generation_row in reversed(previous_generations):
        # A candidate passing validation is not a genetic improvement until it
        # is actually promoted. Legacy generations without this field count as
        # unpromoted rather than falsely resetting the stagnation clock.
        if int(generation_row.get("promoted",0) or 0)>0: break
        stagnation+=1
    evolutionary_parents=state.get("mutation_archive",[])+state.get("mutation_candidates",[])
    raw_candidates=mutate_candidates(registry,cfg.mutation_batch_size,
        generation=state["stats"].get("cycles",0),parents=evolutionary_parents,
        stagnation=stagnation)
    # Genetic candidates must be tested only against the exact feature schema
    # that produced the current registry. Historical incompatible rows remain stored.
    compatible_mutation_samples=compatible_closed_samples
    state["mutation_candidates"]=validate_mutations(
        registry,raw_candidates,compatible_mutation_samples,min_samples=150,
        expected_schema_hash=feature_schema_hash,feature_names=feature_names
    )
    # Keep per-candidate rejection evidence for later dashboard audits.
    state.setdefault("mutation_rejection_archive",[]).extend([
        {**candidate,"rejected_at":datetime.now(timezone.utc).isoformat()}
        for candidate in state["mutation_candidates"] if candidate.get("status")=="rejected"
    ])
    state["mutation_rejection_archive"]=state["mutation_rejection_archive"][-500:]
    mutation_validation=(state["mutation_candidates"][0].get("walk_forward",{}).get("validation",{})
                         if state["mutation_candidates"] else {})
    state["mutation_validation"]={
        **mutation_validation,
        "input_samples":len(all_mutation_samples),
        "schema_compatible_samples":len(compatible_mutation_samples),
        "schema_incompatible_samples":schema_migration_failures,
        "schema_migrated_samples":len(compatible_mutation_samples)-len([r for r in all_mutation_samples if r.get("feature_schema_hash")==feature_schema_hash]),
        "required_samples":150
    }
    # Keep an auditable archive of candidates that passed every walk-forward fold.
    archive={item.get("id"):item for item in state.get("mutation_archive",[]) if item.get("id")}
    for candidate in state["mutation_candidates"]:
        if candidate.get("status")=="validated_candidate":
            archive[candidate["id"]]={**candidate,"generation":state["stats"].get("cycles",0)+1,
                "recorded_at":datetime.now(timezone.utc).isoformat()}
    state["mutation_archive"]=sorted(
        archive.values(),
        key=lambda item:((item.get("walk_forward") or {}).get("auc") or 0.0,
                         (item.get("walk_forward") or {}).get("average_return") or 0.0),
        reverse=True
    )[:100]
    state.setdefault("mutation_history",[]).append({
        "generation":state["stats"].get("cycles",0)+1,
        "tested":len(state["mutation_candidates"]),
        "validated":sum(1 for item in state["mutation_candidates"] if item.get("status")=="validated_candidate"),
        "promoted":int(mutation_promotions+pattern_promotions),
        "rejected":sum(1 for item in state["mutation_candidates"] if item.get("status")=="rejected"),
        "pending":sum(1 for item in state["mutation_candidates"] if item.get("status")=="pending_data"),
        "rejection_reasons":_mutation_rejection_summary(state["mutation_candidates"])
    })
    state["mutation_history"]=state["mutation_history"][-200:]
    profiler.mark("genetic_mutation_validation")
    validated_now=sum(1 for item in state["mutation_candidates"] if item.get("status")=="validated_candidate")
    state["genetic_evolution_status"]={
        "generation":state["stats"].get("cycles",0)+1,
        "consecutive_generations_without_promotion":0 if mutation_promotions>0 else stagnation+1,
        "stagnation_phase":("breakthrough_exploration" if stagnation>=30 else
            "high_diversity" if stagnation>=20 else "expanded_recombination" if stagnation>=10 else
            "adaptive_exploration" if stagnation>=5 else "balanced_search"),
        "search_strategy":"elite_recombination_plus_seeded_diverse_exploration",
        "promotion_rule":"three_purged_walk_forward_folds_then_append_only_feature_promotion",
        "promoted_mutation_features":sum(1 for item in state.get("mutation_archive",[]) if item.get("promotion_status")=="active"),
        "promoted_pattern_features":sum(1 for item in state.get("pattern_feature_archive",[]) if item.get("status")=="active"),
        "candle_pattern_features":sum(1 for item in registry if item.get("origin")=="candle_pattern"),
        "architecture_candidate":state.get("genetic_architecture_candidate",{}),
        "architecture_trials":len(state.get("genetic_architecture_archive",[]))
    }
    state["ai_intelligence"]=build_ai_intelligence(
        state.get("closed_samples",[]),registry,state.get("model_training",{}),
        state.get("mutation_candidates",[])
    )
    state["ai_intelligence"]["pre_champion_signal_selection"]=state.get("pre_champion_signal_selection",{})
    state["ai_intelligence"]["champion_status"]=state.get("champion_status",{})
    state["ai_intelligence"]["genetic_evolution"]["evolution_status"]=state.get("genetic_evolution_status",{})
    state["ai_intelligence"]["genetic_evolution"]["architecture"]=state.get("genetic_architecture_candidate",{})
    state["ai_intelligence"]["genetic_evolution"]["architecture_archive"]=state.get("genetic_architecture_archive",[])[-20:]
    state["ai_intelligence"]["genetic_evolution"]["promoted_mutation_features"]=[x for x in state.get("mutation_archive",[]) if x.get("promotion_status")=="active"][-20:]
    state["ai_intelligence"]["genetic_evolution"]["pattern_feature_archive"]=state.get("pattern_feature_archive",[])[-30:]
    state["ai_intelligence"]["market_correlations"]=market_correlations(market)
    state["ai_intelligence"]["portfolio_risk"]=portfolio_risk_monitor(state.get("signals",[]),state["ai_intelligence"]["market_correlations"])
    state["ai_intelligence"]["market_regime"]=current_regime
    state["ai_intelligence"]["strategy_lab"]=strategy_lab_report
    adaptive_report["source"]="canonical_sqlite_closed_samples_with_legacy_json_fallback"
    adaptive_report["source_sample_count"]=len(adaptive_history)
    state["ai_intelligence"]["adaptive_learning"]=adaptive_report
    state["ai_intelligence"]["entry_learning"]=entry_learning_report
    state["entry_learning"]=entry_learning_report
    state["ai_intelligence"]["outcome_learning"]=outcome_learning_insights(
        state.get("closed_samples",[]),feature_names=feature_names,
        min_class_samples=12,discovery_fraction=0.70,max_features=20,
        expected_schema_hash=feature_schema_hash
    )
    state["ai_intelligence"]["model_drift"]=model_drift(
        compatible_closed_samples,[{"id":name} for name in feature_names],
        expected_schema_hash=feature_schema_hash
    )
    state["ai_intelligence"]["model_drift"].update({
        "schema_migration_source_samples":schema_migration_report["source_samples"],
        "schema_migration_compatible_samples":schema_migration_report["compatible_samples"],
        "schema_migration_incompatible_samples":schema_migration_report["incompatible_samples"],
        "schema_migration_migrated_samples":schema_migration_report["migrated_samples"],
        "schema_excluded_samples":schema_migration_report["incompatible_samples"]
    })
    # Research-only AI improvements: never feeds the Champion live-entry gate.
    state["ai_intelligence"]["advanced_research"]=build_advanced_research(
        state.get("closed_samples",[]),
        watchlist=quality_watchlist,
        correlations=state.get("ai_intelligence",{}).get("market_correlations",{}),
        decision_policy=state.get("decision_policy",{}),
        drift=state.get("ai_intelligence",{}).get("model_drift",{}),
        evolution=state.get("genetic_evolution_status",{}),
        execution_signals=state.get("signals",[])
    )
    state["adaptive_learning"]=state["ai_intelligence"]["adaptive_learning"]
    state["ai_intelligence"]["pattern_discovery"]={
        "status":(state.get("pattern_discovery") or {}).get("status","insufficient_history"),
        "samples":(state.get("pattern_discovery") or {}).get("samples",0),
        "source_samples":(state.get("pattern_discovery") or {}).get("source_samples",0),
        "schema_migration_compatible_samples":(state.get("pattern_discovery") or {}).get("schema_migration_compatible_samples",0),
        "schema_migration_incompatible_samples":(state.get("pattern_discovery") or {}).get("schema_migration_incompatible_samples",0),
        "projection_invalid_samples":(state.get("pattern_discovery") or {}).get("projection_invalid_samples",0),
        "features_examined":(state.get("pattern_discovery") or {}).get("features_examined",0),
        "candidate_patterns":(state.get("pattern_discovery") or {}).get("candidate_patterns",0),
        "validated_patterns":(state.get("pattern_discovery") or {}).get("validated_patterns",[]),
        "winning_patterns":(state.get("pattern_discovery") or {}).get("winning_patterns",[]),
        "loss_patterns":(state.get("pattern_discovery") or {}).get("loss_patterns",[]),
        "test_baseline":(state.get("pattern_discovery") or {}).get("test_baseline"),
        "validation":(state.get("pattern_discovery") or {}).get("validation"),
        "updated_at":(state.get("pattern_discovery") or {}).get("updated_at")
    }
    state["ai_intelligence"]["decision_policy"]={
        "version":(state.get("decision_policy") or {}).get("version",1),
        "trained_samples":(state.get("decision_policy") or {}).get("trained_samples",0),
        "input_samples":(state.get("decision_policy") or {}).get("input_samples",0),
        "duplicate_samples":(state.get("decision_policy") or {}).get("duplicate_samples",0),
        "schema_incompatible_samples":(state.get("decision_policy") or {}).get("schema_incompatible_samples",0),
        "strategy_heads":(state.get("decision_policy") or {}).get("strategy_heads",0),
        "supervised_heads":(state.get("decision_policy") or {}).get("head_status",{}),
        "profitability_head_samples":((state.get("decision_policy") or {}).get("heads",{}).get("profitability") or {}).get("samples",0),
        "expected_return_head_samples":((state.get("decision_policy") or {}).get("heads",{}).get("expected_return") or {}).get("samples",0),
        "downside_risk_head_samples":((state.get("decision_policy") or {}).get("heads",{}).get("downside_risk") or {}).get("samples",0),
        "entry_timing_head_samples":((state.get("decision_policy") or {}).get("entry_timing") or {}).get("samples",0),
        "entry_timing_validation":(((state.get("decision_policy") or {}).get("walk_forward_validation") or {}).get("heads") or {}).get("entry_timing",{}),
        "entry_timing_horizon_minutes":((state.get("decision_policy") or {}).get("entry_timing") or {}).get("horizon_minutes",60),
        "training_data":state.get("decision_policy_training_data",{}),
        "live_entry_gate":"champion_threshold_and_all_four_walk_forward_validated_heads",
        "multi_head_role":"all_four_heads_are_mandatory_live_entry_vetoes",
        "mandatory_heads_required":["profitability","expected_return","downside_risk","entry_timing"],
        "mandatory_heads_readiness":decision_policy_readiness(state.get("decision_policy",{})),
        "walk_forward_validation":(state.get("decision_policy") or {}).get("walk_forward_validation",{}),
        "schema_migration":(state.get("decision_policy") or {}).get("schema_migration",{}),
        "level_model_samples":((state.get("decision_policy") or {}).get("levels") or {}).get("samples",0),
        "trained_at":(state.get("decision_policy") or {}).get("trained_at"),
        "status":"multi_head_supervised" if (state.get("decision_policy") or {}).get("heads") else "learning_from_closed_signals"
    }
    final_score_order=sorted(quality_watchlist,key=lambda row:float(row.get("score",0.0)),reverse=True)
    for rank,watch_row in enumerate(final_score_order,start=1):
        watch_row["final_score_rank"]=rank
    state["ai_intelligence"]["signal_quality_watchlist"]=final_score_order[:100]
    profiler.mark("cycle_learning_and_reporting")
    state["performance_profile"]={"updated_at":datetime.now(timezone.utc).isoformat(),
                                  "stages":profiler.rows,"total_seconds":round(time.perf_counter()-profiler.started,3)}
    state["stats"].update({"cycles":state["stats"].get("cycles",0)+1,"symbols_seen":len(symbols),
      "streams_seen":sum(len(v) for v in market.values()),"errors":len(errors),
      "api_error_categories":summarize_api_errors(errors),"api_error_examples":errors[:10],
      "new_closed_signals":len(closed),"news_items_24h":len(state.get("news",[])),
      "economic_events_24h":len(state.get("economic_events",[])),
      "news_sources_ok":state.get("news_stats",{}).get("successful_sources",0),
      "last_cycle_utc":datetime.now(timezone.utc).isoformat()})
    final_artifact=state.get("model_artifact") if isinstance(state.get("model_artifact"),dict) else {}
    previous_champion_status=state.get("champion_status") or {}
    if previous_champion_status.get("reason_code") in {
        "champion_inference_artifact_invalid","champion_prediction_failed"
    }:
        # Preserve the actionable inference failure; do not overwrite it with the
        # misleading generic "weights not loaded" status at cycle end.
        state["champion_status"]=previous_champion_status
    else:
        state["champion_status"]=_champion_connection_status(
            final_artifact,bool(state.get("model_connected",False)),feature_schema_hash,
            schema_compatible=bool(state.get("champion_schema_compatible",False)))
    state["model_connected"]=bool(state["champion_status"].get("active"))
    state["ai_intelligence"]["champion_status"]=state["champion_status"]
    log.info("CHAMPION_STATUS active=%s status=%s reason=%s model=%s",
        state["champion_status"].get("active"),state["champion_status"].get("status"),
        state["champion_status"].get("reason_code"),state["champion_status"].get("selected_model"))
    log.info("Cycle stats: %s",state["stats"])
    return state
