"""Export a compact, public-safe dashboard snapshot from all SQLite shards + current AI state."""
import json
from datetime import datetime, timezone
from pathlib import Path
from .database import get_dashboard_snapshot, MAX_DB_SIZE_BYTES


def _safe_float(value, default=0.0):
    try:
        x=float(value)
        return x if x==x and abs(x)!=float("inf") else default
    except (TypeError,ValueError):
        return default


def _json_safe(value):
    if isinstance(value,dict):return {str(k):_json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_json_safe(v) for v in value]
    if isinstance(value,float):return value if value==value and abs(value)!=float("inf") else None
    return value


def _recent_rows(rows, now=None):
    now=now or datetime.now(timezone.utc)
    cutoff=now.timestamp()-86400
    result=[]
    for row in rows or []:
        try:
            value=row.get("published_at")
            ts=datetime.fromisoformat(str(value).replace("Z","+00:00")).timestamp()
            if cutoff <= ts <= now.timestamp()+600:
                result.append(row)
        except (TypeError,ValueError,OverflowError):
            continue
    return sorted(result,key=lambda x:x.get("published_at",""),reverse=True)



def _compact_public(value, array_limit=30, string_limit=500, depth=0, max_depth=12, key_hint=""):
    """Bound nested diagnostic payloads so the public dashboard stays lightweight."""
    if depth >= max_depth:
        return None
    if isinstance(value, dict):
        result={}
        for key,item in list(value.items())[:100]:
            name=str(key)
            result[name]=_compact_public(item,array_limit,string_limit,depth+1,max_depth,name)
        return result
    if isinstance(value,(list,tuple)):
        rows=list(value)
        limit=None if key_hint in ("open_signals","pending_entry_signals","closed_signals","closed_performance","symbols","strategies","timeframes","regimes") else 20 if key_hint=="news" else array_limit
        if limit is not None and len(rows)>limit:
            rows=rows[-limit:] if key_hint in ("history","mutation_history","patterns","mutation_archive") else rows[:limit]
        return [_compact_public(x,array_limit,string_limit,depth+1,max_depth) for x in rows]
    if isinstance(value,str) and len(value)>string_limit:
        return value[:string_limit]+"…"
    return value


def _signal_summary(row, closed=False):
    """Keep only fields rendered by the public signal tables; never publish feature vectors."""
    common=("id","symbol","timeframe","entry","tp","sl","decision_probability","model_probability","model_threshold","decision_source","model_id","model_version","champion_accepted_at","decision_explanation","multi_head_diagnostics","validated_head_ranking")
    closed_fields=("exit_price","gross_return","net_return","fee_cost_pct",
                   "execution_cost_pct","total_cost_pct","created_ts","closed_ts","exit_reason")
    open_fields=("strategy_selected","entry_zone_low","entry_zone_high","plan_source",
                 "strategy_selection_source","score","created_ts","tp_min_net_pct",
                 "tp_net_target_pct","trailing_progress_net_pct","trailing_progress_ratio",
                 "trailing_locked_net_pct","estimated_spread_pct","estimated_fee_rate",
                 "estimated_slippage_rate")
    fields=common+(closed_fields if closed else open_fields)
    result={key:row.get(key) for key in fields if key in row}
    if not closed:
        quality=row.get("signal_quality")
        if isinstance(quality,dict):
            result["signal_quality"]={k:quality.get(k) for k in
                                      ("status","estimated_net_reward_risk") if k in quality}
        memory=row.get("market_memory")
        if isinstance(memory,dict):
            result["market_memory"]={k:memory.get(k) for k in
                                     ("similar_samples","weighted_win_rate") if k in memory}
    return result


def _json_bytes(value):
    return len(json.dumps(value,ensure_ascii=False,separators=(",",":"),
                          allow_nan=False).encode("utf-8"))

def export_dashboard(db_path, output_path, state):
    snapshot=get_dashboard_snapshot(db_path)
    counts=snapshot["counts"]
    def unpack(rows):
        result=[]
        for row in rows:
            try: result.append(json.loads(row["payload_json"]))
            except (TypeError,json.JSONDecodeError): continue
        return result
    closed=unpack(snapshot["closed_rows"])
    opened=unpack(snapshot["open_rows"])
    closed_count=counts.get("CLOSED",0)
    features=state.get("features",[])
    active_features=sum(1 for f in features if f.get("status")=="active")
    patterns=state.get("patterns",[])
    stats=state.get("stats",{})
    samples=snapshot["samples"]
    champion_meta=state.get("model_champion") or {};champion_artifact=state.get("model_artifact") or {}
    champion_accepted_at=champion_meta.get("accepted_at") or champion_artifact.get("accepted_at") or champion_artifact.get("trained_at")
    champion_model_id=champion_meta.get("model_id") or champion_artifact.get("model_id")
    def _timestamp_ms(value):
        try:
            if isinstance(value,(int,float)):return int(value if value>10**12 else value*1000)
            return int(datetime.fromisoformat(str(value).replace("Z","+00:00")).timestamp()*1000)
        except (TypeError,ValueError,OverflowError):return None
    accepted_ms=_timestamp_ms(champion_accepted_at);champion_closed=[]
    for row in closed:
        if row.get("decision_source")!="validated_champion_model":continue
        row_id=row.get("model_id")
        if champion_model_id and row_id:
            if row_id==champion_model_id:champion_closed.append(row)
        elif accepted_ms is not None and int(row.get("created_ts") or 0)>=accepted_ms:
            champion_closed.append(row)
    champion_returns=[]
    for row in champion_closed:
        try:
            value=float(row.get("net_return"))
            if value==value and abs(value)!=float("inf"):champion_returns.append(value)
        except (TypeError,ValueError,OverflowError):continue
    champion_open_count=0
    for row in opened:
        if row.get("decision_source")!="validated_champion_model":continue
        row_id=row.get("model_id")
        if champion_model_id and row_id:
            champion_open_count+=int(row_id==champion_model_id)
        elif accepted_ms is not None and int(row.get("created_ts") or 0)>=accepted_ms:
            champion_open_count+=1
    champion_wins=sum(1 for value in champion_returns if value>0);champion_losses=sum(1 for value in champion_returns if value<0)
    gains=sum(value for value in champion_returns if value>0);losses=-sum(value for value in champion_returns if value<0)
    compounded=1.0
    for value in champion_returns:compounded*=1.0+value
    champion_performance={"model_id":champion_model_id,
        "model_version":champion_meta.get("model_version") or champion_meta.get("selected_model") or champion_artifact.get("selected_model"),
        "accepted_at":champion_accepted_at,
        "cohort_basis":"model_id" if champion_model_id else ("created_ts_after_acceptance" if accepted_ms is not None else "decision_source_legacy"),
        "closed_signals":len(champion_returns),
        "open_signals":champion_open_count,
        "wins":champion_wins,"losses":champion_losses,
        "win_rate":champion_wins/len(champion_returns) if champion_returns else None,
        "average_return":sum(champion_returns)/len(champion_returns) if champion_returns else None,
        "sum_net_return":sum(champion_returns),"compounded_return":compounded-1.0 if champion_returns else None,
        "profit_factor":gains/losses if losses else (999.0 if gains else 0.0)}
    news_rows=_recent_rows(state.get("news",[]))
    news_positive=sum(1 for x in news_rows if x.get("sentiment")=="positive")
    news_negative=sum(1 for x in news_rows if x.get("sentiment")=="negative")
    news_neutral=sum(1 for x in news_rows if x.get("sentiment")=="neutral")
    news_directional=news_positive+news_negative
    news_scores=[_safe_float(x.get("sentiment_score")) for x in news_rows]
    news_avg_score=(sum(news_scores)/len(news_scores)) if news_scores else 0.0
    news_sources={}
    for item in news_rows:
        source=str(item.get("source") or "Unknown")
        news_sources[source]=news_sources.get(source,0)+1
    news_overview={
        "total":len(news_rows),
        "positive":news_positive,"negative":news_negative,"neutral":news_neutral,
        "positive_pct":(news_positive/len(news_rows)) if news_rows else 0.0,
        "negative_pct":(news_negative/len(news_rows)) if news_rows else 0.0,
        "neutral_pct":(news_neutral/len(news_rows)) if news_rows else 0.0,
        "sentiment_index":round(50.0+50.0*max(-1.0,min(1.0,news_avg_score)),1),
        "high_impact":sum(1 for x in news_rows if x.get("impact")=="high"),
        "medium_impact":sum(1 for x in news_rows if x.get("impact")=="medium"),
        "low_impact":sum(1 for x in news_rows if x.get("impact")=="low"),
        "top_sources":[{"name":name,"count":count} for name,count in
                       sorted(news_sources.items(),key=lambda pair:(-pair[1],pair[0]))[:5]],
        "directional_articles":news_directional
    }
    # Exit-method statistics use the complete closed SQLite history, not the 100-row UI table.
    exit_reason_groups={
        "tp":{"TAKE_PROFIT","TP_HIT","TAKE_PROFIT_HIT"},
        "sl":{"STOP_LOSS","SL_HIT","STOP_LOSS_HIT"},
        "trailing":{"TRAILING_STOP","TRAILING_SL","SL_TRAILING","TRAILING_STOP_HIT"},
        "time_exit":{"TIME_EXIT","TIME_EXIT_HIT","MAX_HOLD_TIME","TIME_LIMIT","EXPIRED_48H"},
    }
    normalized_reasons=[str(row.get("exit_reason") or "").strip().upper() for row in closed]
    exit_statistics={"total":len(closed)}
    for group,aliases in exit_reason_groups.items():
        count=sum(1 for reason in normalized_reasons if reason in aliases)
        exit_statistics[group]={"count":count,"percentage":count/len(closed) if closed else 0.0}
    exit_statistics["unclassified"]=max(0,len(closed)-sum(exit_statistics[k]["count"] for k in exit_reason_groups))

    payload={
      "schema_version":1,
      "generated_at":datetime.now(timezone.utc).isoformat(),
      "language":"fr",
      "overview":{
        "market":"OKX Spot USDT","timeframes":["5m","15m","1H","4H","1D"],
        "cycles":stats.get("cycles",0),"symbols_seen":stats.get("symbols_seen",0),
        "streams_seen":stats.get("streams_seen",0),"signals_total":snapshot["total"],
        "signals_open":counts.get("OPEN",0),"signals_pending_entry":len(state.get("pending_entries",[])),"signals_closed":closed_count,
        "exit_statistics":exit_statistics,
        "winning_signals":int(snapshot.get("wins",0)),
        "losing_signals":max(0,closed_count-int(snapshot.get("wins",0))),
        "win_rate":(snapshot["wins"]/closed_count if closed_count else None),
        "average_return":_safe_float(snapshot["average_return"]) if snapshot["average_return"] is not None else None,
        "total_return":_safe_float(snapshot["return_sum"]),
        "last_cycle_utc":stats.get("last_cycle_utc"),"api_errors":stats.get("errors",0)
      },
      "open_signals":[_signal_summary(x) for x in opened],
      "pending_entry_signals":[{k:x.get(k) for k in ("id","symbol","timeframe","created_ts","expires_at","entry_zone_low","entry_zone_high","entry_preferred","initial_market_price","score","model_probability","model_id","selection_rank","status")} for x in state.get("pending_entries",[]) if isinstance(x,dict)],
      "pending_entry_history":[{k:x.get(k) for k in ("id","symbol","timeframe","created_ts","expired_ts","status","cancel_reason","entry_zone_low","entry_zone_high","model_probability")} for x in state.get("pending_entry_history",[])[-30:] if isinstance(x,dict)],
      "closed_signals":[_signal_summary(x,closed=True) for x in closed[:100]],
      # Keep the chart history complete while the detailed table stays compact.
      "closed_performance":[[round(_safe_float(x.get("net_return")),6),(int(x.get("closed_ts")) if isinstance(x.get("closed_ts"),(int,float)) else _timestamp_ms(x.get("closed_ts"))) ] for x in reversed(closed) if x.get("net_return") is not None],
      "champion_performance":champion_performance,
      "champion_performance_monitor":state.get("champion_performance_monitor",{}),
      "champion_evaluation":state.get("champion_evaluation",{}),
      "news":news_rows[:20],
      "news_overview":news_overview,
      "economic_events":_recent_rows(state.get("economic_events",[])),
      "upcoming_economic_events":state.get("upcoming_economic_events",[]),
      "news_stats":state.get("news_stats",{}),
      "ai_health":{
        "model_layers":50,"model_connected":bool(state.get("model_connected",False)),
        "champion":{
          "active":bool((state.get("champion_status") or {}).get("active",False)),
          "status":(state.get("champion_status") or {}).get("status","unknown"),
          "reason_code":(state.get("champion_status") or {}).get("reason_code"),
          "reason":(state.get("champion_status") or {}).get("reason"),
          "selected_model":(state.get("model_champion") or {}).get("selected_model") or (state.get("model_artifact") or {}).get("selected_model"),
          "accepted_at":(state.get("model_champion") or {}).get("accepted_at") or (state.get("model_artifact") or {}).get("trained_at"),
          "threshold":(state.get("model_artifact") or {}).get("threshold"),
          "feature_schema_hash":(state.get("model_artifact") or {}).get("feature_schema_hash"),
          "test":(state.get("model_champion") or {}).get("test") or (state.get("model_artifact") or {}).get("validation_metrics",{})
        },
        "closed_learning_samples":samples,"closed_signals_total":closed_count,
        "trainable_learning_samples":samples,"min_samples_for_training":None,
        "training_ready":bool((state.get("model_training") or {}).get("samples",0)),
        "training_status":state.get("model_training_status",{}),
        "active_features":active_features,
        "feature_registry_size":len(features),"patterns_discovered":len(patterns),
        "mutation_candidates":len(state.get("mutation_candidates",[])),
        "api_errors":stats.get("errors",0),"api_error_categories":stats.get("api_error_categories",{}),
        "api_error_examples":stats.get("api_error_examples",[]),"last_cycle_utc":stats.get("last_cycle_utc"),
        "news_items_24h":len(_recent_rows(state.get("news",[]))),
        "economic_events_24h":len(_recent_rows(state.get("economic_events",[]))),
        "news_sources_configured":state.get("news_stats",{}).get("configured_sources",100),
        "economic_sources_configured":state.get("news_stats",{}).get("economic_sources",10),
        "news_sources_successful":state.get("news_stats",{}).get("successful_sources",0),
        "model_training":state.get("model_training",{}),
        "decision_policy":state.get("ai_intelligence",{}).get("decision_policy",{}),
        "model_drift":state.get("ai_intelligence",{}).get("model_drift",{}),
        "risk_monitor":state.get("ai_intelligence",{}).get("risk_monitor",{}),
        "market_correlations":state.get("ai_intelligence",{}).get("market_correlations",{}),
        "market_regime":state.get("ai_intelligence",{}).get("market_regime",{}),
        "genetic_evolution":state.get("ai_intelligence",{}).get("genetic_evolution",{}),
        "champion_status":state.get("champion_status",{}),
        "mutation_validation":state.get("mutation_validation",{}),
        "mutation_rejection_summary":((state.get("mutation_history") or [{}])[-1].get("rejection_reasons") or [])
      },
      "ai_intelligence":state.get("ai_intelligence",{}),
      "ai_evolution":{
        "cycles":stats.get("cycles",0),"closed_samples":samples,
        "features":len(features),"active_features":active_features,
        "patterns":patterns[-100:],"mutation_candidates":state.get("mutation_candidates",[])[:100],
        "history":state.get("ai_history",[])[-100:],
        "mutation_archive":state.get("mutation_archive",[])[:100],
        "mutation_history":state.get("mutation_history",[])[-100:],
        "mutation_rejections":state.get("mutation_rejection_archive",[])[-500:]
      },
      "future_developments":state.get("future_developments",[
        {"title":"Connexion effective du réseau profond 50 couches","status":"Champion validé" if state.get("model_connected") else "En attente du premier modèle validé"},
        {"title":"Validation Walk-Forward des mutations génétiques","status":"Intégrée — candidates non promues automatiquement"},
        {"title":"100 sources d’actualités + 10 sources macro et analyse du sentiment","status":"Intégré"},
        {"title":"Évaluation statistique des nouveaux motifs","status":"En attente de labels de stratégie fiables"},
        {"title":"Historique de performance par stratégie, régime et timeframe","status":"Attribution historique intégrée — diagnostic descriptif"}
      ]),
      "database":{"engine":"SQLite","shards":snapshot["shards"],
                  "max_shard_bytes":MAX_DB_SIZE_BYTES,"max_shard_mb":round(MAX_DB_SIZE_BYTES/(1024*1024),2),
                  "health":state.get("stats",{}).get("database_health",{}),
                  "total_size_bytes":state.get("stats",{}).get("database_health",{}).get("total_size_bytes"),
                  "max_shard_size_bytes":state.get("stats",{}).get("database_health",{}).get("max_shard_size_bytes"),
                  "events":snapshot["events"],"learning_samples":samples,"public_endpoint":"data.json"}
    }
    # The HTML shell is small; this JSON snapshot is the actual page-load payload.
    # Bound diagnostics/news while retaining a lightweight result point for every closed signal.
    # Keep a safety margin below the requested 1 MiB cap.
    payload=_compact_public(payload,array_limit=30,string_limit=500)
    encoded=json.dumps(_json_safe(payload),ensure_ascii=False,separators=(",",":"),allow_nan=False)
    # Progressively compact optional dashboard diagnostics. SQLite history is
    # canonical and untouched; only the public snapshot is bounded.
    def _encode():
        return json.dumps(_json_safe(payload),ensure_ascii=False,separators=(",",":"),allow_nan=False)
    if len(encoded.encode("utf-8"))>900*1024:
        payload=_compact_public(payload,array_limit=8,string_limit=180,max_depth=5)
        encoded=_encode()
    if len(encoded.encode("utf-8"))>900*1024:
        payload["closed_performance"]=payload.get("closed_performance",[])[-3000:]
        for section in ("ai_evolution","ai_intelligence","champion_performance_monitor",
                        "champion_evaluation","news_stats","upcoming_economic_events"):
            value=payload.get(section)
            if isinstance(value,dict):
                payload[section]=_compact_public(value,array_limit=4,string_limit=100,max_depth=4)
            elif isinstance(value,list): payload[section]=value[-10:]
        payload["news"]=payload.get("news",[])[:8]
        payload["economic_events"]=payload.get("economic_events",[])[:8]
        encoded=_encode()
    if len(encoded.encode("utf-8"))>900*1024:
        payload["closed_performance"]=payload.get("closed_performance",[])[-1000:]
        evolution=payload.get("ai_evolution")
        if isinstance(evolution,dict):
            for key in ("history","mutation_archive","mutation_history","mutation_rejections",
                        "mutation_candidates","patterns"):
                if isinstance(evolution.get(key),list): evolution[key]=evolution[key][-5:]
        intelligence=payload.get("ai_intelligence")
        if isinstance(intelligence,dict):
            keep=("decision_policy","model_drift","risk_monitor","market_regime",
                  "genetic_evolution","champion_status","mutation_validation")
            payload["ai_intelligence"]={k:intelligence[k] for k in keep if k in intelligence}
        encoded=_encode()
    if len(encoded.encode("utf-8"))>1024*1024:
        payload["closed_performance"]=payload.get("closed_performance",[])[-250:]
        payload["ai_intelligence"]={}
        payload["ai_evolution"]={k:v for k,v in payload.get("ai_evolution",{}).items()
                                 if k in ("cycles","closed_samples","features","active_features")}
        for key in ("news","economic_events","upcoming_economic_events","news_stats",
                    "champion_performance_monitor","champion_evaluation"):
            payload[key]=[] if isinstance(payload.get(key),list) else {}
        encoded=_encode()
    if len(encoded.encode("utf-8"))>1024*1024:
        raise ValueError("Core dashboard snapshot exceeds 1 MiB after safe compaction: "
                         f"{len(encoded.encode('utf-8'))} bytes")
    p=Path(output_path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".tmp")
    tmp.write_text(encoded,encoding="utf-8")
    tmp.replace(p)
    return payload
