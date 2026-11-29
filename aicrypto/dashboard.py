"""Export a compact, public-safe dashboard snapshot from all SQLite shards + current AI state."""
import json
from datetime import datetime, timezone
from pathlib import Path
from .database import get_dashboard_snapshot


def _safe_float(value, default=0.0):
    try:
        x=float(value)
        return x if x==x and abs(x)!=float("inf") else default
    except (TypeError,ValueError):
        return default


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
    payload={
      "schema_version":1,
      "generated_at":datetime.now(timezone.utc).isoformat(),
      "language":"fr",
      "overview":{
        "market":"OKX Spot USDT","timeframes":["5m","15m","1H","4H","1D"],
        "cycles":stats.get("cycles",0),"symbols_seen":stats.get("symbols_seen",0),
        "streams_seen":stats.get("streams_seen",0),"signals_total":snapshot["total"],
        "signals_open":counts.get("OPEN",0),"signals_closed":closed_count,
        "win_rate":(snapshot["wins"]/closed_count if closed_count else None),
        "average_return":_safe_float(snapshot["average_return"]) if snapshot["average_return"] is not None else None,
        "total_return":_safe_float(snapshot["return_sum"]),
        "last_cycle_utc":stats.get("last_cycle_utc"),"api_errors":stats.get("errors",0)
      },
      "open_signals":opened,"closed_signals":closed,
      "news":_recent_rows(state.get("news",[]))[:20],
      "economic_events":_recent_rows(state.get("economic_events",[])),
      "news_stats":state.get("news_stats",{}),
      "ai_health":{
        "model_layers":50,"model_connected":bool(state.get("model_connected",False)),
        "closed_learning_samples":samples,"min_samples_for_training":100,
        "training_ready":samples>=100,"active_features":active_features,
        "feature_registry_size":len(features),"patterns_discovered":len(patterns),
        "mutation_candidates":len(state.get("mutation_candidates",[])),
        "api_errors":stats.get("errors",0),"last_cycle_utc":stats.get("last_cycle_utc"),
        "news_items_24h":len(_recent_rows(state.get("news",[]))),
        "economic_events_24h":len(_recent_rows(state.get("economic_events",[]))),
        "news_sources_configured":state.get("news_stats",{}).get("configured_sources",100),
        "economic_sources_configured":state.get("news_stats",{}).get("economic_sources",10),
        "news_sources_successful":state.get("news_stats",{}).get("successful_sources",0),
        "model_training":state.get("model_training",{})
      },
      "ai_evolution":{
        "cycles":stats.get("cycles",0),"closed_samples":samples,
        "features":len(features),"active_features":active_features,
        "patterns":patterns[-100:],"mutation_candidates":state.get("mutation_candidates",[])[:100],
        "history":state.get("ai_history",[])[-100:]
      },
      "future_developments":state.get("future_developments",[
        {"title":"Connexion effective du réseau profond 50 couches","status":"Connecté" if state.get("model_connected") else "En attente de 30 signaux clôturés"},
        {"title":"Validation Walk-Forward des mutations génétiques","status":"À développer"},
        {"title":"100 sources d’actualités + 10 sources macro et analyse du sentiment","status":"Intégré"},
        {"title":"Évaluation statistique des nouveaux motifs","status":"À développer"},
        {"title":"Historique de performance par stratégie et timeframe","status":"À développer"}
      ]),
      "database":{"engine":"SQLite","shards":snapshot["shards"],"max_shard_mb":90,
                  "events":snapshot["events"],"learning_samples":samples,"public_endpoint":"data.json"}
    }
    p=Path(output_path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload,ensure_ascii=False,separators=(",",":"),allow_nan=False),encoding="utf-8")
    tmp.replace(p)
    return payload
