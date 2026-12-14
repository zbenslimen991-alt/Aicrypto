import logging
from pathlib import Path
from config import SETTINGS
from .state import load_state,save_state
from .database import (initialize,persist_signals,get_signal_counts,get_learning_samples,
                       get_closed_signal_history,backfill_learning_samples,database_health)
from .engine import run_cycle
from .dashboard import export_dashboard
from .db_maintenance import rebalance_database

logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")

def main():
    path=SETTINGS.state_dir/"runtime.json"
    db_path=SETTINGS.state_dir/"aicrypto.sqlite"
    initialize(db_path)
    migration=rebalance_database(db_path)
    if migration.get("migrated"):
        logging.info("SQLite shards rebalanced without data loss: %s",migration)
    state=load_state(path,SETTINGS.initial_equity)
    # SQLite is the canonical, all-shard source for closed learning samples.
    # Keep the JSON copy only as a backwards-compatible fallback for older installations.
    backfill_report=backfill_learning_samples(db_path)
    if backfill_report.get("restored"):
        logging.info("Recovered missing historical learning rows from CLOSED signals: %s",backfill_report)
    durable_samples=get_learning_samples(db_path)
    if durable_samples:
        state["closed_samples"]=durable_samples
    # Strategy monitoring uses every durable CLOSED signal, including legacy rows
    # whose feature vectors are unavailable for supervised model training.
    state["closed_history"]=get_closed_signal_history(db_path)
    state=run_cycle(state)
    # Only CLOSED signals are inserted into learning_samples.
    persist_signals(db_path,state.get("signals",[]))
    migration=rebalance_database(db_path)
    if migration.get("migrated"):
        logging.info("SQLite shards rebalanced after scan: %s",migration)
    health=database_health(db_path)
    state.setdefault("stats",{})["database_health"]=health
    if health.get("status")!="healthy":
        logging.warning("SQLite database health warning: %s",health)
    counts=get_signal_counts(db_path)
    state.setdefault("stats",{}).update({"db_open_signals":counts.get("OPEN",0),"db_closed_signals":counts.get("CLOSED",0)})
    save_state(path,state)
    try:
        dashboard=export_dashboard(db_path,Path("docs")/"data.json",state)
        logging.info("Dashboard JSON updated: %s",dashboard.get("generated_at"))
    except Exception:
        # Dashboard publication is secondary to scanning, monitoring and learning.
        # Keep the last valid snapshot and allow the next bounded cycle to run.
        logging.exception("Dashboard export failed; preserving previous valid data.json")
    logging.info("SQLite signal counts: %s",counts)

if __name__=="__main__":main()
