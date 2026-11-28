import logging
from config import SETTINGS
from .state import load_state,save_state
from .database import initialize,persist_signals,get_signal_counts
from .engine import run_cycle

logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")

def main():
    path=SETTINGS.state_dir/"runtime.json"
    db_path=SETTINGS.state_dir/"aicrypto.sqlite"
    initialize(db_path)
    state=load_state(path,SETTINGS.initial_equity)
    state=run_cycle(state)
    # Only CLOSED signals are inserted into learning_samples.
    persist_signals(db_path,state.get("signals",[]))
    counts=get_signal_counts(db_path)
    state.setdefault("stats",{}).update({"db_open_signals":counts.get("OPEN",0),"db_closed_signals":counts.get("CLOSED",0)})
    save_state(path,state)
    logging.info("SQLite signal counts: %s",counts)

if __name__=="__main__":main()
