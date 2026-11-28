import logging
from config import SETTINGS
from .state import load_state,save_state
from .engine import run_cycle

logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")

def main():
    path=SETTINGS.state_dir/"runtime.json"
    state=load_state(path,SETTINGS.initial_equity)
    state=run_cycle(state)
    save_state(path,state)
if __name__=="__main__":main()
