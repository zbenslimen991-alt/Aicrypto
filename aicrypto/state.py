"""Atomic state persistence."""
import json,os
from pathlib import Path

def load_state(path,initial_equity=1000.):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():return {"equity":initial_equity,"signals":[],"closed_samples":[],"features":[],
      "patterns":[],"stats":{"cycles":0}}
    try:return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError,OSError):
        try:p.replace(p.with_suffix(".corrupt.json"))
        except OSError:pass
        return {"equity":initial_equity,"signals":[],"closed_samples":[],"features":[],"patterns":[],"stats":{"cycles":0}}

def save_state(path,state):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state,separators=(",",":"),ensure_ascii=False),encoding="utf-8")
    os.replace(tmp,p)
