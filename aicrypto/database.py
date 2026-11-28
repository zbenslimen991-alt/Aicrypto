"""SQLite persistence for the paper signal lifecycle."""
import json
import sqlite3
from pathlib import Path
from contextlib import contextmanager

SCHEMA_VERSION = 1

def connect(path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(p), timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=FULL")
    con.execute("PRAGMA foreign_keys=ON")
    return con

@contextmanager
def db_session(path):
    con = connect(path)
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()

def initialize(path):
    with db_session(path) as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS schema_meta (
            key TEXT PRIMARY KEY, value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS signals (
            signal_id TEXT PRIMARY KEY,
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('OPEN','CLOSED')),
            created_ts INTEGER NOT NULL,
            closed_ts INTEGER,
            entry REAL NOT NULL,
            take_profit REAL NOT NULL,
            stop_loss REAL NOT NULL,
            initial_stop_loss REAL NOT NULL,
            exit_price REAL,
            exit_reason TEXT,
            score REAL NOT NULL,
            net_return REAL,
            label INTEGER,
            payload_json TEXT NOT NULL,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE INDEX IF NOT EXISTS idx_signals_status ON signals(status);
        CREATE INDEX IF NOT EXISTS idx_signals_symbol_tf ON signals(symbol,timeframe);
        CREATE INDEX IF NOT EXISTS idx_signals_closed_ts ON signals(closed_ts);
        CREATE TABLE IF NOT EXISTS signal_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            signal_id TEXT NOT NULL REFERENCES signals(signal_id),
            event_type TEXT NOT NULL,
            event_key TEXT NOT NULL,
            event_ts INTEGER NOT NULL,
            details_json TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(signal_id,event_type,event_key)
        );
        CREATE INDEX IF NOT EXISTS idx_events_signal ON signal_events(signal_id,event_ts);
        CREATE TABLE IF NOT EXISTS learning_samples (
            signal_id TEXT PRIMARY KEY REFERENCES signals(signal_id),
            features_json TEXT NOT NULL,
            label INTEGER NOT NULL,
            net_return REAL NOT NULL,
            closed_ts INTEGER NOT NULL,
            admitted_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        """)
        con.execute("INSERT OR REPLACE INTO schema_meta(key,value) VALUES('version',?)", (str(SCHEMA_VERSION),))

def persist_signals(path, signals):
    initialize(path)
    with db_session(path) as con:
        for sig in signals:
            sid = sig["id"]
            payload = json.dumps(sig, separators=(",",":"), ensure_ascii=False, allow_nan=False)
            old = con.execute("SELECT status,stop_loss FROM signals WHERE signal_id=?", (sid,)).fetchone()
            con.execute("""
                INSERT INTO signals(
                  signal_id,symbol,timeframe,status,created_ts,closed_ts,entry,take_profit,
                  stop_loss,initial_stop_loss,exit_price,exit_reason,score,net_return,label,payload_json,updated_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,CURRENT_TIMESTAMP)
                ON CONFLICT(signal_id) DO UPDATE SET
                  status=excluded.status,closed_ts=excluded.closed_ts,stop_loss=excluded.stop_loss,
                  exit_price=excluded.exit_price,exit_reason=excluded.exit_reason,
                  net_return=excluded.net_return,label=excluded.label,payload_json=excluded.payload_json,
                  updated_at=CURRENT_TIMESTAMP
            """, (sid,sig["symbol"],sig["timeframe"],sig["status"],int(sig["created_ts"]),
                  sig.get("closed_ts"),float(sig["entry"]),float(sig["tp"]),float(sig["sl"]),
                  float(sig.get("initial_sl",sig["sl"])),sig.get("exit_price"),sig.get("exit_reason"),
                  float(sig["score"]),sig.get("net_return"),sig.get("label"),payload))
            if old is None:
                event_type, event_ts = "OPENED", int(sig["created_ts"])
                event_key = "opened"
                details = {"entry":sig["entry"],"tp":sig["tp"],"sl":sig["sl"],"score":sig["score"]}
                con.execute("INSERT OR IGNORE INTO signal_events(signal_id,event_type,event_key,event_ts,details_json) VALUES(?,?,?,?,?)",
                            (sid,event_type,event_key,event_ts,json.dumps(details,separators=(",",":"))))
            elif float(old["stop_loss"]) != float(sig["sl"]):
                event_ts = int(sig.get("last_processed_ts",sig["created_ts"]))
                event_key = f"sl:{sig['sl']:.12g}:ts:{event_ts}"
                details = {"old_sl":float(old["stop_loss"]),"new_sl":float(sig["sl"])}
                con.execute("INSERT OR IGNORE INTO signal_events(signal_id,event_type,event_key,event_ts,details_json) VALUES(?,?,?,?,?)",
                            (sid,"STOP_UPDATED",event_key,event_ts,json.dumps(details,separators=(",",":"))))
            if sig["status"] == "CLOSED":
                closed_ts = int(sig["closed_ts"])
                con.execute("INSERT OR IGNORE INTO signal_events(signal_id,event_type,event_key,event_ts,details_json) VALUES(?,?,?,?,?)",
                            (sid,"CLOSED",f"closed:{closed_ts}",closed_ts,
                             json.dumps({"exit_price":sig.get("exit_price"),"reason":sig.get("exit_reason"),
                                         "net_return":sig.get("net_return"),"label":sig.get("label")},
                                        separators=(",",":"))))
                con.execute("""
                    INSERT OR IGNORE INTO learning_samples(signal_id,features_json,label,net_return,closed_ts)
                    VALUES(?,?,?,?,?)
                """, (sid,json.dumps(sig.get("features",[]),separators=(",",":")),
                      int(sig.get("label",0)),float(sig.get("net_return",0.0)),closed_ts))

def get_signal_counts(path):
    initialize(path)
    with connect(path) as con:
        rows = con.execute("SELECT status,COUNT(*) AS n FROM signals GROUP BY status").fetchall()
        return {row["status"]:row["n"] for row in rows}
