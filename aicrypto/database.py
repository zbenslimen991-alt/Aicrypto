"""SQLite sharding: each database file is kept below a 65 MiB safety ceiling.

Signals and their events/learning samples always stay in the same shard.
The public API reads across every shard as one logical database.
"""
import json
import math
import sqlite3
from pathlib import Path
from contextlib import contextmanager

SCHEMA_VERSION = 1
MAX_DB_SIZE_BYTES = 65 * 1024 * 1024


def _shard_paths(path):
    p = Path(path)
    paths = ([p] if p.exists() else [])
    paths.extend(sorted(p.parent.glob(f"{p.stem}_*{p.suffix}")))
    return paths


def _connect(path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(p), timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=FULL")
    con.execute("PRAGMA foreign_keys=ON")
    return con


def connect(path):
    """Open the first shard (kept for backwards compatibility)."""
    return _connect(path)


@contextmanager
def db_session(path):
    """Session for the primary shard; use aggregate helpers for all-shard reads."""
    con = _connect(path)
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def _initialize_one(path):
    with db_session(path) as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS signals (
            signal_id TEXT PRIMARY KEY, symbol TEXT NOT NULL, timeframe TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('OPEN','CLOSED')),
            created_ts INTEGER NOT NULL, closed_ts INTEGER, entry REAL NOT NULL,
            take_profit REAL NOT NULL, stop_loss REAL NOT NULL, initial_stop_loss REAL NOT NULL,
            exit_price REAL, exit_reason TEXT, score REAL NOT NULL, net_return REAL,
            label INTEGER, payload_json TEXT NOT NULL,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE INDEX IF NOT EXISTS idx_signals_status ON signals(status);
        CREATE INDEX IF NOT EXISTS idx_signals_symbol_tf ON signals(symbol,timeframe);
        CREATE INDEX IF NOT EXISTS idx_signals_closed_ts ON signals(closed_ts);
        CREATE TABLE IF NOT EXISTS signal_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            signal_id TEXT NOT NULL REFERENCES signals(signal_id),
            event_type TEXT NOT NULL, event_key TEXT NOT NULL, event_ts INTEGER NOT NULL,
            details_json TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(signal_id,event_type,event_key)
        );
        CREATE INDEX IF NOT EXISTS idx_events_signal ON signal_events(signal_id,event_ts);
        CREATE TABLE IF NOT EXISTS learning_samples (
            signal_id TEXT PRIMARY KEY REFERENCES signals(signal_id),
            features_json TEXT NOT NULL, label INTEGER NOT NULL, net_return REAL NOT NULL,
            closed_ts INTEGER NOT NULL, admitted_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        """)
        con.execute("INSERT OR REPLACE INTO schema_meta(key,value) VALUES('version',?)",
                    (str(SCHEMA_VERSION),))


def initialize(path):
    """Initialize the primary database; also recognize and initialize existing shards."""
    paths = _shard_paths(path) or [Path(path)]
    for shard in paths:
        _initialize_one(shard)


def _size_bytes(path):
    p = Path(path)
    con = _connect(p)
    try:
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        pages = con.execute("PRAGMA page_count").fetchone()[0]
        page_size = con.execute("PRAGMA page_size").fetchone()[0]
        return max(p.stat().st_size if p.exists() else 0, pages * page_size)
    finally:
        con.close()


def _next_shard(path, paths):
    p = Path(path)
    numbered = []
    for item in paths:
        if item == p:
            numbered.append(1)
        else:
            try:
                numbered.append(int(item.stem.rsplit("_", 1)[1]))
            except (ValueError, IndexError):
                continue
    number = max(numbered or [0]) + 1
    return p.with_name(f"{p.stem}_{number:04d}{p.suffix}")


def _find_signal_shard(paths, signal_id):
    for shard in paths:
        if not shard.exists():
            continue
        con = _connect(shard)
        try:
            found = con.execute("SELECT 1 FROM signals WHERE signal_id=?", (signal_id,)).fetchone()
            if found:
                return shard
        finally:
            con.close()
    return None


def _persist_one(path, sig):
    _initialize_one(path)
    with db_session(path) as con:
        sid = sig["id"]
        payload = json.dumps(sig, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        old = con.execute("SELECT status,stop_loss,take_profit FROM signals WHERE signal_id=?", (sid,)).fetchone()
        con.execute("""
            INSERT INTO signals(
              signal_id,symbol,timeframe,status,created_ts,closed_ts,entry,take_profit,
              stop_loss,initial_stop_loss,exit_price,exit_reason,score,net_return,label,payload_json,updated_at
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,CURRENT_TIMESTAMP)
            ON CONFLICT(signal_id) DO UPDATE SET
              status=excluded.status,closed_ts=excluded.closed_ts,take_profit=excluded.take_profit,stop_loss=excluded.stop_loss,
              exit_price=excluded.exit_price,exit_reason=excluded.exit_reason,
              net_return=excluded.net_return,label=excluded.label,payload_json=excluded.payload_json,
              updated_at=CURRENT_TIMESTAMP
        """, (sid,sig["symbol"],sig["timeframe"],sig["status"],int(sig["created_ts"]),
              sig.get("closed_ts"),float(sig["entry"]),float(sig["tp"]),float(sig["sl"]),
              float(sig.get("initial_sl",sig["sl"])),sig.get("exit_price"),sig.get("exit_reason"),
              float(sig["score"]),sig.get("net_return"),sig.get("label"),payload))
        if old is None:
            event_ts = int(sig["created_ts"])
            details = {"entry":sig["entry"],"tp":sig["tp"],"sl":sig["sl"],"score":sig["score"]}
            con.execute("INSERT OR IGNORE INTO signal_events(signal_id,event_type,event_key,event_ts,details_json) VALUES(?,?,?,?,?)",
                        (sid,"OPENED","opened",event_ts,json.dumps(details,separators=(",",":"))))
        else:
            event_ts = int(sig.get("last_processed_ts",sig["created_ts"]))
            if float(old["stop_loss"]) != float(sig["sl"]):
                event_key = f"sl:{sig['sl']:.12g}:ts:{event_ts}"
                details = {"old_sl":float(old["stop_loss"]),"new_sl":float(sig["sl"])}
                con.execute("INSERT OR IGNORE INTO signal_events(signal_id,event_type,event_key,event_ts,details_json) VALUES(?,?,?,?,?)",
                            (sid,"STOP_UPDATED",event_key,event_ts,json.dumps(details,separators=(",",":"))))
            if float(old["take_profit"]) != float(sig["tp"]):
                event_key = f"tp:{sig['tp']:.12g}:ts:{event_ts}"
                details = {"old_tp":float(old["take_profit"]),"new_tp":float(sig["tp"])}
                con.execute("INSERT OR IGNORE INTO signal_events(signal_id,event_type,event_key,event_ts,details_json) VALUES(?,?,?,?,?)",
                            (sid,"TP_UPDATED",event_key,event_ts,json.dumps(details,separators=(",",":"))))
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


def persist_signals(path, signals):
    """Write each signal to its existing shard or the newest shard, rotating at 65 MiB."""
    base = Path(path)
    base.parent.mkdir(parents=True, exist_ok=True)
    for sig in signals:
        paths = _shard_paths(base)
        if not paths:
            paths = [base]
        target = _find_signal_shard(paths, sig["id"])
        if target is None:
            target = paths[-1]
            if target.exists() and _size_bytes(target) >= MAX_DB_SIZE_BYTES:
                target = _next_shard(base, paths)
        _persist_one(target, sig)


def _read_shard(path):
    con = _connect(path)
    try:
        counts = {r["status"]: r["n"] for r in con.execute(
            "SELECT status,COUNT(*) AS n FROM signals GROUP BY status").fetchall()}
        opened = [dict(r) for r in con.execute(
            "SELECT payload_json,created_ts FROM signals WHERE status='OPEN' ORDER BY created_ts DESC").fetchall()]
        closed = [dict(r) for r in con.execute(
            "SELECT payload_json,closed_ts FROM signals WHERE status='CLOSED' ORDER BY closed_ts DESC").fetchall()]
        total = con.execute("SELECT COUNT(*) FROM signals").fetchone()[0]
        wins = con.execute("SELECT COUNT(*) FROM signals WHERE status='CLOSED' AND label=1").fetchone()[0]
        avg, return_sum, return_count = con.execute(
            "SELECT AVG(net_return),COALESCE(SUM(net_return),0.0),COUNT(net_return) "
            "FROM signals WHERE status='CLOSED'").fetchone()
        events = con.execute("SELECT COUNT(*) FROM signal_events").fetchone()[0]
        samples = con.execute("SELECT COUNT(*) FROM learning_samples").fetchone()[0]
        return counts, opened, closed, total, wins, avg, return_sum, return_count, events, samples
    finally:
        con.close()


def get_dashboard_snapshot(path):
    """Return a combined view of all shards as one logical database."""
    aggregate = {"counts": {}, "open_rows": [], "closed_rows": [],
                 "total": 0, "wins": 0, "return_sum": 0.0, "return_count": 0,
                 "events": 0, "samples": 0, "shards": 0}
    paths = _shard_paths(path)
    for shard in paths:
        if not shard.exists():
            continue
        counts, opened, closed, total, wins, avg, return_sum, return_count, events, samples = _read_shard(shard)
        aggregate["shards"] += 1
        for status, n in counts.items():
            aggregate["counts"][status] = aggregate["counts"].get(status, 0) + n
        aggregate["open_rows"].extend(opened)
        aggregate["closed_rows"].extend(closed)
        aggregate["total"] += total
        aggregate["wins"] += wins
        aggregate["return_sum"] += return_sum
        aggregate["return_count"] += return_count
        aggregate["events"] += events
        aggregate["samples"] += samples
    aggregate["open_rows"].sort(key=lambda r: r["created_ts"], reverse=True)
    aggregate["closed_rows"].sort(key=lambda r: r["closed_ts"] or 0, reverse=True)
    aggregate["average_return"] = (
        aggregate["return_sum"] / aggregate["return_count"] if aggregate["return_count"] else None
    )
    return aggregate



def database_health(path):
    """Check integrity, schema version and shard sizes without changing stored rows."""
    reports = []
    for shard in _shard_paths(path):
        if not shard.exists():
            continue
        try:
            size = _size_bytes(shard)
            con = _connect(shard)
            try:
                integrity = con.execute("PRAGMA integrity_check").fetchone()[0]
                fk_errors = len(con.execute("PRAGMA foreign_key_check").fetchall())
                version_row = con.execute(
                    "SELECT value FROM schema_meta WHERE key='version'"
                ).fetchone()
                version = int(version_row[0]) if version_row else 0
                signals = int(con.execute("SELECT COUNT(*) FROM signals").fetchone()[0])
                samples = int(con.execute("SELECT COUNT(*) FROM learning_samples").fetchone()[0])
            finally:
                con.close()
            reports.append({
                "file": shard.name, "integrity": str(integrity),
                "foreign_key_errors": fk_errors, "schema_version": version,
                "signals": signals, "learning_samples": samples,
                "size_bytes": int(size),
                "within_size_limit": size <= MAX_DB_SIZE_BYTES
            })
        except Exception as exc:
            reports.append({"file": shard.name, "integrity": "error",
                            "error": str(exc)[:240], "within_size_limit": False})
    healthy = bool(reports) and all(
        row.get("integrity") == "ok" and row.get("foreign_key_errors") == 0
        and row.get("schema_version") == SCHEMA_VERSION
        and row.get("within_size_limit") for row in reports
    )
    return {
        "status": "healthy" if healthy else ("no_database" if not reports else "warning"),
        "shards_checked": len(reports),
        "total_size_bytes": int(sum(row.get("size_bytes", 0) for row in reports)),
        "max_shard_size_bytes": int(max((row.get("size_bytes", 0) for row in reports), default=0)),
        "shards": reports
    }


def get_signal_counts(path):
    return get_dashboard_snapshot(path)["counts"]



def backfill_learning_samples(path):
    """Idempotently restore missing feature-bearing samples from durable CLOSED rows."""
    restored = 0
    skipped = {"missing_features": 0, "invalid_outcome": 0}
    for shard in _shard_paths(path):
        if not shard.exists():
            continue
        con = _connect(shard)
        try:
            rows = con.execute(
                "SELECT s.signal_id,s.payload_json,s.label,s.net_return,s.closed_ts "
                "FROM signals s LEFT JOIN learning_samples ls ON ls.signal_id=s.signal_id "
                "WHERE s.status='CLOSED' AND ls.signal_id IS NULL"
            ).fetchall()
            for row in rows:
                try:
                    payload = json.loads(row["payload_json"] or "{}")
                    features = payload.get("features")
                    if not isinstance(features, list) or not features:
                        skipped["missing_features"] += 1
                        continue
                    values = [float(value) for value in features]
                    if not all(math.isfinite(value) for value in values):
                        skipped["missing_features"] += 1
                        continue
                    net_return = float(row["net_return"] if row["net_return"] is not None
                                       else payload.get("net_return"))
                    closed_ts = int(row["closed_ts"] or payload.get("closed_ts") or 0)
                    raw_label = row["label"] if row["label"] is not None else payload.get("label")
                    label = int(raw_label) if raw_label is not None else int(net_return > 0)
                    if label not in (0, 1) or not math.isfinite(net_return) or closed_ts <= 0:
                        skipped["invalid_outcome"] += 1
                        continue
                    con.execute(
                        "INSERT OR IGNORE INTO learning_samples(signal_id,features_json,label,net_return,closed_ts) "
                        "VALUES(?,?,?,?,?)",
                        (row["signal_id"], json.dumps(values, separators=(",", ":")),
                         label, net_return, closed_ts)
                    )
                    restored += int(con.execute("SELECT changes()").fetchone()[0] > 0)
                except (TypeError, ValueError, OverflowError, json.JSONDecodeError):
                    skipped["invalid_outcome"] += 1
            con.commit()
        finally:
            con.close()
    return {"restored": restored, "skipped": skipped}


def get_closed_signal_history(path):
    """Read every CLOSED signal payload across shards, even when its feature vector is absent."""
    rows = []
    for shard in _shard_paths(path):
        if not shard.exists():
            continue
        con = _connect(shard)
        try:
            found = con.execute(
                "SELECT signal_id,symbol,timeframe,created_ts,closed_ts,net_return,label,exit_reason,payload_json "
                "FROM signals WHERE status='CLOSED' ORDER BY closed_ts,signal_id"
            ).fetchall()
            for row in found:
                try:
                    payload = json.loads(row["payload_json"] or "{}")
                    net_return = float(row["net_return"] if row["net_return"] is not None
                                       else payload.get("net_return"))
                    entry_ts = int(row["created_ts"] or 0)
                    closed_ts = int(row["closed_ts"] or payload.get("closed_ts") or 0)
                    if not math.isfinite(net_return) or entry_ts <= 0 or closed_ts < entry_ts:
                        continue
                    item = dict(payload)
                    item.update({
                        "signal_id": row["signal_id"], "symbol": payload.get("symbol") or row["symbol"],
                        "timeframe": row["timeframe"], "entry_ts": entry_ts, "closed_ts": closed_ts,
                        "net_return": net_return, "label": row["label"] if row["label"] is not None else payload.get("label"),
                        "exit_reason": payload.get("exit_reason") or row["exit_reason"],
                        "strategy_tags": payload.get("strategy_tags") or [],
                        "strategy_selected": payload.get("strategy_selected") or payload.get("strategy"),
                        "market_regime": payload.get("market_regime"),
                        "entry_region": payload.get("entry_region"),
                    })
                    rows.append(item)
                except (TypeError, ValueError, OverflowError, json.JSONDecodeError):
                    continue
        finally:
            con.close()
    unique = {str(row["signal_id"]): row for row in rows}
    return sorted(unique.values(), key=lambda row: (row["closed_ts"], row["signal_id"]))

def get_learning_samples(path, limit=None):
    """Read every unique closed-signal sample across every SQLite shard in close-time order.

    An optional limit is retained only for explicit diagnostic callers; production
    learning uses limit=None so historical samples are never silently truncated.
    """
    rows = []
    for shard in _shard_paths(path):
        if not shard.exists():
            continue
        con = _connect(shard)
        try:
            found = con.execute(
                "SELECT ls.signal_id,ls.features_json,ls.label,ls.net_return,ls.closed_ts,s.payload_json,s.timeframe,s.created_ts,s.symbol,s.exit_reason,s.entry "
                "FROM learning_samples ls JOIN signals s ON s.signal_id=ls.signal_id "
                "ORDER BY ls.closed_ts DESC,ls.signal_id DESC" + (" LIMIT ?" if limit is not None else ""),
                ((max(1, int(limit)),) if limit is not None else ())
            ).fetchall()
            for row in found:
                try:
                    features = json.loads(row["features_json"])
                    label = int(row["label"])
                    net_return = float(row["net_return"])
                    closed_ts = int(row["closed_ts"])
                    if (not isinstance(features, list) or label not in (0, 1)
                            or not all(isinstance(v, (int, float)) and math.isfinite(v)
                                       for v in features)
                            or not math.isfinite(net_return)):
                        continue
                    payload = json.loads(row["payload_json"] or "{}")
                    if not payload.get("closed_ts_is_close_time"):
                        monitor_tf=payload.get("monitor_timeframe","5m")
                        closed_ts += {"1m":60000,"3m":180000,"5m":300000,"15m":900000,"30m":1800000,"1H":3600000,"2H":7200000,"4H":14400000,"6H":21600000,"12H":43200000,"1D":86400000,"1W":604800000}.get(monitor_tf,300000)
                    # Optional entry labels must never cause a valid closed signal to be dropped.
                    try:
                        entry_value = float(payload.get("entry") or row["entry"] or 1.0)
                    except (TypeError, ValueError, OverflowError):
                        entry_value = 1.0
                    if not math.isfinite(entry_value) or entry_value <= 0:
                        entry_value = 1.0
                    try:
                        high_value = float(payload.get("highest_price_seen") or entry_value)
                    except (TypeError, ValueError, OverflowError):
                        high_value = entry_value
                    try:
                        low_value = float(payload.get("lowest_price_seen") or entry_value)
                    except (TypeError, ValueError, OverflowError):
                        low_value = entry_value
                    if not math.isfinite(high_value):
                        high_value = entry_value
                    if not math.isfinite(low_value):
                        low_value = entry_value
                    try:
                        timing_bars = int(payload.get("entry_timing_bars") or 0)
                    except (TypeError, ValueError, OverflowError):
                        timing_bars = 0
                    timing_valid = bool(payload.get("entry_timing_tracking_valid")) and timing_bars >= 12
                    try:
                        timing_low = float(payload.get("entry_timing_low") or entry_value)
                    except (TypeError, ValueError, OverflowError):
                        timing_low = float("nan")
                    best_pullback = (max(0.0, 1.0 - timing_low / entry_value)
                                     if timing_valid and math.isfinite(timing_low) else None)
                    rows.append({
                        "signal_id": row["signal_id"], "x": features, "label": label,
                        "net_return": net_return, "closed_ts": closed_ts,
                        "entry_ts": int(row["created_ts"] or 0),
                        "symbol": payload.get("symbol") or row["symbol"],
                        "strategy_selected": payload.get("strategy_selected"),
                        "strategy_tags": payload.get("strategy_tags", []),
                        "market_regime": payload.get("market_regime"),
                        "timeframe": row["timeframe"],
                        "feature_schema_hash": payload.get("feature_schema_hash"),
                        "exit_reason": payload.get("exit_reason") or row["exit_reason"],
                        "entry_price": payload.get("entry") or row["entry"],
                        "entry_region": payload.get("entry_region"),
                        "entry_range_position": payload.get("entry_range_position"),
                        "entry_zone_low": payload.get("entry_zone_low"),
                        "entry_zone_high": payload.get("entry_zone_high"),
                        "entry_preferred": payload.get("entry_preferred"),
                        "atr_at_entry": payload.get("atr_at_entry"),
                        "predicted_pullback_pct": payload.get("predicted_pullback_pct"),
                        "max_favorable_pct": max(0.0, high_value / entry_value - 1.0),
                        "max_adverse_pct": max(0.0, 1.0 - low_value / entry_value),
                        "best_entry_pullback_pct": best_pullback,
                        "entry_timing_label_version": 1 if timing_valid else 0,
                        "entry_timing_observed_bars": timing_bars
                    })
                except (TypeError, ValueError, json.JSONDecodeError, OverflowError):
                    continue
        finally:
            con.close()
    rows.sort(key=lambda item: (item["closed_ts"], item["signal_id"]))
    # A signal belongs to exactly one shard, but guard against accidental duplicate IDs.
    unique = {}
    for row in rows:
        unique[row["signal_id"]] = row
    ordered = sorted(unique.values(), key=lambda item: (item["closed_ts"], item["signal_id"]))
    return ordered[-max(1, int(limit)):] if limit is not None else ordered
