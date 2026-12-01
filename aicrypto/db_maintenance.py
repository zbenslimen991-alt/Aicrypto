"""Lossless SQLite shard rebalance for GitHub's per-file size ceiling."""
import json
import os
import shutil
import sqlite3
import tempfile
from pathlib import Path

from .database import _connect, _initialize_one, _shard_paths, _size_bytes

# Keep substantial headroom for SQLite indexes, pages and WAL growth.
TARGET_ESTIMATED_BYTES = 45 * 1024 * 1024
MAX_FINAL_BYTES = 75 * 1024 * 1024


def _row_dicts(con, table, where="", params=()):
    return [dict(row) for row in con.execute(
        f"SELECT * FROM {table} {where}", params
    ).fetchall()]


def _insert_rows(con, table, rows):
    if not rows:
        return
    columns = list(rows[0])
    # Event IDs are shard-local AUTOINCREMENT keys and may collide when
    # historical shards are merged; the natural event key remains unchanged.
    if table == "signal_events" and "id" in columns:
        columns.remove("id")
    names = ",".join('"' + c.replace('"', '""') + '"' for c in columns)
    marks = ",".join("?" for _ in columns)
    con.executemany(
        f'INSERT INTO "{table}" ({names}) VALUES ({marks})',
        [tuple(row[c] for c in columns) for row in rows],
    )


def _estimate(rows):
    return sum(len(json.dumps(row, ensure_ascii=False, default=str,
                              separators=(",", ":")).encode("utf-8")) + 256
               for row in rows)


def rebalance_database(path):
    """Repack all shards without dropping or regenerating any signal/event/sample row.

    Migration is idempotent. Old files are retained as backups until every new
    shard passes row-count, integrity and foreign-key checks.
    """
    base = Path(path)
    old_paths = [p for p in _shard_paths(base) if p.exists()]
    if not old_paths:
        return {"migrated": False, "shards": 0, "reason": "no_database"}

    all_signals, events_by_id, samples_by_id = [], {}, {}
    before = {"signals": 0, "events": 0, "samples": 0}
    for shard in old_paths:
        con = _connect(shard)
        try:
            signals = _row_dicts(con, "signals", "ORDER BY created_ts,signal_id")
            all_signals.extend(signals)
            before["signals"] += len(signals)
            for row in _row_dicts(con, "signal_events", "ORDER BY id"):
                events_by_id.setdefault(row["signal_id"], []).append(row)
                before["events"] += 1
            for row in _row_dicts(con, "learning_samples"):
                samples_by_id[row["signal_id"]] = row
                before["samples"] += 1
        finally:
            con.close()

    # Do nothing when every current file already has ample headroom.
    if all(_size_bytes(p) <= TARGET_ESTIMATED_BYTES for p in old_paths):
        return {"migrated": False, "shards": len(old_paths), **before}

    work = Path(tempfile.mkdtemp(prefix="aicrypto-rebalance-", dir=str(base.parent)))
    temp_base = work / base.name
    groups, current, used = [], [], 0
    for signal in all_signals:
        sid = signal["signal_id"]
        unit = [signal] + events_by_id.get(sid, [])
        if sid in samples_by_id:
            unit.append(samples_by_id[sid])
        cost = _estimate(unit)
        if current and used + cost > TARGET_ESTIMATED_BYTES:
            groups.append(current)
            current, used = [], 0
        current.append(sid)
        used += cost
    if current:
        groups.append(current)
    if not groups:
        groups = [[]]

    new_paths = []
    try:
        for index, ids in enumerate(groups, start=1):
            target = temp_base if index == 1 else temp_base.with_name(
                f"{temp_base.stem}_{index:04d}{temp_base.suffix}"
            )
            _initialize_one(target)
            new_paths.append(target)
            id_set = set(ids)
            sig_rows = [r for r in all_signals if r["signal_id"] in id_set]
            event_rows = [r for sid in ids for r in events_by_id.get(sid, [])]
            sample_rows = [samples_by_id[sid] for sid in ids if sid in samples_by_id]
            con = _connect(target)
            try:
                con.execute("PRAGMA foreign_keys=ON")
                _insert_rows(con, "signals", sig_rows)
                _insert_rows(con, "signal_events", event_rows)
                _insert_rows(con, "learning_samples", sample_rows)
                con.commit()
                con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            finally:
                con.close()

        after = {"signals": 0, "events": 0, "samples": 0}
        for shard in new_paths:
            con = _connect(shard)
            try:
                integrity = con.execute("PRAGMA integrity_check").fetchone()[0]
                fk_errors = con.execute("PRAGMA foreign_key_check").fetchall()
                if integrity != "ok" or fk_errors:
                    raise RuntimeError(f"New shard validation failed: {shard.name}")
                for table, key in (("signals", "signals"),
                                   ("signal_events", "events"),
                                   ("learning_samples", "samples")):
                    after[key] += con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            finally:
                con.close()
            if _size_bytes(shard) > MAX_FINAL_BYTES:
                raise RuntimeError(
                    f"Rebalanced shard exceeds safety limit: {shard.name} "
                    f"({_size_bytes(shard)} bytes)"
                )
        if after != before:
            raise RuntimeError(f"Row-count mismatch during rebalance: before={before}, after={after}")

        # Stage backups, then replace the complete shard set. Restore originals
        # if any filesystem operation fails before replacement is complete.
        backup_dir = work / "original"
        backup_dir.mkdir()
        moved_old, installed_new = [], []
        try:
            for old in old_paths:
                backup = backup_dir / old.name
                os.replace(old, backup)
                moved_old.append((old, backup))
                for suffix in ("-wal", "-shm"):
                    sidecar = Path(str(old) + suffix)
                    if sidecar.exists():
                        os.replace(sidecar, Path(str(backup) + suffix))
            for new in new_paths:
                destination = base if new == temp_base else base.with_name(new.name)
                os.replace(new, destination)
                installed_new.append(destination)
        except Exception:
            for installed in installed_new:
                if installed.exists():
                    installed.unlink()
            for old, backup in reversed(moved_old):
                if backup.exists():
                    os.replace(backup, old)
                for suffix in ("-wal", "-shm"):
                    saved = Path(str(backup) + suffix)
                    if saved.exists():
                        os.replace(saved, Path(str(old) + suffix))
            raise

        # Remove stale numbered shards only after successful replacement.
        for old in old_paths:
            if old not in installed_new and old.exists():
                old.unlink()
        return {"migrated": True, "shards": len(new_paths),
                "before": before, "after": after,
                "max_shard_bytes": max(_size_bytes(p) for p in _shard_paths(base))}
    finally:
        shutil.rmtree(work, ignore_errors=True)
