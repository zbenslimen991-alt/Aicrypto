import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aicrypto.database import get_dashboard_snapshot, get_learning_samples, get_signal_counts, persist_signals
from aicrypto.db_maintenance import rebalance_database


class DatabaseRebalanceTests(unittest.TestCase):
    def test_rebalance_preserves_signals_events_samples_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "aicrypto.sqlite"
            signals = []
            for i in range(4):
                signals.append({
                    "id": f"rebalance-{i}", "symbol": "BTC-USDT",
                    "timeframe": "5m", "created_ts": 100 + i,
                    "last_processed_ts": 200 + i, "entry": 100.0,
                    "tp": 103.0, "sl": 98.0, "initial_sl": 98.0,
                    "status": "CLOSED", "score": 0.8, "features": [0.1, 0.2],
                    "closed_ts": 200 + i, "exit_price": 102.0,
                    "exit_reason": "TAKE_PROFIT", "net_return": 0.02,
                    "label": 1,
                })
            persist_signals(path, signals)
            before_snapshot = get_dashboard_snapshot(path)
            before_events = before_snapshot["events"]
            before_samples = before_snapshot["samples"]
            with patch("aicrypto.db_maintenance.TARGET_ESTIMATED_BYTES", 1), \
                 patch("aicrypto.db_maintenance.MAX_FINAL_BYTES", 10_000_000), \
                 patch("aicrypto.db_maintenance._size_bytes", return_value=2):
                result = rebalance_database(path)
                self.assertTrue(result["migrated"])
                self.assertEqual(result["before"]["signals"], 4)
                self.assertEqual(result["after"], result["before"])
            self.assertFalse(rebalance_database(path)["migrated"])
            self.assertEqual(get_signal_counts(path), {"CLOSED": 4})
            self.assertEqual(len(get_learning_samples(path)), 4)
            after_snapshot = get_dashboard_snapshot(path)
            self.assertEqual(after_snapshot["events"], before_events)
            self.assertEqual(after_snapshot["samples"], before_samples)
            for shard in Path(tmp).glob("aicrypto*.sqlite"):
                import sqlite3
                con = sqlite3.connect(shard)
                try:
                    self.assertEqual(con.execute("PRAGMA foreign_key_check").fetchall(), [])
                finally:
                    con.close()


if __name__ == "__main__":
    unittest.main()
