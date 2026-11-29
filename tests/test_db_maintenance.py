import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aicrypto.database import db_session, get_learning_samples, get_signal_counts, persist_signals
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
            with db_session(path) as con:
                before_events = con.execute(
                    "SELECT COUNT(*) FROM signal_events"
                ).fetchone()[0]
                before_samples = con.execute(
                    "SELECT COUNT(*) FROM learning_samples"
                ).fetchone()[0]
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
            with db_session(path) as con:
                self.assertEqual(con.execute(
                    "SELECT COUNT(*) FROM signal_events"
                ).fetchone()[0], before_events)
                self.assertEqual(con.execute(
                    "SELECT COUNT(*) FROM learning_samples"
                ).fetchone()[0], before_samples)
                self.assertEqual(con.execute("PRAGMA foreign_key_check").fetchall(), [])


if __name__ == "__main__":
    unittest.main()
