import tempfile
import unittest
from pathlib import Path

from aicrypto.database import _initialize_one, database_health, db_session, get_learning_samples
from aicrypto.training import _pf


class LearningDataTests(unittest.TestCase):
    def test_samples_merge_all_shards_in_close_time_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "aicrypto.sqlite"
            shard = Path(tmp) / "aicrypto_0002.sqlite"
            _initialize_one(base)
            _initialize_one(shard)
            rows = [
                (base, "late", 300),
                (base, "early", 100),
                (shard, "middle", 200),
            ]
            for path, signal_id, closed_ts in rows:
                with db_session(path) as con:
                    con.execute(
                        "INSERT INTO signals(signal_id,symbol,timeframe,status,created_ts,closed_ts,"
                        "entry,take_profit,stop_loss,initial_stop_loss,score,payload_json) "
                        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                        (signal_id, "BTC-USDT", "5m", "CLOSED", 1, closed_ts,
                         100.0, 103.0, 98.0, 98.0, 0.8,
                         '{"strategy_tags":["hammer_candidate"]}' if signal_id == "middle" else "{}")
                    )
                    con.execute(
                        "INSERT INTO learning_samples(signal_id,features_json,label,net_return,closed_ts) "
                        "VALUES(?,?,?,?,?)",
                        (signal_id, "[0.1,0.2]", 1, 0.01, closed_ts)
                    )
            samples = get_learning_samples(base, limit=10)
            self.assertEqual([row["signal_id"] for row in samples],
                             ["early", "middle", "late"])
            # Legacy rows without closed_ts_is_close_time are candle-open timestamps.
            # The loader normalizes them to candle-close timestamps (+ one 5m bar).
            self.assertEqual([row["closed_ts"] for row in samples],
                             [300100, 300200, 300300])
            self.assertEqual([row["entry_ts"] for row in samples], [1, 1, 1])
            self.assertEqual(samples[1]["strategy_tags"], ["hammer_candidate"])

    def test_database_health_checks_all_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "aicrypto.sqlite"
            shard = Path(tmp) / "aicrypto_0002.sqlite"
            _initialize_one(base)
            _initialize_one(shard)
            result = database_health(base)
            self.assertEqual(result["status"], "healthy")
            self.assertEqual(result["shards_checked"], 2)
            self.assertTrue(all(row["integrity"] == "ok" for row in result["shards"]))

    def test_profit_factor_is_always_json_finite(self):
        self.assertEqual(_pf([0.01, 0.02]), 999.0)
        self.assertEqual(_pf([-0.01, -0.02]), 0.0)
        self.assertAlmostEqual(_pf([0.02, -0.01]), 2.0)


if __name__ == "__main__":
    unittest.main()
