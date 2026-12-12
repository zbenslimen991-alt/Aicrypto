import random
import string
import tempfile
import unittest
from pathlib import Path

from aicrypto.database import (_initialize_one, database_health, db_session, get_learning_samples,
                               get_closed_signal_history, backfill_learning_samples)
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
                         '{"strategy_tags":["hammer_candidate"],"symbol":"BTC-USDT","exit_reason":"STOP_LOSS","entry_region":"high","entry":100.0,"highest_price_seen":101.0,"lowest_price_seen":97.0,"entry_timing_tracking_valid":true,"entry_timing_bars":12,"entry_timing_low":98.0}' if signal_id == "middle" else "{}")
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
            self.assertEqual(samples[1]["exit_reason"], "STOP_LOSS")
            self.assertEqual(samples[1]["entry_region"], "high")
            self.assertAlmostEqual(samples[1]["max_favorable_pct"], 0.01)
            self.assertAlmostEqual(samples[1]["max_adverse_pct"], 0.03)
            self.assertAlmostEqual(samples[1]["best_entry_pullback_pct"], 0.02)
            self.assertEqual(samples[1]["entry_timing_label_version"], 1)

    def test_backfills_missing_learning_rows_from_closed_signal_payloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "aicrypto.sqlite"
            _initialize_one(base)
            with db_session(base) as con:
                con.execute(
                    "INSERT INTO signals(signal_id,symbol,timeframe,status,created_ts,closed_ts,"
                    "entry,take_profit,stop_loss,initial_stop_loss,exit_price,exit_reason,score,"
                    "net_return,label,payload_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("legacy", "BTC-USDT", "1H", "CLOSED", 100, 200, 100, 105, 95, 95,
                     104, "TAKE_PROFIT", 0.8, 0.04, 1,
                     '{"features":[0.1,0.2],"strategy_selected":"PULLBACK","market_regime":"range"}')
                )
            report = backfill_learning_samples(base)
            self.assertEqual(report["restored"], 1)
            samples = get_learning_samples(base)
            self.assertEqual(len(samples), 1)
            self.assertEqual(samples[0]["strategy_tags"], [])
            history = get_closed_signal_history(base)
            self.assertEqual(len(history), 1)
            self.assertEqual(history[0]["strategy_selected"], "PULLBACK")
            self.assertEqual(backfill_learning_samples(base)["restored"], 0)

    def test_closed_history_includes_rows_without_feature_vectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "aicrypto.sqlite"
            _initialize_one(base)
            with db_session(base) as con:
                con.execute(
                    "INSERT INTO signals(signal_id,symbol,timeframe,status,created_ts,closed_ts,"
                    "entry,take_profit,stop_loss,initial_stop_loss,exit_price,exit_reason,score,"
                    "net_return,label,payload_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("legacy-no-x", "ETH-USDT", "15m", "CLOSED", 100, 200, 100, 105, 95, 95,
                     99, "STOP_LOSS", 0.5, -0.01, 0,
                     '{"strategy_selected":"BREAKOUT","strategy_tags":["BREAKOUT"]}')
                )
            self.assertEqual(get_learning_samples(base), [])
            history = get_closed_signal_history(base)
            self.assertEqual(len(history), 1)
            self.assertEqual(history[0]["net_return"], -0.01)
            self.assertEqual(history[0]["strategy_tags"], ["BREAKOUT"])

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


class ChunkedStateTests(unittest.TestCase):
    def test_large_state_is_split_and_reloaded_as_one_complete_object(self):
        import json
        from unittest.mock import patch
        from aicrypto.state import load_state, save_state
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "runtime.json"
            rng = random.Random(17)
            state = {"signals": [{"id": str(i), "payload": "".join(
                         rng.choice(string.ascii_letters + string.digits) for _ in range(80)
                     )} for i in range(30)], "equity": 123.45}
            with patch("aicrypto.state.MAX_STATE_FILE_BYTES", 1024):
                save_state(path, state)
                parts = sorted(Path(tmp).glob("runtime.json.*.part[0-9][0-9][0-9][0-9]"))
                self.assertGreater(len(parts), 1)
                self.assertTrue(all(part.stat().st_size <= 1024 for part in parts))
                manifest = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(manifest["__storage_format__"], "aicrypto_chunked_json_v2")
                self.assertEqual(load_state(path), state)

    def test_small_state_removes_obsolete_chunks(self):
        from unittest.mock import patch
        from aicrypto.state import load_state, save_state
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "runtime.json"
            with patch("aicrypto.state.MAX_STATE_FILE_BYTES", 64):
                save_state(path, {"data": "x" * 200})
                self.assertTrue(list(Path(tmp).glob("runtime.json.*.part*")))
                save_state(path, {"equity": 10})
                self.assertEqual(load_state(path), {"equity": 10})
                self.assertEqual(list(Path(tmp).glob("runtime.json.*.part*")), [])

    def test_missing_chunk_fails_loudly_without_resetting_state(self):
        from unittest.mock import patch
        from aicrypto.state import load_state, save_state
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "runtime.json"
            with patch("aicrypto.state.MAX_STATE_FILE_BYTES", 32):
                save_state(path, {"data": "x" * 100})
            sorted_parts = sorted(Path(tmp).glob("runtime.json.*.part*"))
            sorted_parts[0].unlink()
            with self.assertRaises(FileNotFoundError):
                load_state(path)
