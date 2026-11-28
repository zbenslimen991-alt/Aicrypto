import tempfile
import unittest
from pathlib import Path
from aicrypto.database import initialize,persist_signals,get_signal_counts,db_session

class DatabaseTests(unittest.TestCase):
    def test_open_closed_signal_and_learning_sample_persist_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"aicrypto.sqlite"
            sig={"id":"sig-1","symbol":"BTC-USDT","timeframe":"5m","created_ts":100,
                 "last_processed_ts":100,"entry":100.0,"tp":103.0,"sl":98.5,
                 "initial_sl":98.5,"status":"OPEN","score":0.8,"features":[0.1,0.2]}
            initialize(path)
            persist_signals(path,[sig])
            self.assertEqual(get_signal_counts(path),{"OPEN":1})
            sig.update({"status":"CLOSED","closed_ts":200,"exit_price":101.0,
                        "exit_reason":"TRAILING_STOP","net_return":0.008,"label":1,
                        "last_processed_ts":200,"sl":100.1})
            persist_signals(path,[sig])
            persist_signals(path,[sig])
            self.assertEqual(get_signal_counts(path),{"CLOSED":1})
            with db_session(path) as con:
                self.assertEqual(con.execute("SELECT COUNT(*) FROM learning_samples").fetchone()[0],1)
                self.assertEqual(con.execute("SELECT COUNT(*) FROM signal_events WHERE event_type='OPENED'").fetchone()[0],1)
                self.assertEqual(con.execute("SELECT COUNT(*) FROM signal_events WHERE event_type='CLOSED'").fetchone()[0],1)
                self.assertEqual(con.execute("SELECT COUNT(*) FROM signal_events WHERE event_type='STOP_UPDATED'").fetchone()[0],1)

if __name__=="__main__":unittest.main()
