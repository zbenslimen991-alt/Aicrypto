import json
import re
import tempfile
import unittest
from pathlib import Path
from aicrypto.database import initialize,persist_signals
from aicrypto.dashboard import export_dashboard

class DashboardTests(unittest.TestCase):
    def test_dashboard_script_references_existing_elements(self):
        html_path = Path(__file__).resolve().parents[1] / "docs" / "index.html"
        html = html_path.read_text(encoding="utf-8")
        ids = set(re.findall(r'\bid="([^"]+)"', html))
        references = set(re.findall(r"\$\('([^']+)'\)", html))
        self.assertFalse(references - ids, "Missing dashboard element IDs: " + repr(sorted(references - ids)))

    def test_export_compacts_dashboard_payload_below_one_mib(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); db=root/"signals.sqlite"; out=root/"docs"/"data.json"
            initialize(db)
            base={"symbol":"BTC-USDT","timeframe":"5m","created_ts":100,"last_processed_ts":200,
                  "entry":100.0,"tp":103.0,"sl":98.0,"initial_sl":98.0,"score":0.8,
                  "features":[0.1]*5000}
            closed={**base,"id":"closed-1","status":"CLOSED","closed_ts":200,
                    "exit_price":102.0,"exit_reason":"TAKE_PROFIT","net_return":0.018,"label":1}
            persist_signals(db,[closed])
            state={
                "stats":{"cycles":4},
                "features":[],
                "patterns":[],
                "ai_intelligence":{"signal_quality_watchlist":[
                    {"symbol":"BTC-USDT","debug_blob":"x"*12000} for _ in range(500)
                ]},
                "ai_history":[{"selected_model":"candidate","notes":"y"*12000} for _ in range(500)]
            }
            data=export_dashboard(db,out,state)
            raw=out.read_bytes()
            self.assertLess(len(raw),1024*1024)
            self.assertEqual(len(data["closed_signals"]),1)
            self.assertNotIn("features",data["closed_signals"][0])
            self.assertLessEqual(len(data["ai_intelligence"]["signal_quality_watchlist"]),30)
            self.assertLessEqual(len(data["ai_evolution"]["history"]),30)

    def test_export_contains_open_and_latest_closed_signals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); db=root/"signals.sqlite"; out=root/"docs"/"data.json"
            initialize(db)
            base={"symbol":"BTC-USDT","timeframe":"5m","created_ts":100,"last_processed_ts":200,
                  "entry":100.0,"tp":103.0,"sl":98.0,"initial_sl":98.0,"score":0.8,"features":[0.1]}
            opened={**base,"id":"open-1","status":"OPEN","tp_min_net_pct":0.04,
                    "tp_net_target_pct":0.043,"trailing_progress_net_pct":0.015,
                    "trailing_progress_ratio":0.35,"trailing_locked_net_pct":0.01}
            closed={**base,"id":"closed-1","status":"CLOSED","closed_ts":200,
                    "exit_price":102.0,"exit_reason":"TAKE_PROFIT","net_return":0.018,"label":1}
            persist_signals(db,[opened,closed])
            data=export_dashboard(db,out,{"stats":{"cycles":4},"features":[],"patterns":[]})
            disk=json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(len(disk["open_signals"]),1)
            self.assertEqual(len(disk["closed_signals"]),1)
            self.assertEqual(disk["closed_signals"][0]["id"],"closed-1")
            self.assertEqual(data["overview"]["signals_open"],1)
            self.assertEqual(data["overview"]["signals_closed"],1)
            self.assertEqual(data["open_signals"][0]["tp_min_net_pct"],0.04)
            self.assertEqual(data["open_signals"][0]["trailing_progress_ratio"],0.35)
            self.assertEqual(data["open_signals"][0]["trailing_locked_net_pct"],0.01)


    def test_closed_performance_points_are_exported_oldest_to_newest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); db=root/"signals.sqlite"; out=root/"docs"/"data.json"
            initialize(db)
            base={"symbol":"BTC-USDT","timeframe":"5m","created_ts":100,
                  "last_processed_ts":200,"entry":100.0,"tp":103.0,"sl":98.0,
                  "initial_sl":98.0,"score":0.8,"features":[0.1]}
            newer={**base,"id":"closed-new","status":"CLOSED","closed_ts":300,
                   "exit_price":102.0,"exit_reason":"TAKE_PROFIT","net_return":0.02,"label":1}
            older={**base,"id":"closed-old","status":"CLOSED","closed_ts":200,
                   "exit_price":99.0,"exit_reason":"STOP_LOSS","net_return":-0.01,"label":0}
            persist_signals(db,[newer,older])
            data=export_dashboard(db,out,{"stats":{"cycles":1},"features":[],"patterns":[]})
            points=data["closed_performance"]
            self.assertEqual([p["closed_ts"] for p in points],[200,300])

if __name__=="__main__":unittest.main()
