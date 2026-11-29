import unittest
from aicrypto.paper import create_signal,update_signal,_net_return_at_price,_price_for_net_return,refresh_open_signal_levels


class PaperTests(unittest.TestCase):
    def test_trailing_stop_rule_and_monotonicity(self):
        first={"ts":1,"open":100,"high":104.0,"low":100,"close":102}
        sig=create_signal("BTC-USDT","5m",{"ts":0,"close":100},.8,[0.1,0.2],tp_pct=.10,sl_pct=.02,min_net_tp_pct=0.0)
        update_signal(sig,first,start=.30,initial_lock=.01,step=.05,step_lock=.05)
        self.assertGreaterEqual(_net_return_at_price(sig["entry"],sig["sl"],.001,.0005),.01-1e-9)
        before=sig["sl"]
        next_bar={"ts":2,"open":103,"high":105.0,"low":103.5,"close":104}
        update_signal(sig,next_bar,start=.30,initial_lock=.01,step=.05,step_lock=.05)
        self.assertGreaterEqual(sig["sl"],before)

    def test_stop_gap_uses_adverse_open_fill_and_entry_cost(self):
        sig=create_signal("BTC-USDT","5m",{"ts":1,"close":100},.8,[1.],min_net_tp_pct=0.0)
        bar={"ts":2,"open":95,"high":96,"low":94,"close":95}
        sample=update_signal(sig,bar,fee=.001,slippage=.0005)
        self.assertEqual(sig["exit_reason"],"STOP_LOSS")
        self.assertEqual(sig["closed_ts"],300002)
        self.assertLess(sig["exit_price"],sig["sl"])
        self.assertLess(sample["net_return"],-.05)
        self.assertGreater(sig["entry_fill_estimate"],sig["entry"])
        self.assertAlmostEqual(sig["net_return"],
            (sig["exit_price"]*(1-sig["fee_rate"])) /
            (sig["entry_fill_estimate"]*(1+sig["fee_rate"])) - 1.0)

    def test_observed_spread_is_charged_on_both_sides(self):
        no_spread=create_signal("BTC-USDT","5m",{"ts":1,"close":100},.8,[1.],min_net_tp_pct=0.0)
        with_spread=create_signal("BTC-USDT","5m",{"ts":1,"close":100},.8,[1.],
                                  spread_pct=.002,min_net_tp_pct=0.0)
        bar={"ts":2,"open":103,"high":104,"low":102.5,"close":103.5}
        a=update_signal(no_spread,bar)
        b=update_signal(with_spread,bar)
        self.assertLess(b["net_return"],a["net_return"])
        self.assertGreater(with_spread["spread_cost_pct"],0.0)

    def test_take_profit_floor_prevents_exit_below_net_costs(self):
        sig=create_signal("ALT-USDT","5m",{"ts":1,"close":100},.8,[1.],
                          tp_pct=.001,spread_pct=.001,min_net_tp_pct=0.0)
        before=update_signal(sig,{"ts":2,"open":100,"high":100.2,"low":99.9,"close":100.1},
                             fee=.001,slippage=.0005)
        self.assertIsNone(before)
        self.assertEqual(sig["status"],"OPEN")
        sample=update_signal(sig,{"ts":3,"open":100.1,"high":sig["tp"]*1.001,
                                  "low":100.0,"close":sig["tp"]},
                             fee=.001,slippage=.0005)
        self.assertEqual(sig["exit_reason"],"TAKE_PROFIT")
        self.assertGreater(sig["gross_return"],0.0)
        self.assertGreaterEqual(sig["net_return"],-1e-9)
        self.assertEqual(sample["label"],int(sig["net_return"]>0))
        self.assertGreater(sig["fee_cost_pct"],0.0)
        self.assertGreater(sig["execution_cost_pct"],0.0)

    def test_profitable_take_profit_reports_gross_and_net(self):
        sig=create_signal("BTC-USDT","5m",{"ts":1,"close":100},.8,[1.],tp_pct=.03,min_net_tp_pct=0.0)
        update_signal(sig,{"ts":2,"open":100,"high":104,"low":100,"close":103})
        self.assertGreater(sig["gross_return"],sig["net_return"])
        self.assertGreater(sig["net_return"],0.0)
        self.assertAlmostEqual(sig["total_cost_pct"],
                               sig["gross_return"]-sig["net_return"])

    def test_extreme_spread_never_creates_negative_execution_price(self):
        sig=create_signal("ALT-USDT","5m",{"ts":1,"close":100},.8,[1.],
                          spread_pct=3.0,min_net_tp_pct=0.0)
        sample=update_signal(sig,{"ts":2,"open":103,"high":sig["tp"]*1.001,"low":102.5,"close":sig["tp"]})
        self.assertEqual(sig["exit_reason"],"TAKE_PROFIT")
        self.assertGreaterEqual(sig["exit_price"],0.0)
        self.assertGreaterEqual(sig["entry_fill_estimate"],sig["entry"])
        self.assertTrue(abs(sample["net_return"])<10)

    def test_same_candle_is_not_processed_twice(self):
        sig=create_signal("BTC-USDT","5m",{"ts":1,"close":100},.8,[1.])
        bar={"ts":2,"open":100,"high":100.5,"low":99.5,"close":100}
        update_signal(sig,bar)
        old=sig["sl"]
        update_signal(sig,bar)
        self.assertEqual(sig["sl"],old)

    def test_legacy_open_signal_is_upgraded_to_net_tp_and_trailing(self):
        sig=create_signal("OLD-USDT","5m",{"ts":1,"close":100},.8,[1.],
                          tp_pct=.02,sl_pct=.02,spread_pct=.002,min_net_tp_pct=0.0)
        sig["high_watermark"]=104.0
        old_tp=sig["tp"]
        changed=refresh_open_signal_levels(sig,fee=.001,slippage=.0005,
            min_net_tp_pct=.04,start=.30,initial_lock=.01,step=.05,step_lock=.05)
        required_tp=_price_for_net_return(100,.04,.001,.0015)
        self.assertTrue(changed)
        self.assertGreaterEqual(sig["tp"],required_tp)
        self.assertGreater(sig["tp"],old_tp)
        self.assertGreaterEqual(sig["tp_net_target_pct"],.04-1e-9)
        self.assertGreaterEqual(sig["trailing_progress_ratio"],.30)
        self.assertGreaterEqual(_net_return_at_price(100,sig["sl"],.001,.0015),.01-1e-9)
        self.assertGreaterEqual(sig["trailing_locked_net_pct"],.01-1e-9)


if __name__=="__main__":
    unittest.main()
