import unittest
from aicrypto.paper import create_signal,update_signal

class PaperTests(unittest.TestCase):
    def test_trailing_stop_rule_and_monotonicity(self):
        first={"ts":1,"open":100,"high":103,"low":100,"close":102}
        sig=create_signal("BTC-USDT","5m",{"ts":0,"close":100},.8,[0.1,0.2],tp_pct=.10,sl_pct=.02)
        update_signal(sig,first,start=.30,initial_lock=.01,step=.05,step_lock=.05)
        self.assertAlmostEqual(sig["sl"],100.1,places=6)
        before=sig["sl"]
        next_bar={"ts":2,"open":103,"high":103.5,"low":102,"close":103}
        update_signal(sig,next_bar,start=.30,initial_lock=.01,step=.05,step_lock=.05)
        self.assertGreaterEqual(sig["sl"],before)

    def test_stop_gap_uses_adverse_open_fill_and_entry_cost(self):
        sig=create_signal("BTC-USDT","5m",{"ts":1,"close":100},.8,[1.])
        bar={"ts":2,"open":95,"high":96,"low":94,"close":95}
        sample=update_signal(sig,bar,fee=.001,slippage=.0005)
        self.assertEqual(sig["exit_reason"],"STOP_LOSS")
        self.assertLess(sig["exit_price"],sig["sl"])
        self.assertLess(sample["net_return"],-.05)
        self.assertGreater(sig["entry_fill_estimate"],sig["entry"])

    def test_observed_spread_is_charged_on_both_sides(self):
        no_spread=create_signal("BTC-USDT","5m",{"ts":1,"close":100},.8,[1.])
        with_spread=create_signal("BTC-USDT","5m",{"ts":1,"close":100},.8,[1.],
                                  spread_pct=.002)
        bar={"ts":2,"open":103,"high":104,"low":102.5,"close":103.5}
        a=update_signal(no_spread,bar)
        b=update_signal(with_spread,bar)
        self.assertLess(b["net_return"],a["net_return"])

    def test_extreme_spread_never_creates_negative_execution_price(self):
        sig=create_signal("ALT-USDT","5m",{"ts":1,"close":100},.8,[1.],
                          spread_pct=3.0)
        bar={"ts":2,"open":103,"high":104,"low":102.5,"close":103.5}
        sample=update_signal(sig,bar)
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

if __name__=="__main__":unittest.main()
