import unittest

from aicrypto.okx import is_stablecoin_pair, STABLECOIN_BASE_ASSETS


class StablecoinUniverseTests(unittest.TestCase):
    def test_stablecoin_base_assets_are_excluded_from_usdt_analysis(self):
        for symbol in ("USDC-USDT", "DAI-USDT", "FDUSD-USDT", "USDE-USDT", "PYUSD-USDT", "EURC-USDT"):
            with self.subTest(symbol=symbol):
                self.assertTrue(is_stablecoin_pair(symbol))

    def test_volatile_crypto_assets_remain_in_analysis(self):
        for symbol in ("BTC-USDT", "ETH-USDT", "SOL-USDT", "XRP-USDT"):
            with self.subTest(symbol=symbol):
                self.assertFalse(is_stablecoin_pair(symbol))

    def test_other_quote_pairs_are_not_misclassified(self):
        self.assertFalse(is_stablecoin_pair("USDC-USD"))
        self.assertFalse(is_stablecoin_pair("BTC-USDC"))


if __name__ == "__main__":
    unittest.main()
