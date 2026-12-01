import unittest

from unittest.mock import patch

from aicrypto.okx import OKXClient, summarize_api_errors, is_stablecoin_pair


class OKXDiagnosticsTests(unittest.TestCase):

    def test_public_request_retries_http_429(self):
        class FakeResponse:
            def __init__(self, status, payload):
                self.status_code = status
                self.headers = {}
                self._payload = payload
            def raise_for_status(self):
                if self.status_code >= 400:
                    import requests
                    raise requests.HTTPError("429 Too Many Requests")
            def json(self):
                return self._payload

        class FakeSession:
            def __init__(self):
                self.calls = 0
            def get(self, *args, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    return FakeResponse(429, {})
                return FakeResponse(200, {"code": "0", "data": [{"ok": True}]})

        client = OKXClient("https://example.invalid")
        fake = FakeSession()
        client.session = fake
        client._pace_request = lambda: None
        with patch("aicrypto.okx.time.sleep", lambda *_: None):
            result = client._get("/test", {})
        self.assertEqual(result, [{"ok": True}])
        self.assertEqual(fake.calls, 2)

    def test_api_errors_are_grouped_by_actionable_category(self):
        errors = [
            {"error": "429 Too Many Requests"},
            {"error": "OKX error 50011: rate limit"},
            {"error": "Read timed out"},
            {"error": "Connection reset by peer"},
            {"error": "HTTP 503 upstream unavailable"},
            {"error": "unexpected response"},
        ]
        result = summarize_api_errors(errors)
        self.assertEqual(result["rate_limited"], 2)
        self.assertEqual(result["timeout"], 1)
        self.assertEqual(result["connection"], 1)
        self.assertEqual(result["upstream_server"], 1)
        self.assertEqual(result["other"], 1)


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
