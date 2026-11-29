import unittest

from aicrypto.okx import summarize_api_errors


class OKXDiagnosticsTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
