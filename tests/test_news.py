import unittest
from datetime import datetime, timezone, timedelta
from email.utils import format_datetime

from aicrypto.news import (
    NEWS_SOURCES, ECONOMIC_SOURCES, _parse_feed,
    analyze_sentiment, market_news_features,
)


class NewsPipelineTests(unittest.TestCase):
    def test_catalog_has_100_distinct_news_sources_and_10_macro_sources(self):
        self.assertEqual(len(NEWS_SOURCES), 100)
        self.assertEqual(len({url for _, url in NEWS_SOURCES}), 100)
        self.assertEqual(len(ECONOMIC_SOURCES), 10)

    def test_only_last_24_hours_are_kept(self):
        now = datetime.now(timezone.utc)
        recent = format_datetime(now - timedelta(hours=2))
        old = format_datetime(now - timedelta(hours=25))
        xml = f"""<?xml version="1.0"?>
        <rss version="2.0"><channel>
          <item><title>Bitcoin ETF approval brings bullish adoption</title>
            <description>Institutional inflows accelerate</description>
            <link>https://example.com/recent</link><pubDate>{recent}</pubDate></item>
          <item><title>Old market story</title><link>https://example.com/old</link>
            <pubDate>{old}</pubDate></item>
        </channel></rss>""".encode()
        rows = _parse_feed(xml, "Example", "news", now)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["url"], "https://example.com/recent")
        self.assertEqual(rows[0]["sentiment"], "positive")

    def test_sentiment_and_model_context_vector_are_bounded(self):
        label, score = analyze_sentiment("Bitcoin adoption surge and ETF inflow")
        self.assertEqual(label, "positive")
        self.assertGreater(score, 0)
        features = market_news_features(
            [{"sentiment_score": 0.5, "title": "Bitcoin adoption"}],
            [{"impact": "high", "title": "Federal Reserve interest rate decision"}],
        )
        self.assertEqual(len(features), 8)
        self.assertTrue(all(-1.0 <= x <= 1.0 for x in features))


if __name__ == "__main__":
    unittest.main()
