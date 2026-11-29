import unittest
from datetime import datetime, timezone, timedelta
from email.utils import format_datetime

from aicrypto.news import (
    NEWS_SOURCES, ECONOMIC_SOURCES, _parse_feed,
    analyze_sentiment, market_news_features, _parse_upcoming_calendar,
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

    def test_upcoming_calendar_keeps_only_future_events_in_next_24_hours(self):
        now = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)
        xml = b"""<weeklyevents>
          <event><title>Manufacturing PMI</title><country>USD</country>
            <date>11-29-2026</date><time>9:00AM</time><impact>High</impact>
            <forecast>51.2</forecast><previous>50.8</previous></event>
          <event><title>Already released</title><country>EUR</country>
            <date>11-29-2026</date><time>6:00AM</time><impact>Medium</impact></event>
          <event><title>Outside window</title><country>JPY</country>
            <date>12-01-2026</date><time>9:00AM</time><impact>Low</impact></event>
        </weeklyevents>"""
        rows = _parse_upcoming_calendar(xml, now)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["title"], "Manufacturing PMI")
        self.assertEqual(rows[0]["impact"], "high")
        self.assertTrue(rows[0]["event_at"].endswith("+00:00"))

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
