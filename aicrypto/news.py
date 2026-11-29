"""Free news + macro event ingestion, strict 24-hour window, deterministic analysis."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from email.utils import parsedate_to_datetime
from html import unescape
import logging
import re
import time
import xml.etree.ElementTree as ET

import requests

log = logging.getLogger(__name__)
WINDOW = timedelta(hours=24)
USER_AGENT = "AicryptoResearchBot/1.0 (+https://github.com/zbenslimen991-alt/Aicrypto)"
MAX_BYTES = 1_500_000

# 100 publisher-specific Google News RSS queries. No API key is required.
NEWS_SOURCES = [
    ("coindesk.com", "https://news.google.com/rss/search?q=site%3Acoindesk.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("cointelegraph.com", "https://news.google.com/rss/search?q=site%3Acointelegraph.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("theblock.co", "https://news.google.com/rss/search?q=site%3Atheblock.co%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("decrypt.co", "https://news.google.com/rss/search?q=site%3Adecrypt.co%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("bitcoinmagazine.com", "https://news.google.com/rss/search?q=site%3Abitcoinmagazine.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("cryptoslate.com", "https://news.google.com/rss/search?q=site%3Acryptoslate.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("cryptonews.com", "https://news.google.com/rss/search?q=site%3Acryptonews.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("cryptopotato.com", "https://news.google.com/rss/search?q=site%3Acryptopotato.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("cryptobriefing.com", "https://news.google.com/rss/search?q=site%3Acryptobriefing.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("beincrypto.com", "https://news.google.com/rss/search?q=site%3Abeincrypto.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("news.bitcoin.com", "https://news.google.com/rss/search?q=site%3Anews.bitcoin.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("bitcoinist.com", "https://news.google.com/rss/search?q=site%3Abitcoinist.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("newsbtc.com", "https://news.google.com/rss/search?q=site%3Anewsbtc.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("u.today", "https://news.google.com/rss/search?q=site%3Au.today%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("cryptopolitan.com", "https://news.google.com/rss/search?q=site%3Acryptopolitan.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("blockworks.co", "https://news.google.com/rss/search?q=site%3Ablockworks.co%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("thedefiant.io", "https://news.google.com/rss/search?q=site%3Athedefiant.io%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("dlnews.com", "https://news.google.com/rss/search?q=site%3Adlnews.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("protos.com", "https://news.google.com/rss/search?q=site%3Aprotos.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("unchainedcrypto.com", "https://news.google.com/rss/search?q=site%3Aunchainedcrypto.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("blockonomi.com", "https://news.google.com/rss/search?q=site%3Ablockonomi.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("ambcrypto.com", "https://news.google.com/rss/search?q=site%3Aambcrypto.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("coinjournal.net", "https://news.google.com/rss/search?q=site%3Acoinjournal.net%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("coinpedia.org", "https://news.google.com/rss/search?q=site%3Acoinpedia.org%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("cryptotimes.io", "https://news.google.com/rss/search?q=site%3Acryptotimes.io%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("cryptonewsz.com", "https://news.google.com/rss/search?q=site%3Acryptonewsz.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("cryptovantage.com", "https://news.google.com/rss/search?q=site%3Acryptovantage.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("99bitcoins.com", "https://news.google.com/rss/search?q=site%3A99bitcoins.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("dailycoin.com", "https://news.google.com/rss/search?q=site%3Adailycoin.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("cryptodaily.co.uk", "https://news.google.com/rss/search?q=site%3Acryptodaily.co.uk%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("forkast.news", "https://news.google.com/rss/search?q=site%3Aforkast.news%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("cryptonews.net", "https://news.google.com/rss/search?q=site%3Acryptonews.net%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("bitcoinworld.net", "https://news.google.com/rss/search?q=site%3Abitcoinworld.net%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("bitcoin.com", "https://news.google.com/rss/search?q=site%3Abitcoin.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("ethereum.org", "https://news.google.com/rss/search?q=site%3Aethereum.org%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("solana.com", "https://news.google.com/rss/search?q=site%3Asolana.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("ripple.com", "https://news.google.com/rss/search?q=site%3Aripple.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("cardano.org", "https://news.google.com/rss/search?q=site%3Acardano.org%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("chain.link", "https://news.google.com/rss/search?q=site%3Achain.link%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("polygon.technology", "https://news.google.com/rss/search?q=site%3Apolygon.technology%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("messari.io", "https://news.google.com/rss/search?q=site%3Amessari.io%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("glassnode.com", "https://news.google.com/rss/search?q=site%3Aglassnode.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("cryptoquant.com", "https://news.google.com/rss/search?q=site%3Acryptoquant.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("intotheblock.com", "https://news.google.com/rss/search?q=site%3Aintotheblock.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("kaiko.com", "https://news.google.com/rss/search?q=site%3Akaiko.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("delphidigital.io", "https://news.google.com/rss/search?q=site%3Adelphidigital.io%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("thecryptobasic.com", "https://news.google.com/rss/search?q=site%3Athecryptobasic.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("rekt.news", "https://news.google.com/rss/search?q=site%3Arekt.news%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("immunefi.com", "https://news.google.com/rss/search?q=site%3Aimmunefi.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("certik.com", "https://news.google.com/rss/search?q=site%3Acertik.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("coinmarketcap.com", "https://news.google.com/rss/search?q=site%3Acoinmarketcap.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("coingecko.com", "https://news.google.com/rss/search?q=site%3Acoingecko.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("tradingview.com", "https://news.google.com/rss/search?q=site%3Atradingview.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("fxstreet.com", "https://news.google.com/rss/search?q=site%3Afxstreet.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("investing.com", "https://news.google.com/rss/search?q=site%3Ainvesting.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("marketwatch.com", "https://news.google.com/rss/search?q=site%3Amarketwatch.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("cnbc.com", "https://news.google.com/rss/search?q=site%3Acnbc.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("bloomberg.com", "https://news.google.com/rss/search?q=site%3Abloomberg.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("reuters.com", "https://news.google.com/rss/search?q=site%3Areuters.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("finance.yahoo.com", "https://news.google.com/rss/search?q=site%3Afinance.yahoo.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("wsj.com", "https://news.google.com/rss/search?q=site%3Awsj.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("ft.com", "https://news.google.com/rss/search?q=site%3Aft.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("theguardian.com", "https://news.google.com/rss/search?q=site%3Atheguardian.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("bbc.com", "https://news.google.com/rss/search?q=site%3Abbc.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("aljazeera.com", "https://news.google.com/rss/search?q=site%3Aaljazeera.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("axios.com", "https://news.google.com/rss/search?q=site%3Aaxios.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("fortune.com", "https://news.google.com/rss/search?q=site%3Afortune.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("forbes.com", "https://news.google.com/rss/search?q=site%3Aforbes.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("techcrunch.com", "https://news.google.com/rss/search?q=site%3Atechcrunch.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("theverge.com", "https://news.google.com/rss/search?q=site%3Atheverge.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("economist.com", "https://news.google.com/rss/search?q=site%3Aeconomist.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("businessinsider.com", "https://news.google.com/rss/search?q=site%3Abusinessinsider.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("apnews.com", "https://news.google.com/rss/search?q=site%3Aapnews.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("nytimes.com", "https://news.google.com/rss/search?q=site%3Anytimes.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("washingtonpost.com", "https://news.google.com/rss/search?q=site%3Awashingtonpost.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("thehill.com", "https://news.google.com/rss/search?q=site%3Athehill.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("politico.com", "https://news.google.com/rss/search?q=site%3Apolitico.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("scmp.com", "https://news.google.com/rss/search?q=site%3Ascmp.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("nikkei.com", "https://news.google.com/rss/search?q=site%3Anikkei.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("dw.com", "https://news.google.com/rss/search?q=site%3Adw.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("euronews.com", "https://news.google.com/rss/search?q=site%3Aeuronews.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("france24.com", "https://news.google.com/rss/search?q=site%3Afrance24.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("lemonde.fr", "https://news.google.com/rss/search?q=site%3Alemonde.fr%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("lesechos.fr", "https://news.google.com/rss/search?q=site%3Alesechos.fr%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("latimes.com", "https://news.google.com/rss/search?q=site%3Alatimes.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("usatoday.com", "https://news.google.com/rss/search?q=site%3Ausatoday.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("abcnews.go.com", "https://news.google.com/rss/search?q=site%3Aabcnews.go.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("cbsnews.com", "https://news.google.com/rss/search?q=site%3Acbsnews.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("nbcnews.com", "https://news.google.com/rss/search?q=site%3Anbcnews.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("foxbusiness.com", "https://news.google.com/rss/search?q=site%3Afoxbusiness.com%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("federalreserve.gov", "https://news.google.com/rss/search?q=site%3Afederalreserve.gov%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("ecb.europa.eu", "https://news.google.com/rss/search?q=site%3Aecb.europa.eu%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("bankofengland.co.uk", "https://news.google.com/rss/search?q=site%3Abankofengland.co.uk%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("boj.or.jp", "https://news.google.com/rss/search?q=site%3Aboj.or.jp%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("bankofcanada.ca", "https://news.google.com/rss/search?q=site%3Abankofcanada.ca%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("rba.gov.au", "https://news.google.com/rss/search?q=site%3Arba.gov.au%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("bls.gov", "https://news.google.com/rss/search?q=site%3Abls.gov%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("bea.gov", "https://news.google.com/rss/search?q=site%3Abea.gov%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("imf.org", "https://news.google.com/rss/search?q=site%3Aimf.org%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
    ("bis.org", "https://news.google.com/rss/search?q=site%3Abis.org%20(crypto%20OR%20bitcoin%20OR%20blockchain%20OR%20markets%20OR%20economy%20OR%20inflation%20OR%20rates)&hl=en-US&gl=US&ceid=US:en"),
]

# Ten official macro/statistical publishers; feeds expose releases and statements,
# not a guaranteed complete forward-looking economic calendar.
ECONOMIC_SOURCES = [
    ("Federal Reserve", "https://www.federalreserve.gov/feeds/press_all.xml"),
    ("European Central Bank", "https://www.ecb.europa.eu/rss/press.html"),
    ("Bank of England", "https://www.bankofengland.co.uk/rss/news"),
    ("Bank of Japan", "https://www.boj.or.jp/en/rss/whatsnew.xml"),
    ("Bank of Canada", "https://www.bankofcanada.ca/content_type/press-releases/feed/"),
    ("Reserve Bank of Australia", "https://www.rba.gov.au/rss/rss-cb-media-releases.xml"),
    ("US Bureau of Labor Statistics", "https://www.bls.gov/feed/bls_latest.rss"),
    ("US Bureau of Economic Analysis", "https://www.bea.gov/news/current-releases?format=feed"),
    ("Eurostat", "https://ec.europa.eu/eurostat/api/dissemination/catalogue/rss/en/statistics-update.rss"),
    ("International Monetary Fund", "https://www.imf.org/en/News/rss?language=eng"),
]

POSITIVE = ("approval", "approved", "adoption", "inflow", "record high", "surge", "bullish", "breakthrough",
            "partnership", "launch", "growth", "rate cut", "easing", "ETF inflow", "accumulation",
            "acquittal", "settlement", "clarity", "upgrade")
NEGATIVE = ("hack", "exploit", "breach", "lawsuit", "ban", "banned", "outflow", "liquidation", "crash",
            "collapse", "fraud", "insolvency", "bankruptcy", "sanction", "war", "attack", "default",
            "rate hike", "tightening", "inflation jumps", "sell-off", "vulnerability", "downtime")
HIGH_IMPACT = ("interest rate", "rate decision", "fomc", "federal reserve", "inflation", "cpi", "ppi",
               "gdp", "payroll", "unemployment", "central bank", "bank of england", "ecb", "boj",
               "sanction", "war", "invasion", "tariff", "default", "financial stability", "emergency")
MEDIUM_IMPACT = ("pmi", "retail sales", "trade balance", "industrial production", "consumer confidence",
                 "minutes", "speech", "budget", "treasury", "oil inventory", "housing", "wages")
RISK_TERMS = ("hack", "exploit", "war", "sanction", "default", "bankruptcy", "crisis", "liquidation", "attack")
HAWKISH = ("rate hike", "tightening", "hawkish", "higher for longer", "inflation accelerates")
DOVISH = ("rate cut", "easing", "dovish", "quantitative easing", "cuts rates")

def _text(node, names):
    for name in names:
        found = node.find(name)
        if found is not None and found.text:
            return unescape(re.sub(r"<[^>]+>", " ", found.text)).strip()
    return ""

def _date(value):
    if not value:
        return None
    try:
        d = parsedate_to_datetime(value)
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return d.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        pass
    try:
        d = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return d.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None

def _parse_feed(xml_bytes, source, category, now):
    root = ET.fromstring(xml_bytes)
    entries = root.findall(".//item")
    if not entries:
        entries = [x for x in root.iter() if x.tag.rsplit("}", 1)[-1] == "entry"]
    out = []
    cutoff = now - WINDOW
    for item in entries:
        title = _text(item, ["title", "{http://www.w3.org/2005/Atom}title"])
        summary = (_text(item, ["description", "summary", "{http://purl.org/rss/1.0/modules/content/}encoded",
                                "{http://www.w3.org/2005/Atom}summary",
                                "{http://www.w3.org/2005/Atom}content"]))[:1200]
        link = _text(item, ["link"])
        if not link:
            for child in item:
                if child.tag.rsplit("}", 1)[-1] == "link":
                    link = child.attrib.get("href", "")
                    if link: break
        published = (_text(item, ["pubDate", "published", "updated",
                                  "{http://www.w3.org/2005/Atom}published",
                                  "{http://www.w3.org/2005/Atom}updated"]))
        published_dt = _date(published)
        if not title or not link or not published_dt or published_dt < cutoff or published_dt > now + timedelta(minutes=10):
            continue
        text = (title + " " + summary).lower()
        sentiment, score = analyze_sentiment(text)
        impact = "high" if any(k in text for k in HIGH_IMPACT) else (
            "medium" if any(k in text for k in MEDIUM_IMPACT) else "low")
        out.append({
            "id": link, "title": title[:300], "summary": summary[:700],
            "source": source, "url": link, "published_at": published_dt.isoformat(),
            "category": category, "sentiment": sentiment, "sentiment_score": score,
            "impact": impact,
        })
    return out

def analyze_sentiment(text):
    pos = sum(1 for word in POSITIVE if word in text)
    neg = sum(1 for word in NEGATIVE if word in text)
    if pos == neg: return "neutral", 0.0
    return ("positive", min(1.0, (pos-neg)/3)) if pos > neg else ("negative", max(-1.0, (pos-neg)/3))

def _fetch_one(source, url, category, now):
    try:
        response = requests.get(url, timeout=(4, 8), headers={"User-Agent": USER_AGENT},
                                allow_redirects=True, stream=True)
        if response.status_code != 200:
            return source, [], False
        chunks=[]; size=0
        for chunk in response.iter_content(65536):
            size += len(chunk)
            if size > MAX_BYTES: break
            chunks.append(chunk)
        if not chunks: return source, [], False
        return source, _parse_feed(b"".join(chunks), source, category, now), True
    except Exception as exc:
        log.debug("Feed unavailable %s: %s", source, exc)
        return source, [], False

ECONOMIC_CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.xml"

def _parse_upcoming_calendar(xml_bytes, now):
    """Parse Forex Factory's weekly calendar and keep only the next 24 hours."""
    root = ET.fromstring(xml_bytes)
    eastern = ZoneInfo("America/New_York")
    rows = []
    for event in root.iter():
        if event.tag.rsplit("}", 1)[-1].lower() != "event":
            continue
        values = {}
        for child in event:
            values[child.tag.rsplit("}", 1)[-1].lower()] = (child.text or "").strip()
        title = values.get("title", "")
        country = values.get("country", "").upper()
        date_text = values.get("date", "")
        time_text = values.get("time", "")
        if not title or not date_text or not time_text:
            continue
        if time_text.lower() in {"all day", "tentative", "—", "-", ""}:
            continue
        event_dt = None
        for date_fmt in ("%m-%d-%Y", "%Y-%m-%d", "%d-%m-%Y"):
            try:
                day = datetime.strptime(date_text, date_fmt).date()
                break
            except ValueError:
                day = None
        if day is None:
            continue
        for time_fmt in ("%I:%M%p", "%I:%M %p", "%H:%M"):
            try:
                clock = datetime.strptime(time_text.upper().replace(" ", ""), time_fmt).time()
                event_dt = datetime.combine(day, clock, tzinfo=eastern).astimezone(timezone.utc)
                break
            except ValueError:
                continue
        if event_dt is None or not (now < event_dt <= now + WINDOW):
            continue
        impact_text = values.get("impact", "").lower()
        impact = "high" if "high" in impact_text else ("medium" if "medium" in impact_text else "low")
        rows.append({
            "id": f"{event_dt.isoformat()}:{country}:{title}",
            "title": title[:250],
            "country": country,
            "currency": country,
            "impact": impact,
            "event_at": event_dt.isoformat(),
            "source": "Forex Factory",
            "url": "https://www.forexfactory.com/calendar",
            "forecast": values.get("forecast", ""),
            "previous": values.get("previous", ""),
            "actual": values.get("actual", ""),
            "category": "scheduled_economic_release",
        })
    unique = {row["id"]: row for row in rows}
    return sorted(unique.values(), key=lambda row: row["event_at"])


def _fetch_upcoming_calendar(now):
    try:
        response = requests.get(
            ECONOMIC_CALENDAR_URL, timeout=(4, 8),
            headers={"User-Agent": USER_AGENT}, allow_redirects=True
        )
        if response.status_code != 200:
            return []
        return _parse_upcoming_calendar(response.content[:MAX_BYTES], now)
    except Exception as exc:
        log.warning("Scheduled economic calendar unavailable: %s", exc)
        return []


def fetch_and_analyze(now=None):
    """Fetch all configured publishers and return only items from the last 24h."""
    now = now or datetime.now(timezone.utc)
    jobs = [(n,u,"news") for n,u in NEWS_SOURCES] + [(n,u,"economic") for n,u in ECONOMIC_SOURCES]
    articles=[]; events=[]; successful=set()
    upcoming_events = _fetch_upcoming_calendar(now)
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures=[pool.submit(_fetch_one,n,u,c,now) for n,u,c in jobs]
        for future in as_completed(futures):
            try:
                source, items, ok=future.result()
                if ok: successful.add(source)
                (events if any(source == x[0] for x in ECONOMIC_SOURCES) else articles).extend(items)
            except Exception:
                continue
    def unique(rows):
        seen=set(); result=[]
        for row in sorted(rows,key=lambda x:x["published_at"],reverse=True):
            key=row["url"].split("#",1)[0].rstrip("/")
            if key not in seen:
                seen.add(key); result.append(row)
        return result
    articles=unique(articles)
    events=unique(events)
    return {
        "news": articles[:500],
        "economic_events": events,
        "upcoming_economic_events": upcoming_events,
        "news_stats": {
            "configured_sources":len(NEWS_SOURCES),
            "economic_sources":len(ECONOMIC_SOURCES),
            "successful_sources":len(successful),
            "news_count_24h":len(articles),
            "economic_events_24h":len(events),
            "fetched_at":now.isoformat(),
            "window_hours":24,
        },
    }

def market_news_features(news, events):
    """Eight stable numeric context features appended to every new signal vector."""
    now=datetime.now(timezone.utc)
    cutoff=now-timedelta(hours=24)
    def recent(rows):
        kept=[]
        for row in rows or []:
            try:
                published=_date(row.get("published_at"))
                if published and cutoff <= published <= now+timedelta(minutes=10):
                    kept.append(row)
            except (AttributeError,TypeError):
                continue
        return kept[:500]
    rows=recent(news)
    econ=recent(events)
    scores=[float(x.get("sentiment_score",0)) for x in rows]
    avg=sum(scores)/len(scores) if scores else 0.0
    pos=sum(x>0 for x in scores); neg=sum(x<0 for x in scores)
    high=sum(x.get("impact")=="high" for x in econ)
    risk=sum(any(k in (x.get("title","")+" "+x.get("summary","")).lower() for k in RISK_TERMS) for x in rows+econ)
    macro_text=" ".join((x.get("title","")+" "+x.get("summary","")).lower() for x in econ)
    macro_bias=(sum(k in macro_text for k in DOVISH)-sum(k in macro_text for k in HAWKISH))
    return [
        max(-1.0,min(1.0,avg)),
        min(1.0,len(rows)/100.0),
        (pos/len(scores)) if scores else 0.0,
        (neg/len(scores)) if scores else 0.0,
        min(1.0,len(econ)/20.0),
        min(1.0,high/10.0),
        max(-1.0,min(1.0,macro_bias/3.0)),
        min(1.0,risk/10.0),
    ]

def market_news_adjustment(news, events):
    features=market_news_features(news,events)
    # Small, bounded influence: sentiment informs the scanner but cannot dominate technicals.
    return max(-0.04,min(0.04,features[0]*0.025 + features[6]*0.015)), features
