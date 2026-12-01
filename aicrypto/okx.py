"""Public OKX market-data access only."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import threading
import time
import requests

log = logging.getLogger(__name__)

# Fiat-pegged / cash-equivalent tokens are excluded as base assets from
# the scanner universe. USDT remains the quote currency for the market.
STABLECOIN_BASE_ASSETS = frozenset({
    "USDT", "USDC", "USDE", "USDS", "DAI", "FDUSD", "TUSD", "USDD",
    "PYUSD", "USDP", "BUSD", "USTC", "UST", "FRAX", "USDF", "USD0",
    "USD1", "USDG", "RLUSD", "GUSD", "EURT", "EURC", "EURS", "EUROC",
    "EURCV", "EURI", "AEUR", "XAUT0", "BRZ", "TRYB", "IDRT", "BIDR",
    "PAXG", "MIM", "USDX", "USDXL", "USDK", "USDS", "USX", "USYC",
})


def is_stablecoin_pair(symbol):
    """Return True when the base asset of a market pair is a stablecoin."""
    base, separator, quote = str(symbol or "").partition("-")
    return bool(separator and quote == "USDT" and base.upper() in STABLECOIN_BASE_ASSETS)


class OKXClient:
    def __init__(self, base_url, timeout=20, workers=6):
        self.base_url, self.timeout, self.workers = base_url.rstrip("/"), timeout, workers
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "Aicrypto-PaperResearch/0.1"
        self._rate_lock = threading.Lock()
        self._next_request_at = 0.0
        self._request_interval = 0.06

    def _pace_request(self):
        with self._rate_lock:
            now = time.monotonic()
            wait = max(0.0, self._next_request_at - now)
            self._next_request_at = max(now, self._next_request_at) + self._request_interval
        if wait > 0:
            time.sleep(wait)

    def _get(self, path, params):
        last_error = None
        for attempt in range(4):
            self._pace_request()
            try:
                response = self.session.get(self.base_url + path, params=params, timeout=self.timeout)
                status = int(response.status_code)
                if (status == 429 or status >= 500) and attempt < 3:
                    try:
                        retry_after = float(response.headers.get("Retry-After", 0.0))
                    except (TypeError, ValueError):
                        retry_after = 0.0
                    time.sleep(max(retry_after, 0.5 * (2 ** attempt)))
                    continue
                response.raise_for_status()
                payload = response.json()
                code = str(payload.get("code"))
                if code != "0":
                    message = f"OKX error {code}: {payload.get('msg')}"
                    if code == "50011" and attempt < 3:
                        time.sleep(0.5 * (2 ** attempt))
                        last_error = RuntimeError(message)
                        continue
                    raise RuntimeError(message)
                return payload.get("data", [])
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_error = exc
                if attempt >= 3:
                    raise
                time.sleep(0.5 * (2 ** attempt))
        if last_error:
            raise last_error
        raise RuntimeError("OKX request failed after retries")

    def instruments(self):
        rows = self._get("/api/v5/public/instruments", {"instType": "SPOT"})
        return sorted({x["instId"] for x in rows if x.get("state") == "live"
                       and x.get("quoteCcy") == "USDT" and x.get("instId", "").endswith("-USDT")\n                       and not is_stablecoin_pair(x.get("instId"))})

    def tickers(self):
        """Fetch the current best bid/ask and 24h quote turnover for all spot instruments."""
        rows = self._get("/api/v5/market/tickers", {"instType": "SPOT"})
        result = {}
        for row in rows:
            symbol = row.get("instId")
            if not symbol or not symbol.endswith("-USDT") or is_stablecoin_pair(symbol):
                continue
            try:
                result[symbol] = {
                    "last": float(row.get("last") or 0.0),
                    "bid": float(row.get("bidPx") or 0.0),
                    "ask": float(row.get("askPx") or 0.0),
                    "quote_volume_24h": float(row.get("volCcy24h") or 0.0)
                }
            except (TypeError, ValueError, OverflowError):
                continue
        return result

    def candles(self, symbol, timeframe, limit=300):
        rows = self._get("/api/v5/market/candles", {"instId": symbol, "bar": timeframe, "limit": str(limit)})
        out=[]
        for row in rows:
            if len(row)<9 or str(row[8])!="1": continue
            out.append({"ts":int(row[0]),"open":float(row[1]),"high":float(row[2]),
                        "low":float(row[3]),"close":float(row[4]),"volume":float(row[5])})
        return sorted(out,key=lambda x:x["ts"])

    def snapshot(self,symbols,timeframes,limit=300):
        jobs=[(s,t) for s in symbols for t in timeframes]; data={}; errors=[]
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures={pool.submit(self.candles,s,t,limit):(s,t) for s,t in jobs}
            for future in as_completed(futures):
                s,t=futures[future]
                try:
                    candles=future.result()
                    if candles: data.setdefault(s,{})[t]=candles
                except Exception as exc: errors.append({"symbol":s,"timeframe":t,"error":str(exc)[:200]})
        log.info("Loaded %d streams; %d errors",sum(map(len,data.values())),len(errors))
        return data,errors

def summarize_api_errors(errors):
    """Group scanner request failures into actionable categories."""
    result = {}
    for item in errors or []:
        message = str((item or {}).get("error", "")).lower()
        if "429" in message or "50011" in message or "rate limit" in message or "too many" in message:
            category = "rate_limited"
        elif "timeout" in message or "timed out" in message:
            category = "timeout"
        elif "connection" in message or "reset" in message:
            category = "connection"
        elif "500" in message or "502" in message or "503" in message or "504" in message:
            category = "upstream_server"
        else:
            category = "other"
        result[category] = result.get(category, 0) + 1
    return result

