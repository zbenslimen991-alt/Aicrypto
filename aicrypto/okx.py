"""Public OKX market-data access only."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import requests

log = logging.getLogger(__name__)

class OKXClient:
    def __init__(self, base_url, timeout=20, workers=6):
        self.base_url, self.timeout, self.workers = base_url.rstrip("/"), timeout, workers
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "Aicrypto-PaperResearch/0.1"

    def _get(self, path, params):
        response = self.session.get(self.base_url + path, params=params, timeout=self.timeout)
        response.raise_for_status()
        payload = response.json()
        if payload.get("code") != "0":
            raise RuntimeError(f"OKX error {payload.get('code')}: {payload.get('msg')}")
        return payload.get("data", [])

    def instruments(self):
        rows = self._get("/api/v5/public/instruments", {"instType": "SPOT"})
        return sorted({x["instId"] for x in rows if x.get("state") == "live"
                       and x.get("quoteCcy") == "USDT" and x.get("instId", "").endswith("-USDT")})

    def tickers(self):
        """Fetch the current best bid/ask and 24h quote turnover for all spot instruments."""
        rows = self._get("/api/v5/market/tickers", {"instType": "SPOT"})
        result = {}
        for row in rows:
            symbol = row.get("instId")
            if not symbol or not symbol.endswith("-USDT"):
                continue
            try:
                result[symbol] = {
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
