"""Candlestick patterns and candidate shape mining over the latest 20 closed bars."""
def detect_patterns(candles,window=20):
    rows=candles[-window:]; found=[]
    if len(rows)<5:return found
    counts={}
    for i,r in enumerate(rows):
        o,h,l,c=r["open"],r["high"],r["low"],r["close"]; span=max(h-l,1e-12)
        body=abs(c-o); upper=h-max(o,c); lower=min(o,c)-l
        if body/span<.1 and upper/span>.25 and lower/span>.25: found.append({"name":"doji_like","index":i})
        if lower>body*2 and upper<body*.8 and c>o: found.append({"name":"hammer_candidate","index":i})
        if upper>body*2 and lower<body*.8 and c<o: found.append({"name":"shooting_star_candidate","index":i})
        if i:
            p=rows[i-1]; po,pc=p["open"],p["close"]
            if c>o and pc<po and o<=pc and c>=po: found.append({"name":"bullish_engulfing","index":i})
            if c<o and pc>po and o>=pc and c<=po: found.append({"name":"bearish_engulfing","index":i})
        sig=(round((c-o)/span,1),round((max(o,c)-l)/span,1))
        counts[sig]=counts.get(sig,0)+1
    for sig,n in counts.items():
        if n>=2: found.append({"name":f"shape_{sig[0]}_{sig[1]}","candidate":True,"count":n})
    return found

 
def detect_entry_patterns(candles, window=20):
    """Return only non-aggregate patterns formed by the latest closed candle."""
    rows = (candles or [])[-window:]
    if not rows:
        return []
    last_index = len(rows) - 1
    return [item for item in detect_patterns(candles, window)
            if item.get("index") == last_index and not item.get("candidate")]
