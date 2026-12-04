"""Candlestick patterns and candidate shape mining over the latest 20 closed bars."""
def detect_patterns(candles,window=20):
    rows=candles[-window:]; found=[]
    if len(rows)<2:return found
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

    # Multi-candle structures use only candles already closed at this point.
    if len(rows)>=2:
        p=rows[-2]; po,ph,pl,pc=p["open"],p["high"],p["low"],p["close"]
        o,h,l,cl=rows[-1]["open"],rows[-1]["high"],rows[-1]["low"],rows[-1]["close"]
        prev_body=abs(pc-po); prev_mid=(po+pc)/2.0
        if h<ph and l>pl:
            found.append({"name":"inside_bar","index":len(rows)-1})
        if h>ph and l<pl:
            found.append({"name":"outside_bar","index":len(rows)-1})
        if pc<po and cl>o and o<=pc and cl>prev_mid and cl<po:
            found.append({"name":"piercing_line","index":len(rows)-1})
        if pc>po and cl<o and o>=pc and cl<prev_mid and cl>po:
            found.append({"name":"dark_cloud_cover","index":len(rows)-1})
    if len(rows)>=3:
        a,b,z=rows[-3],rows[-2],rows[-1]
        a_body=abs(a["close"]-a["open"])
        b_body=abs(b["close"]-b["open"])
        a_mid=(a["open"]+a["close"])/2.0
        b_mid=(b["open"]+b["close"])/2.0
        b_small=b_body/max(b["high"]-b["low"],1e-12)<0.30
        if a["close"]<a["open"] and b_small and z["close"]>z["open"] and z["close"]>a_mid:
            found.append({"name":"morning_star","index":len(rows)-1})
        if a["close"]>a["open"] and b_small and z["close"]<z["open"] and z["close"]<a_mid:
            found.append({"name":"evening_star","index":len(rows)-1})
        last3=rows[-3:]
        bullish=all(x["close"]>x["open"] for x in last3)
        bearish=all(x["close"]<x["open"] for x in last3)
        if bullish and last3[0]["close"]<last3[1]["close"]<last3[2]["close"]:
            found.append({"name":"three_white_soldiers","index":len(rows)-1})
        if bearish and last3[0]["close"]>last3[1]["close"]>last3[2]["close"]:
            found.append({"name":"three_black_crows","index":len(rows)-1})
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
