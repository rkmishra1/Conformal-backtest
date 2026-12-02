"""Fetch daily closes for the empirical application from Yahoo Finance chart API."""
import json
import time
import urllib.request

SERIES = {
    "SPX": "^GSPC",
    "STOXX50E": "^STOXX50E",
    "N225": "^N225",
    "USDJPY": "JPY=X",
    "TLT": "TLT",
    "BTC": "BTC-USD",
}
P1, P2 = 946684800, 1767139200  # 2000-01-01 .. 2025-12-31


def fetch(sym):
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.request.quote(sym)}"
           f"?period1={P1}&period2={P2}&interval=1d&events=history")
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"})
    with urllib.request.urlopen(req, timeout=30) as r:
        d = json.loads(r.read().decode())
    res = d["chart"]["result"][0]
    ts = res["timestamp"]
    ind = res["indicators"]
    closes = ind["quote"][0]["close"]
    adj = ind.get("adjclose", [{}])[0].get("adjclose", closes)
    rows = [(t, c, a) for t, c, a in zip(ts, closes, adj) if c is not None]
    return rows


for name, sym in SERIES.items():
    rows = fetch(sym)
    with open(f"data_{name}.csv", "w") as f:
        f.write("date,close,adjclose\n")
        for t, c, a in rows:
            f.write(f"{time.strftime('%Y-%m-%d', time.gmtime(t))},{c},{a}\n")
    print(name, sym, len(rows), rows[0][0] and time.strftime("%Y-%m-%d", time.gmtime(rows[0][0])),
          "->", time.strftime("%Y-%m-%d", time.gmtime(rows[-1][0])), flush=True)
    time.sleep(1.0)
print("ALL DONE")
