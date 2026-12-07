"""
Paper-trading engine v1 (technical-only, daily bars, Nifty large caps).

Run:  python engine.py backtest

Rules (all decisions at day-t close, orders fill at day t+1 open -> no lookahead):
- Score 0-100: trend (30) + 63-day momentum rank (40) + 20-day breakout (20) + RSI zone (10)
- Entry: score >= ENTRY_SCORE, close > SMA200, Nifty close > Nifty SMA200
- Stop: entry - 2*ATR, trailing at highest close - 3*ATR (only moves up)
- Exit: stop hit, close < SMA50, or MAX_HOLD days
- Sizing: risk 2% of equity per trade, max 20% of equity per position
- Limits: 5 positions, max 2 per sector
- Costs: 0.17% per side (STT + stamp + charges + slippage assumption)
"""
import sys
import numpy as np
import pandas as pd

# ---------------- CONFIG ----------------
CAPITAL = 10_000.0
MAX_POSITIONS = 5
MAX_PER_SECTOR = 2
RISK_PER_TRADE = 0.02
MAX_POS_PCT = 0.20
ATR_STOP_MULT = 2.0
TRAIL_MULT = 3.0
MAX_HOLD = 40
ENTRY_SCORE = 70
COST_PER_SIDE = 0.0017
WARMUP = 200

# Starter universe (~50 liquid large caps). Extend/edit as needed.
UNIVERSE = {
    "HDFCBANK": "Bank", "ICICIBANK": "Bank", "SBIN": "Bank", "KOTAKBANK": "Bank",
    "AXISBANK": "Bank", "INDUSINDBK": "Bank", "BANKBARODA": "Bank",
    "BAJFINANCE": "Fin", "BAJAJFINSV": "Fin", "SBILIFE": "Fin", "HDFCLIFE": "Fin",
    "TCS": "IT", "INFY": "IT", "HCLTECH": "IT", "WIPRO": "IT", "TECHM": "IT",
    "RELIANCE": "Energy", "ONGC": "Energy", "BPCL": "Energy", "IOC": "Energy",
    "NTPC": "Power", "POWERGRID": "Power", "TATAPOWER": "Power",
    "MARUTI": "Auto", "M&M": "Auto", "BAJAJ-AUTO": "Auto", "EICHERMOT": "Auto",
    "HEROMOTOCO": "Auto",
    "HINDUNILVR": "FMCG", "ITC": "FMCG", "NESTLEIND": "FMCG", "BRITANNIA": "FMCG",
    "TATACONSUM": "FMCG",
    "TATASTEEL": "Metal", "JSWSTEEL": "Metal", "HINDALCO": "Metal",
    "COALINDIA": "Metal", "VEDL": "Metal",
    "SUNPHARMA": "Pharma", "DRREDDY": "Pharma", "CIPLA": "Pharma", "DIVISLAB": "Pharma",
    "LT": "Infra", "ULTRACEMCO": "Infra", "GRASIM": "Infra", "ADANIPORTS": "Infra",
    "TITAN": "Consumer", "ASIANPAINT": "Consumer",
    "BHARTIARTL": "Telecom", "ADANIENT": "Conglomerate",
}
INDEX = "^NSEI"


# ---------------- DATA ----------------
def load_data(period="5y"):
    import yfinance as yf
    tickers = [s + ".NS" for s in UNIVERSE] + [INDEX]
    raw = yf.download(tickers, period=period, auto_adjust=True,
                      group_by="ticker", progress=False, threads=True)
    data = {}
    for t in tickers:
        try:
            df = raw[t][["Open", "High", "Low", "Close", "Volume"]].dropna()
        except KeyError:
            print("skip (no data):", t)
            continue
        if len(df) > WARMUP + 100:
            data[t.replace(".NS", "")] = df
        else:
            print("skip (short history):", t)
    return data


# ---------------- INDICATORS / SCORING ----------------
def add_indicators(df):
    d = df.copy()
    c = d["Close"]
    d["sma50"] = c.rolling(50).mean()
    d["sma200"] = c.rolling(200).mean()
    pc = c.shift(1)
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - pc).abs(),
                    (d["Low"] - pc).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    d["rsi"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    d["hh20"] = d["High"].rolling(20).max().shift(1)  # prior 20-day high
    d["ret63"] = c.pct_change(63)
    return d


def build_scores(ind):
    syms = [s for s in ind if s != INDEX]
    ret = pd.DataFrame({s: ind[s]["ret63"] for s in syms})
    rank = ret.rank(axis=1, pct=True)
    out = {}
    for s in syms:
        d = ind[s]
        sc = (d["Close"] > d["sma50"]).astype(float) * 15
        sc = sc + (d["sma50"] > d["sma200"]).astype(float) * 15
        sc = sc + rank[s].reindex(d.index).fillna(0) * 40
        sc = sc + (d["Close"] > d["hh20"]).astype(float) * 20
        rsi = d["rsi"]
        sc = sc + np.where(rsi.between(50, 70), 10, np.where(rsi.between(70, 78), 5, 0))
        out[s] = sc
    return pd.DataFrame(out)


# ---------------- BACKTEST ----------------
def backtest(ind, scores):
    nifty = ind[INDEX]
    idx = nifty.index
    scores = scores.reindex(idx)
    cash = CAPITAL
    pos, trades, eq_rows = {}, [], []
    pend_sell, pend_buy = {}, []

    def sell(s, px, reason, dt):
        nonlocal cash
        p = pos.pop(s)
        proceeds = p["qty"] * px * (1 - COST_PER_SIDE)
        basis = p["qty"] * p["entry"] * (1 + COST_PER_SIDE)
        cash += proceeds
        trades.append(dict(symbol=s, sector=p["sector"], entry_date=p["date"],
                           exit_date=dt, qty=p["qty"], entry=p["entry"], exit=px,
                           reason=reason, pnl=proceeds - basis,
                           ret=proceeds / basis - 1))

    for i in range(WARMUP, len(idx)):
        dt = idx[i]
        eq_prev = eq_rows[-1]["equity"] if eq_rows else CAPITAL

        # 1) fill yesterday's orders at today's open
        for s, reason in list(pend_sell.items()):
            if s in pos and dt in ind[s].index:
                sell(s, ind[s].at[dt, "Open"], reason, dt)
        pend_sell = {}
        for s, atr in pend_buy:
            if s in pos or len(pos) >= MAX_POSITIONS or dt not in ind[s].index:
                continue
            op = ind[s].at[dt, "Open"]
            risk_ps = ATR_STOP_MULT * atr
            if risk_ps <= 0 or np.isnan(risk_ps):
                continue
            qty = int(min(eq_prev * RISK_PER_TRADE / risk_ps,
                          eq_prev * MAX_POS_PCT / op,
                          cash / (op * (1 + COST_PER_SIDE))))
            if qty < 1:
                continue  # can't afford even 1 share within limits
            cash -= qty * op * (1 + COST_PER_SIDE)
            pos[s] = dict(qty=qty, entry=op, stop=op - risk_ps, hi=op, days=0,
                          sector=UNIVERSE[s], date=dt)
        pend_buy = []

        # 2) intraday stop check (gap-down fills at open)
        for s in list(pos):
            d = ind[s]
            if dt in d.index and d.at[dt, "Low"] <= pos[s]["stop"]:
                sell(s, min(d.at[dt, "Open"], pos[s]["stop"]), "stop", dt)

        # 3) end-of-day: update trailing stops, exit signals, mark to market
        mtm = 0.0
        for s, p in pos.items():
            d = ind[s]
            if dt not in d.index:
                mtm += p["qty"] * p["hi"]
                continue
            c = d.at[dt, "Close"]
            p["days"] += 1
            p["hi"] = max(p["hi"], c)
            if not np.isnan(d.at[dt, "atr"]):
                p["stop"] = max(p["stop"], p["hi"] - TRAIL_MULT * d.at[dt, "atr"])
            if c < d.at[dt, "sma50"]:
                pend_sell[s] = "trend"
            elif p["days"] >= MAX_HOLD:
                pend_sell[s] = "time"
            mtm += p["qty"] * c
        eq_rows.append(dict(date=dt, equity=cash + mtm))

        # 4) entry signals for tomorrow
        regime = nifty.at[dt, "Close"] > nifty.at[dt, "sma200"]
        slots = MAX_POSITIONS - len(pos)
        if regime and slots > 0:
            row = scores.loc[dt].dropna()
            cands = row[row >= ENTRY_SCORE].sort_values(ascending=False)
            sector_n = {}
            for s in pos:
                sector_n[pos[s]["sector"]] = sector_n.get(pos[s]["sector"], 0) + 1
            for s in cands.index:
                if s in pos or dt not in ind[s].index:
                    continue
                d = ind[s]
                if not d.at[dt, "Close"] > d.at[dt, "sma200"]:
                    continue
                sec = UNIVERSE[s]
                if sector_n.get(sec, 0) >= MAX_PER_SECTOR:
                    continue
                pend_buy.append((s, d.at[dt, "atr"]))
                sector_n[sec] = sector_n.get(sec, 0) + 1
                if len(pend_buy) >= slots:
                    break

    eq = pd.DataFrame(eq_rows).set_index("date")
    return eq, pd.DataFrame(trades)


# ---------------- REPORT ----------------
def report(eq, trades, nifty):
    e = eq["equity"]
    yrs = (e.index[-1] - e.index[0]).days / 365.25
    tot = e.iloc[-1] / e.iloc[0] - 1
    cagr = (1 + tot) ** (1 / yrs) - 1
    dd = (e / e.cummax() - 1).min()
    dr = e.pct_change().dropna()
    sharpe = dr.mean() / dr.std() * np.sqrt(252) if dr.std() > 0 else 0
    n = nifty["Close"].loc[e.index[0]:]
    ntot = n.iloc[-1] / n.iloc[0] - 1
    ndd = (n / n.cummax() - 1).min()
    print(f"\nPeriod: {e.index[0].date()} -> {e.index[-1].date()} ({yrs:.1f} yrs)")
    print(f"Strategy : total {tot:+.1%} | CAGR {cagr:+.1%} | max DD {dd:.1%} | Sharpe {sharpe:.2f}")
    print(f"Nifty B&H: total {ntot:+.1%} | max DD {ndd:.1%}")
    print(f"Final equity: Rs {e.iloc[-1]:,.0f} (start Rs {CAPITAL:,.0f})")
    if len(trades):
        w = trades[trades.pnl > 0]
        l = trades[trades.pnl <= 0]
        pf = w.pnl.sum() / abs(l.pnl.sum()) if len(l) and l.pnl.sum() != 0 else float("inf")
        print(f"Trades: {len(trades)} | win rate {len(w)/len(trades):.0%} | "
              f"avg win Rs {w.pnl.mean() if len(w) else 0:,.0f} | "
              f"avg loss Rs {l.pnl.mean() if len(l) else 0:,.0f} | profit factor {pf:.2f}")
        print("Exit reasons:", trades.reason.value_counts().to_dict())
    print("\nBy calendar year (strategy vs Nifty):")
    for y, g in e.groupby(e.index.year):
        ng = n[n.index.year == y]
        print(f"  {y}: {g.iloc[-1]/g.iloc[0]-1:+.1%}  vs  {ng.iloc[-1]/ng.iloc[0]-1:+.1%}")


def run_backtest(data=None):
    data = data or load_data()
    if INDEX not in data:
        sys.exit("Index data missing; cannot run.")
    ind = {s: add_indicators(df) for s, df in data.items()}
    scores = build_scores(ind)
    eq, trades = backtest(ind, scores)
    report(eq, trades, ind[INDEX])
    eq.to_csv("equity.csv")
    trades.to_csv("trades.csv", index=False)
    print("\nSaved equity.csv and trades.csv")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "backtest":
        run_backtest()
    else:
        print("Usage: python engine.py backtest")
