"""
Forward paper trading + live dashboard.

Run:  python3 paper.py          (updates state.json and dashboard.html)
      python3 paper.py open     (same, then opens the dashboard on a Mac)

Strategy (forward-test only, NOT a recommendation): monthly top-5 momentum.
- First trading day of each month: decide using the PREVIOUS bar's data,
  fill at that day's open (no lookahead).
- Eligible: close > SMA200 and Nifty close > Nifty SMA200 (else all cash).
- Rank by 63-day return, hold top 5, whole shares, equal target weight.
- Existing holdings that stay in the top 5 are kept as-is (less churn).
- Costs: engine.COST_PER_SIDE per side.
Run it every day (or whenever); missed days are replayed from the data.
"""
import json
import os
import subprocess
import sys
from datetime import datetime

import numpy as np
import pandas as pd

import engine as E

STATE = "state.json"
DASH = "dashboard.html"
TOP_N = 5


# ---------------- signal / trading ----------------
def signal(ind, dt, n=TOP_N):
    nif = ind[E.INDEX]
    regime = bool(nif.at[dt, "Close"] > nif.at[dt, "sma200"])
    rows = []
    for s, d in ind.items():
        if s == E.INDEX or dt not in d.index:
            continue
        r, c, m = d.at[dt, "ret63"], d.at[dt, "Close"], d.at[dt, "sma200"]
        if np.isnan(r) or np.isnan(m) or c <= m:
            continue
        rows.append((s, float(r)))
    rows.sort(key=lambda x: -x[1])
    return regime, rows[:n]


def px_dict(ind, dt, col):
    return {s: float(d.at[dt, col]) for s, d in ind.items()
            if s != E.INDEX and dt in d.index}


def rebalance(st, dt, fills, targets, tag):
    cost = E.COST_PER_SIDE
    day = str(dt.date())
    for s in list(st["holdings"]):
        if s not in targets:
            h = st["holdings"].pop(s)
            px = fills.get(s, st["last_prices"].get(s, h["entry"]))
            st["cash"] += h["qty"] * px * (1 - cost)
            st["trades"].append(dict(date=day, symbol=s, side="SELL", qty=h["qty"],
                                     price=round(px, 2), pnl_pct=round((px / h["entry"] - 1) * 100, 2),
                                     note=tag))
    eq = st["cash"] + sum(h["qty"] * fills.get(s, st["last_prices"].get(s, h["entry"]))
                          for s, h in st["holdings"].items())
    per = eq / TOP_N
    skipped = []
    for s in targets:
        if s in st["holdings"]:
            continue
        px = fills.get(s)
        if px is None:
            continue
        qty = int(min(per, st["cash"]) / (px * (1 + cost)))
        if qty < 1:
            skipped.append(s)
            continue
        st["cash"] -= qty * px * (1 + cost)
        st["holdings"][s] = dict(qty=qty, entry=px, date=day)
        st["trades"].append(dict(date=day, symbol=s, side="BUY", qty=qty,
                                 price=round(px, 2), pnl_pct=None, note=tag))
    st["skipped"] = skipped


def mark(st, ind, dt):
    closes = px_dict(ind, dt, "Close")
    st["last_prices"].update(closes)
    eq = st["cash"] + sum(h["qty"] * st["last_prices"].get(s, h["entry"])
                          for s, h in st["holdings"].items())
    st["history"].append(dict(date=str(dt.date()), equity=round(eq, 2),
                              nifty=round(float(ind[E.INDEX].at[dt, "Close"]), 2)))
    st["last_date"] = str(dt.date())


def update(ind, st):
    nif = ind[E.INDEX]
    idx = nif.index
    if st is None:  # first run: start paper account at the latest close
        dt = idx[-1]
        st = dict(start_date=str(dt.date()), capital=E.CAPITAL, cash=E.CAPITAL,
                  holdings={}, history=[], trades=[], last_date=None,
                  last_prices={}, skipped=[], signal={})
        regime, tg = signal(ind, dt)
        rebalance(st, dt, px_dict(ind, dt, "Close"),
                  [s for s, _ in tg] if regime else [], "initial")
        mark(st, ind, dt)
    else:
        last = pd.Timestamp(st["last_date"])
        for i in range(1, len(idx)):
            dt, prev = idx[i], idx[i - 1]
            if dt <= last:
                continue
            if prev.month != dt.month:
                regime, tg = signal(ind, prev)
                rebalance(st, dt, px_dict(ind, dt, "Open"),
                          [s for s, _ in tg] if regime else [], "monthly")
            mark(st, ind, dt)
    # display info based on latest bar
    dt = idx[-1]
    regime, tg = signal(ind, dt)
    nxt = (dt + pd.offsets.MonthBegin(1)) + pd.offsets.BDay(0)
    st["signal"] = dict(as_of=str(dt.date()), regime=regime,
                        nifty=round(float(nif.at[dt, "Close"]), 2),
                        nifty_sma200=round(float(nif.at[dt, "sma200"]), 2),
                        top=[dict(symbol=s, ret63=round(r * 100, 1)) for s, r in tg],
                        next_rebalance=str(nxt.date()))
    st["updated"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    return st


# ---------------- dashboard ----------------
HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Paper Trading Dashboard</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--tx:#1a1d21;--mut:#6b7280;--bd:#e5e7eb;--up:#0f9d58;--dn:#d93025;--a:#2563eb;--b:#9ca3af}
@media (prefers-color-scheme:dark){:root{--bg:#0f1216;--card:#181c22;--tx:#e8eaed;--mut:#9aa3af;--bd:#2a3039;--up:#34d399;--dn:#f87171;--a:#60a5fa;--b:#6b7280}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:15px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;padding:20px;max-width:1000px;margin:auto}
h1{font-size:20px;margin:0 0 2px}h2{font-size:14px;margin:0 0 10px;color:var(--mut);font-weight:600;text-transform:uppercase;letter-spacing:.04em}
.sub{color:var(--mut);font-size:13px;margin-bottom:16px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-bottom:14px}
.card{background:var(--card);border:1px solid var(--bd);border-radius:12px;padding:14px}
.k{color:var(--mut);font-size:12px}.v{font-size:22px;font-weight:650;margin-top:2px}
.up{color:var(--up)}.dn{color:var(--dn)}
table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:right;padding:7px 6px;border-bottom:1px solid var(--bd)}
th:first-child,td:first-child{text-align:left}th{color:var(--mut);font-weight:600;font-size:12px}
.scroll{overflow-x:auto}canvas{width:100%;height:260px;display:block}
.pill{display:inline-block;padding:2px 9px;border-radius:99px;font-size:12px;font-weight:600;border:1px solid var(--bd)}
.legend{font-size:12px;color:var(--mut);margin-top:6px}.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 10px}
.note{color:var(--mut);font-size:12px;margin-top:14px}
</style></head><body>
<h1>Paper Trading Dashboard</h1>
<div class="sub" id="sub"></div>
<div class="grid" id="kpis"></div>
<div class="card" style="margin-bottom:14px"><h2>Equity vs Nifty 50 (both start at the same value)</h2>
<canvas id="ch"></canvas>
<div class="legend"><i style="background:var(--a)"></i>Strategy<i style="background:var(--b)"></i>Nifty 50</div></div>
<div class="card" style="margin-bottom:14px"><h2>Current holdings</h2><div class="scroll" id="hold"></div></div>
<div class="card" style="margin-bottom:14px"><h2>Signal</h2><div id="sig"></div></div>
<div class="card"><h2>Recent trades</h2><div class="scroll" id="trd"></div></div>
<div class="note">Forward paper-trading experiment with virtual money. Not investment advice; past or simulated results do not predict future returns.
Prices from Yahoo Finance via yfinance (can be delayed or wrong).</div>
<script>
const S = __DATA__;
const $=id=>document.getElementById(id);
const esc=t=>String(t).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const inr=n=>'\u20B9'+Number(n).toLocaleString('en-IN',{maximumFractionDigits:0});
const pct=n=>(n>=0?'+':'')+n.toFixed(2)+'%';
const cls=n=>n>=0?'up':'dn';
const H=S.history, last=H[H.length-1], first=H[0];
let peak=0,mdd=0;H.forEach(h=>{peak=Math.max(peak,h.equity);mdd=Math.min(mdd,h.equity/peak-1)});
const ret=(last.equity/S.capital-1)*100, nret=(last.nifty/first.nifty-1)*100;
const sret=(last.equity/first.equity-1)*100;
$('sub').textContent='Started '+S.start_date+' \u00B7 data as of '+S.last_date+' \u00B7 generated '+S.updated+' \u00B7 '+H.length+' trading day(s)';
const kp=[['Equity',inr(last.equity),''],['Return',pct(ret),cls(ret)],['Nifty 50 (same period)',pct(nret),cls(nret)],
['Vs Nifty',pct(sret-nret),cls(sret-nret)],['Max drawdown',pct(mdd*100),mdd<0?'dn':''],['Cash',inr(S.cash),'']];
$('kpis').innerHTML=kp.map(k=>`<div class="card"><div class="k">${k[0]}</div><div class="v ${k[2]}">${k[1]}</div></div>`).join('');
const hs=Object.entries(S.holdings);
let tv=hs.reduce((a,[s,h])=>a+h.qty*(S.last_prices[s]||h.entry),0)+S.cash;
$('hold').innerHTML=hs.length?'<table><tr><th>Stock</th><th>Qty</th><th>Entry</th><th>Last</th><th>P&amp;L</th><th>Value</th><th>Weight</th></tr>'+
hs.map(([s,h])=>{const p=S.last_prices[s]||h.entry,r=(p/h.entry-1)*100,v=h.qty*p;
return `<tr><td>${esc(s)}</td><td>${h.qty}</td><td>${h.entry.toFixed(2)}</td><td>${p.toFixed(2)}</td><td class="${cls(r)}">${pct(r)}</td><td>${inr(v)}</td><td>${(v/tv*100).toFixed(0)}%</td></tr>`}).join('')+'</table>'
:'<span class="k">No positions (all cash).</span>';
const g=S.signal;
$('sig').innerHTML=`<p style="margin:0 0 8px">Market regime: <span class="pill ${g.regime?'up':'dn'}">${g.regime?'ON \u2013 Nifty above 200-day average':'OFF \u2013 Nifty below 200-day average (strategy goes to cash)'}</span></p>
<p style="margin:0 0 8px" class="k">Nifty ${g.nifty} vs 200-day average ${g.nifty_sma200}. Next rebalance: ~${g.next_rebalance} (first trading day of the month; holidays may shift it).</p>
<p style="margin:0" class="k">Current top-5 by 63-day momentum (what it would buy today): ${g.top.length?g.top.map(t=>esc(t.symbol)+' ('+pct(t.ret63)+')').join(', '):'none'}</p>`+
(S.skipped&&S.skipped.length?`<p class="k" style="margin:8px 0 0">Skipped at last rebalance (share price too high for the position size): ${S.skipped.map(esc).join(', ')}</p>`:'');
const tr=S.trades.slice(-15).reverse();
$('trd').innerHTML=tr.length?'<table><tr><th>Date</th><th>Stock</th><th>Side</th><th>Qty</th><th>Price</th><th>P&amp;L</th><th>Note</th></tr>'+
tr.map(t=>`<tr><td>${t.date}</td><td>${esc(t.symbol)}</td><td>${t.side}</td><td>${t.qty}</td><td>${t.price.toFixed(2)}</td><td class="${t.pnl_pct==null?'':cls(t.pnl_pct)}">${t.pnl_pct==null?'\u2013':pct(t.pnl_pct)}</td><td>${t.note}</td></tr>`).join('')+'</table>':'<span class="k">No trades yet.</span>';
function draw(){
const cv=$('ch'),dpr=window.devicePixelRatio||1,W=cv.clientWidth,Hh=cv.clientHeight;
cv.width=W*dpr;cv.height=Hh*dpr;const c=cv.getContext('2d');c.scale(dpr,dpr);
const css=getComputedStyle(document.documentElement),col=n=>css.getPropertyValue(n).trim();
const a=H.map(h=>h.equity),b=H.map(h=>h.nifty/first.nifty*first.equity);
const all=a.concat(b),lo=Math.min(...all),hi=Math.max(...all),pad=(hi-lo)*0.1||hi*0.01;
const L=52,R=10,T=10,B=24,x=i=>H.length<2?L+(W-L-R)/2:L+i*(W-L-R)/(H.length-1),y=v=>T+(1-(v-(lo-pad))/((hi+pad)-(lo-pad)))*(Hh-T-B);
c.font='11px sans-serif';c.fillStyle=col('--mut');c.strokeStyle=col('--bd');c.lineWidth=1;
for(let k=0;k<=4;k++){const v=lo-pad+(hi-lo+2*pad)*k/4,yy=y(v);c.beginPath();c.moveTo(L,yy);c.lineTo(W-R,yy);c.stroke();c.fillText(inr(v),2,yy+4)}
c.fillText(H[0].date,L,Hh-6);const lt=H[H.length-1].date;c.fillText(lt,W-R-c.measureText(lt).width,Hh-6);
[[b,col('--b')],[a,col('--a')]].forEach(([s,cl])=>{c.strokeStyle=cl;c.fillStyle=cl;c.lineWidth=2;c.beginPath();
s.forEach((v,i)=>i?c.lineTo(x(i),y(v)):c.moveTo(x(i),y(v)));c.stroke();
if(s.length<3)s.forEach((v,i)=>{c.beginPath();c.arc(x(i),y(v),3.5,0,7);c.fill()})});
}
draw();addEventListener('resize',draw);
</script></body></html>"""


def write_dashboard(st):
    with open(DASH, "w", encoding="utf-8") as f:
        f.write(HTML.replace("__DATA__", json.dumps(st)))


def main():
    st = None
    if os.path.exists(STATE):
        with open(STATE) as f:
            st = json.load(f)
    data = E.load_data("2y")
    if E.INDEX not in data:
        sys.exit("Could not download Nifty index data. Try again later.")
    ind = {s: E.add_indicators(df) for s, df in data.items()}
    st = update(ind, st)
    with open(STATE, "w") as f:
        json.dump(st, f, indent=1)
    write_dashboard(st)
    last = st["history"][-1]
    print(f"Updated through {st['last_date']} | equity Rs {last['equity']:,.0f} | "
          f"holdings: {', '.join(st['holdings']) or 'none (cash)'}")
    print(f"Open {os.path.abspath(DASH)} in your browser.")
    if "open" in sys.argv and sys.platform == "darwin":
        subprocess.run(["open", DASH])


if __name__ == "__main__":
    main()
