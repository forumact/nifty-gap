#!/usr/bin/env python3
"""
Nifty opening-gap tracker: predict, record, score.

  python gap_tracker.py backtest          test both models on about 2 years of history
  python gap_tracker.py replay            show the last 5 sessions in detail
  python gap_tracker.py predict evening   run at 15:20 IST: next session's open
  python gap_tracker.py predict morning   run at 08:45 IST: today's open
  python gap_tracker.py score             run at 09:30 IST: fill in what really happened
  python gap_tracker.py report            accuracy so far

It places no orders. Predictions are estimates, not trading advice.
"""
import argparse
import asyncio
import html
import json
import math
import os
import re
import sys
import time as clock
import urllib.parse
import urllib.request
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

IST = ZoneInfo("Asia/Kolkata")
LOG = Path(__file__).resolve().parent / "predictions.csv"

# ---------------- settings you may change ----------------
FLAT_BAND = 0.20      # a gap within +/- this % is called FLAT
RIDGE = 20.0          # higher = more cautious model
MIN_TRAIN = 150       # sessions needed before the model may predict
SLOT_TIME = {"evening": time(15, 20), "morning": time(8, 45)}

TICKERS = {
    "nifty": "^NSEI",
    "sp500_fut": "ES=F",
    "nasdaq_fut": "NQ=F",
    "us10y_note": "ZN=F",      # note PRICE: it falls when the yield rises
    "brent": "BZ=F",
    "dollar_index": "DX-Y.NYB",
    "usdinr": "INR=X",
    "nikkei": "^N225",
    "hangseng": "^HSI",
    "india_vix": "^INDIAVIX",
}
GLOBAL = ["sp500_fut", "nasdaq_fut", "us10y_note", "brent", "dollar_index", "usdinr"]
FEATURES = {
    "evening": ["nifty_day", "nifty_last_hour", "india_vix"] + GLOBAL + ["nikkei", "hangseng"],
    "morning": ["nifty_day"] + GLOBAL + ["nikkei"],
}
LABELS = {
    "nifty_day": "Nifty, full day", "nifty_last_hour": "Nifty, last hour", "india_vix": "India VIX",
    "sp500_fut": "S&P 500 futures", "nasdaq_fut": "Nasdaq futures", "us10y_note": "US 10Y bond price",
    "brent": "Brent crude", "dollar_index": "Dollar index", "usdinr": "USD/INR",
    "nikkei": "Nikkei", "hangseng": "Hang Seng",
}
SLOT_LABEL = {"evening": "3:20 PM", "morning": "8:45 AM"}
ICON = {"GAP UP": "\U0001F7E2", "GAP DOWN": "\U0001F534", "FLAT": "\u26AA"}
COLUMNS = ["slot", "base_date", "run_at", "pred_gap_pct", "call", "prob_up", "typical_error",
           "top_factors", "missing", "target_date", "actual_open", "actual_gap_pct",
           "actual_call", "call_correct", "price_source"]


# ---------------- data ----------------
def fetch(ticker, period, interval):
    import yfinance as yf
    for attempt in range(4):                             # Yahoo sometimes refuses the first try
        try:
            df = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=False)
            if len(df):
                return df.dropna(subset=["Open", "Close"])
        except Exception as exc:
            print(f"  {ticker}: {type(exc).__name__}", file=sys.stderr)
        if attempt < 3:
            clock.sleep(10 * (attempt + 1))
    return pd.DataFrame()


def yahoo_daily():
    daily = fetch("^NSEI", "3y", "1d")
    if not len(daily):
        return pd.DataFrame(columns=["Open", "Close"], dtype=float)
    daily = daily[["Open", "Close"]].copy()
    daily.index = [d.date() for d in daily.index]
    return daily[~daily.index.duplicated(keep="last")].sort_index()


async def nse_call(url, tool, args):
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client
    async with streamablehttp_client(url) as (reader, writer, _):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            result = await session.call_tool(tool, args)
            if result.isError:
                raise RuntimeError("NSE returned an error")
            return json.loads(result.content[0].text)


def nse_prices():
    """Official Nifty open/close by date from NSE's MCP service. Empty if NSE is unavailable."""
    def ask(url, tool, args):
        for attempt in range(2):
            try:
                return asyncio.run(asyncio.wait_for(nse_call(url, tool, args), 45))
            except (Exception, BaseExceptionGroup) as exc:
                print(f"  NSE {tool}: {type(exc).__name__}", file=sys.stderr)
                if attempt == 0:
                    clock.sleep(5)
        return {}

    prices = {}
    past = ask("https://mcp.nseindia.in/bhavcopy/cm/mcp", "get_index_history",
               {"indexName": "NIFTY 50", "months": 3, "endDate": "today"})
    for r in past.get("data", []):
        if r.get("open") and r.get("close"):
            prices[datetime.strptime(r["date"], "%Y-%m-%d").date()] = (r["open"], r["close"])
    live = ask("https://mcp.nseindia.in/cmmkt/mcp", "cm_get_index_quote", {"indexName": "NIFTY 50"})
    quote = live.get("index", {})
    if quote.get("open") and live.get("nseTimestamp"):
        day = datetime.strptime(live["nseTimestamp"][:11], "%d-%b-%Y").date()
        prices.setdefault(day, (quote["open"], quote["last"]))   # today: the close is not final yet
    return pd.DataFrame.from_dict(prices, orient="index", columns=["Open", "Close"], dtype=float).sort_index()


def load_data():
    """Return (hourly closes per name, indexed by bar END in IST; daily Nifty open/close)."""
    hourly = {}
    for name, ticker in TICKERS.items():
        try:
            df = fetch(ticker, "2y", "60m")
            if len(df):
                s = df["Close"].copy()
                s.index = s.index.tz_convert(IST) + pd.Timedelta(hours=1)
                hourly[name] = s[~s.index.duplicated(keep="last")].sort_index()
                continue
        except Exception as exc:
            print(f"  {name}: {exc}", file=sys.stderr)
        print(f"  warning: no data for {name} ({ticker})", file=sys.stderr)
    daily = yahoo_daily()
    if "nifty" not in hourly or not len(daily):
        sys.exit("Could not download Nifty data. Check the connection or try again shortly.")
    return hourly, daily


def at(day, t):
    return datetime.combine(day, t, tzinfo=IST)


def price_at(series, when, max_age_days=5):
    """Last bar that had fully finished by `when`, so no future data can leak in."""
    if series is None:
        return math.nan
    i = series.index.searchsorted(pd.Timestamp(when), side="right") - 1
    if i < 0 or pd.Timestamp(when) - series.index[i] > pd.Timedelta(days=max_age_days):
        return math.nan
    return float(series.iloc[i])


def change(series, start, end):
    a, b = price_at(series, start), price_at(series, end)
    return (b / a - 1) * 100 if a and not math.isnan(a) and not math.isnan(b) else math.nan


def make_features(hourly, slot, prev_day, base_day, cutoff):
    """prev_day: session before base_day. base_day: session whose close the gap starts from."""
    n = hourly.get("nifty")
    f = {}
    if slot == "evening":
        f["nifty_day"] = change(n, at(prev_day, time(17)), cutoff)
        f["nifty_last_hour"] = change(n, cutoff - timedelta(hours=1), cutoff)
        start = at(prev_day, SLOT_TIME["evening"])     # last 24 market hours
    else:
        f["nifty_day"] = change(n, at(prev_day, time(17)), at(base_day, time(17)))
        start = at(base_day, time(15, 30))             # everything since India's close
    for name in FEATURES[slot]:
        if name not in f:
            f[name] = change(hourly.get(name), start, cutoff)
    return [f[k] for k in FEATURES[slot]]


def training_set(hourly, daily, slot):
    days = list(daily.index)
    first = hourly["nifty"].index[0].date()
    X, y, used = [], [], []
    for i in range(1, len(days) - 1):
        prev_day, base, target = days[i - 1], days[i], days[i + 1]
        if prev_day <= first:
            continue
        cutoff = at(base if slot == "evening" else target, SLOT_TIME[slot])
        X.append(make_features(hourly, slot, prev_day, base, cutoff))
        y.append((daily["Open"].iloc[i + 1] / daily["Close"].iloc[i] - 1) * 100)
        used.append(target)
    return np.array(X, float), np.array(y, float), used


# ---------------- model ----------------
class Ridge:
    def fit(self, X, y):
        self.ok = np.isfinite(X).mean(axis=0) > 0.5     # drop factors with little history
        with np.errstate(all="ignore"):
            self.mu = np.where(self.ok, np.nanmean(np.where(self.ok, X, 0), axis=0), 0)
            sd = np.where(self.ok, np.nanstd(np.where(self.ok, X, 0), axis=0), 1)
        self.sd = np.where(sd > 1e-9, sd, 1)
        Z = self.scale(X)
        self.b0 = y.mean()
        self.b = np.linalg.solve(Z.T @ Z + RIDGE * np.eye(Z.shape[1]), Z.T @ (y - self.b0))
        self.resid = y - self.predict(X)
        return self

    def scale(self, X):
        Z = (np.atleast_2d(X) - self.mu) / self.sd
        Z = np.where(np.isfinite(Z) & self.ok, Z, 0)    # missing = treated as average
        return np.clip(Z, -4, 4)

    def predict(self, X):
        return self.b0 + self.scale(X) @ self.b


def call(gap):
    return "GAP UP" if gap > FLAT_BAND else "GAP DOWN" if gap < -FLAT_BAND else "FLAT"


def summary(pred, actual):
    pred, actual = np.asarray(pred, float), np.asarray(actual, float)
    pc, ac = [call(p) for p in pred], [call(a) for a in actual]
    common = max(set(ac), key=ac.count)
    big = [i for i, c in enumerate(pc) if c != "FLAT"]
    out = [
        f"  sessions                       {len(pred)}",
        f"  UP/FLAT/DOWN call correct      {np.mean([p == a for p, a in zip(pc, ac)]):.0%}"
        f"   (always saying {common}: {np.mean([a == common for a in ac]):.0%})",
        f"  average miss                   {np.abs(pred - actual).mean():.2f}%"
        f"   (always guessing no gap: {np.abs(actual).mean():.2f}%)",
    ]
    if big:
        right = np.mean([np.sign(pred[i]) == np.sign(actual[i]) for i in big])
        out.append(f"  direction right on gap calls   {right:.0%}   ({len(big)} calls)")
    return "\n".join(out)


# ---------------- commands ----------------
def cmd_backtest(hourly, daily):
    for slot in SLOT_TIME:
        X, y, days = training_set(hourly, daily, slot)
        if len(y) < MIN_TRAIN + 20:
            print(f"{slot}: only {len(y)} sessions, not enough to test")
            continue
        pred = np.full(len(y), np.nan)
        for s in range(MIN_TRAIN, len(y), 10):          # train only on the past
            m = Ridge().fit(X[:s], y[:s])
            pred[s:s + 10] = m.predict(X[s:s + 10])
        print(f"\n{slot.upper()} model, {days[MIN_TRAIN]} to {days[-1]}")
        print(summary(pred[MIN_TRAIN:], y[MIN_TRAIN:]))
        m = Ridge().fit(X, y)
        print("  strongest factors (gap % for a typical one-day move):")
        for i in np.argsort(-np.abs(m.b))[:6]:
            print(f"    {FEATURES[slot][i]:<16}{m.b[i]:+.3f}")


def cmd_replay(hourly, daily, sessions=5):
    """Show what each model would have said, trained only on days before each target."""
    print("REPLAY: worked out afterwards from history, not live predictions")
    for slot in SLOT_TIME:
        X, y, days = training_set(hourly, daily, slot)
        print(f"\n{slot.upper()} model")
        for i in range(max(MIN_TRAIN, len(y) - sessions), len(y)):
            m = Ridge().fit(X[:i], y[:i])
            gap = float(m.predict(X[i])[0])
            prev = float(daily["Close"].iloc[list(daily.index).index(days[i]) - 1])
            print(f"{days[i]:%a %d %b} | prev close {prev:.2f} | said {call(gap)} {gap:+.2f}%"
                  f" | P(up) {np.mean(gap + m.resid > 0):.0%}"
                  f" | opened {daily.loc[days[i], 'Open']:.2f} {call(y[i])} {y[i]:+.2f}%"
                  f" | {'correct' if call(gap) == call(y[i]) else 'wrong'}")
            print("    " + ", ".join(f"{n} {v:+.2f}%" for n, v in zip(FEATURES[slot], X[i])))
            effect = m.scale(X[i])[0] * m.b
            print("    effect: " + ", ".join(f"{FEATURES[slot][k]} {effect[k]:+.2f}"
                                              for k in np.argsort(-np.abs(effect))[:4]))


def read_log():
    if LOG.exists():
        return pd.read_csv(LOG, dtype=object)
    return pd.DataFrame(columns=COLUMNS, dtype=object)


def write_log(df):
    tmp = LOG.with_suffix(".tmp")
    df[COLUMNS].to_csv(tmp, index=False)
    tmp.replace(LOG)


PREFIX = ""


def links():
    repo = os.getenv("GITHUB_REPOSITORY")                # set by GitHub on every run
    if not repo:
        return ""
    base = f"https://github.com/{repo}"
    return (f'\n\n\U0001F4DC <a href="{base}/blob/main/predictions.csv">History</a>'
            f'  |  \U0001F4C8 <a href="{base}/blob/main/RESULTS.md">Accuracy</a>'
            f'  |  \u2699\uFE0F <a href="{base}/actions">Runs</a>')


def notify(text):
    """text is Telegram HTML; the run log gets the same message without the tags."""
    text = PREFIX + text + links()
    print(html.unescape(re.sub(r"<[^>]+>", "", text)) + "\n")
    token, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if token and chat:
        body = urllib.parse.urlencode({"chat_id": chat, "text": text, "parse_mode": "HTML",
                                       "link_preview_options": '{"is_disabled": true}'}).encode()
        try:
            urllib.request.urlopen(f"https://api.telegram.org/bot{token}/sendMessage", body, timeout=20)
            return True
        except Exception as exc:                         # never print the token
            print(f"Telegram message failed: {type(exc).__name__}", file=sys.stderr)
    return False


def pct(v):
    v = round(float(v), 2)
    return f"{v:+.2f}%" if v else "0.00%"


def prediction_message(slot, day, gap, prob_up, err, ref, factors, missing):
    c = call(gap)
    when = f"{day:%a %d %b}" if slot == "morning" else "next session"
    bar = "\u25B0" * round(prob_up * 10) + "\u25B1" * (10 - round(prob_up * 10))
    pts = round(ref * gap / 100)
    pts = f"{pts:+,d} pts" if pts else "0 pts"
    if slot == "morning":
        level = [f"\U0001F3AF Expected open: <b>{ref * (1 + gap / 100):,.0f}</b> ({pts})",
                 f"\U0001F4CD Previous close: {ref:,.0f}"]
    else:                                # today's close isn't known yet, so give no exact level
        level = [f"\U0001F3AF Expected gap: <b>{pts}</b> from today's close",
                 f"\U0001F4CD Nifty at 3:15 PM: {ref:,.0f}"]
    lines = [f"{ICON[c]} <b>{c}  {pct(gap)}</b>",
             f"Nifty open, {when} \u00B7 {SLOT_LABEL[slot]} prediction", "",
             *level,
             f"\U0001F4CF Usual error: \u00B1{err:.2f}% (\u00B1{ref * err / 100:,.0f} pts)", "",
             f"Chance of a higher open: <b>{prob_up:.0%}</b>", bar]
    if c != "FLAT" and abs(gap) < err:
        lines += ["", "\u26A0\uFE0F Weak signal: the gap is smaller than the usual error"]
    lines += ["", "<b>What is driving it</b>"]
    shown = [(n, x, e) for n, x, e in factors if abs(e) >= 0.005]
    for n, x, e in shown:
        lines.append(f"{chr(0x1F53C) if e > 0 else chr(0x1F53D)} {html.escape(LABELS[n])} {pct(x)}"
                     f" \u2192 {'adds' if e > 0 else 'cuts'} {abs(e):.2f}%")
    if not shown:
        lines.append("No strong driver")
    if missing:
        lines += ["", "\u26A0\uFE0F Missing data: " + html.escape(", ".join(LABELS[n] for n in missing))]
    return "\n".join(lines)


def result_message(log, rows):
    lines = []
    for target, g in log.loc[rows].groupby("target_date"):
        first, day = g.iloc[0], datetime.strptime(target, "%Y-%m-%d")
        lines += [f"\U0001F4CA <b>Result, {day:%a %d %b}</b>",
                  f"Nifty opened <b>{float(first['actual_open']):,.0f}</b>  {ICON[first['actual_call']]} "
                  f"{first['actual_call']} {pct(first['actual_gap_pct'])}", ""]
        for _, r in g.iterrows():
            mark = "\u2705" if r["call_correct"] == "yes" else "\u274C"
            lines.append(f"{mark} {SLOT_LABEL[r['slot']]} said {r['call']} {pct(r['pred_gap_pct'])}")
        lines += ["", f"<i>Price source: {'NSE official' if first['price_source'] == 'NSE' else 'Yahoo (backup)'}</i>", ""]
    lines.append("<b>Score so far</b>")
    for slot, g in log[log["call_correct"].isin(["yes", "no"])].groupby("slot"):
        ok = (g["call_correct"] == "yes").sum()
        lines.append(f"{SLOT_LABEL[slot]}: {ok} of {len(g)} correct ({ok / len(g):.0%})")
    return "\n".join(lines)


def cmd_telegram():
    if not (os.getenv("TELEGRAM_TOKEN") and os.getenv("TELEGRAM_CHAT_ID")):
        sys.exit("Add both secrets first: TELEGRAM_TOKEN and TELEGRAM_CHAT_ID.")
    if not notify("Nifty gap tracker: Telegram is connected."):
        sys.exit("Telegram refused the message. Check both secrets, and press Start in your bot's chat.")


def cmd_predict(hourly, daily, slot, now):
    cutoff = at(now.date(), SLOT_TIME[slot])
    if now < cutoff:
        sys.exit(f"Too early: the {slot} prediction runs from {SLOT_TIME[slot]:%H:%M} IST.")
    sessions = sorted(set(hourly["nifty"].index.date))
    past = [d for d in sessions if d < now.date()]
    if slot == "evening":
        if now.date() not in sessions:
            return print("No Nifty data for today (holiday or weekend), so no prediction.")
        prev_day, base = past[-1], now.date()
    else:
        if now.weekday() >= 5:
            return print("Weekend, so no prediction.")
        prev_day, base = past[-2], past[-1]

    X, y, used = training_set(hourly, daily, slot)
    if slot == "morning":                                # a late run must not learn from today's open
        keep = np.array([d < now.date() for d in used], bool)
        X, y = X[keep], y[keep]
    if len(y) < MIN_TRAIN:
        sys.exit(f"Only {len(y)} training sessions; {MIN_TRAIN} needed.")
    m = Ridge().fit(X, y)
    x = np.array(make_features(hourly, slot, prev_day, base, cutoff), float)
    names = FEATURES[slot]
    missing = [n for n, v in zip(names, x) if not np.isfinite(v)]
    if len(missing) > len(names) / 2:
        sys.exit(f"Too much data missing, so no prediction: {', '.join(missing)}")
    gap = float(m.predict(x)[0])
    prob_up = float(np.mean(gap + m.resid > 0))
    err = float(np.abs(m.resid).mean())
    effect = m.scale(x)[0] * m.b
    top = [i for i in np.argsort(-np.abs(effect)) if np.isfinite(x[i])][:4]
    factors = "; ".join(f"{names[i]} {x[i]:+.2f}% -> {effect[i]:+.2f}%" for i in top)

    log = read_log()
    same = (log["slot"] == slot) & (log["base_date"] == str(base))
    row = dict.fromkeys(COLUMNS, "")
    row.update(slot=slot, base_date=str(base), run_at=now.strftime("%Y-%m-%d %H:%M"),
               pred_gap_pct=f"{gap:.3f}", call=call(gap), prob_up=f"{prob_up:.2f}",
               typical_error=f"{err:.3f}", top_factors=factors, missing=", ".join(missing))
    write_log(pd.concat([log[~same], pd.DataFrame([row], dtype=object)], ignore_index=True))

    ref = price_at(hourly["nifty"], cutoff)
    if slot == "morning" and base in daily.index:
        ref = float(daily.loc[base, "Close"])
    notify(prediction_message(slot, now, gap, prob_up, err, ref,
                              [(names[i], x[i], effect[i]) for i in top], missing))


def cmd_score(yahoo, nse):
    """Official NSE prices win; Yahoo fills any date NSE does not have."""
    daily = pd.concat([nse, yahoo[~yahoo.index.isin(nse.index)]]).sort_index()
    if daily.empty:
        sys.exit("Neither NSE nor Yahoo returned Nifty prices, so nothing was scored.")
    log, days, done = read_log(), list(daily.index), []
    for i, r in log.iterrows():
        if pd.notna(r["actual_gap_pct"]) and r["actual_gap_pct"] != "":
            continue
        base = datetime.strptime(r["base_date"], "%Y-%m-%d").date()
        if base not in daily.index or days[-1] <= base:
            continue
        target = days[days.index(base) + 1]
        opened = float(daily.loc[target, "Open"])
        gap = (opened / float(daily.loc[base, "Close"]) - 1) * 100
        hit = call(gap) == r["call"]
        vals = dict(target_date=str(target), actual_open=f"{opened:.2f}",
                    actual_gap_pct=f"{gap:.3f}", actual_call=call(gap),
                    call_correct="yes" if hit else "no",
                    price_source="NSE" if base in nse.index and target in nse.index else "Yahoo")
        for k, v in vals.items():
            log.at[i, k] = v
        done.append(i)
    if done:
        write_log(log)
        notify(result_message(log, done))
    else:
        print("Nothing new to score.")


def cmd_sample(hourly, daily):
    """Send the three daily messages for the last session, without touching the real log."""
    global LOG, PREFIX
    import tempfile
    real_log, days = LOG, list(daily.index)
    PREFIX = "\U0001F9EA <i>SAMPLE from past data</i>\n\n"
    with tempfile.TemporaryDirectory() as folder:
        LOG = Path(folder) / "sample.csv"
        for slot, day in (("evening", days[-2]), ("morning", days[-1])):
            now = at(day, SLOT_TIME[slot])
            seen = {k: s[s.index <= pd.Timestamp(now)] for k, s in hourly.items()}
            last = day if slot == "evening" else days[-2]
            cmd_predict(seen, daily[[d <= last for d in days]], slot, now)
        cmd_score(daily, nse_prices())
    LOG, PREFIX = real_log, ""


def cmd_report():
    log = read_log()
    log = log[log["actual_gap_pct"].notna() & (log["actual_gap_pct"] != "")]
    if log.empty:
        sys.exit("No scored predictions yet.")
    for slot, g in log.groupby("slot"):
        print(f"\n{slot.upper()} predictions, {g['target_date'].min()} to {g['target_date'].max()}")
        print(summary(g["pred_gap_pct"].astype(float), g["actual_gap_pct"].astype(float)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["backtest", "replay", "predict", "score", "report", "telegram-test", "sample"])
    p.add_argument("slot", nargs="?", choices=list(SLOT_TIME))
    p.add_argument("--wait", action="store_true", help="if started early, wait for the slot time")
    a = p.parse_args()
    if a.command == "predict" and not a.slot:
        p.error("predict needs: evening or morning")
    if a.command == "telegram-test":
        return cmd_telegram()
    if a.command == "report":
        return cmd_report()
    if a.command == "predict" and a.wait:
        gap = (at(datetime.now(IST).date(), SLOT_TIME[a.slot]) - datetime.now(IST)).total_seconds()
        if 0 < gap <= 3600:
            print(f"Waiting {gap / 60:.0f} minutes for {SLOT_TIME[a.slot]:%H:%M} IST", flush=True)
            clock.sleep(gap + 5)
    if a.command == "score":
        return cmd_score(yahoo_daily(), nse_prices())
    hourly, daily = load_data()
    if a.command == "backtest":
        cmd_backtest(hourly, daily)
    elif a.command == "replay":
        cmd_replay(hourly, daily)
    elif a.command == "sample":
        cmd_sample(hourly, daily)
    else:
        cmd_predict(hourly, daily, a.slot, datetime.now(IST))


if __name__ == "__main__":
    main()
