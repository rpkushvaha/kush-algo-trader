import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import json, zlib, base64, io
import kush_calc as kc
if not hasattr(kc, "pit_spans"):
    # Streamlit Cloud keeps an old copy of kush_calc in memory after an update: load the new file
    import importlib
    kc = importlib.reload(kc)

try:
    import yfinance as yf
    YF_AVAILABLE = True
except ImportError:
    YF_AVAILABLE = False

IST = ZoneInfo("Asia/Kolkata")
APP_VERSION = "2.2"
APP_DATE = "11 Dec 2026"

# Nifty 50 list as understood in Nov 2026. Verify against niftyindices.com and edit in the sidebar if needed.
DEFAULT_SYMBOLS = (
    "ADANIENT, ADANIPORTS, APOLLOHOSP, ASIANPAINT, AXISBANK, BAJAJ-AUTO, BAJFINANCE, BAJAJFINSV, "
    "BEL, BHARTIARTL, BSE, CIPLA, COALINDIA, DRREDDY, EICHERMOT, ETERNAL, GRASIM, HCLTECH, HDFCBANK, "
    "HDFCLIFE, HINDALCO, HINDUNILVR, ICICIBANK, INDIGO, INFY, ITC, JIOFIN, JSWSTEEL, KOTAKBANK, LT, "
    "M&M, MARUTI, MAXHEALTH, NESTLEIND, NTPC, ONGC, POWERGRID, RELIANCE, SBILIFE, SBIN, SHRIRAMFIN, "
    "SUNPHARMA, TATACONSUM, TATASTEEL, TCS, TECHM, TITAN, TMPV, TRENT, ULTRACEMCO"
)

# Nifty Next 50 after NSE's review effective 30 Sep 2026 (in: Hitachi Energy, Polycab, Vedanta Aluminium,
# Vodafone Idea, Wipro; out: Indian Hotels, Lodha, REC, Shree Cement, United Spirits). NSE changes it every Mar and Sep.
# Added to the Nifty 50 list to make the Nifty 100 that strategy C+ uses.
NEXT50 = (
    "ABB, ADANIENSOL, ADANIGREEN, ADANIPOWER, AMBUJACEM, BAJAJHLDNG, BANKBARODA, BOSCHLTD, BPCL, BRITANNIA, "
    "CANBK, CGPOWER, CHOLAFIN, CUMMINSIND, DIVISLAB, DLF, DMART, ENRIN, GAIL, GODREJCP, HAL, HDFCAMC, HINDZINC, "
    "HYUNDAI, IDEA, IOC, IRFC, JINDALSTEL, LTM, MAZDOCK, MOTHERSON, MUTHOOTFIN, PFC, PIDILITIND, PNB, "
    "POLYCAB, POWERINDIA, SIEMENS, SOLARINDS, TATACAP, TATAPOWER, TMCV, TORNTPHARM, TVSMOTOR, UNIONBANK, "
    "VAML, VBL, VEDL, WIPRO, ZYDUSLIFE"
)
LISTS_DATE = datetime(2026, 9, 30).date()   # when the Nifty 50 / Next 50 lists above were last checked

# NSE weekday trading holidays (equity). Add next year's list in Settings when NSE publishes it.
DEFAULT_HOLIDAYS = (
    "2026-01-15, 2026-01-26, 2026-03-03, 2026-03-26, 2026-03-31, 2026-04-03, 2026-04-14, 2026-05-01, "
    "2026-05-28, 2026-06-26, 2026-09-14, 2026-10-02, 2026-10-20, 2026-11-10, 2026-11-24, 2026-12-25"
)

# ============================== ENGINE START ==============================

def parse_symbols(text):
    out = []
    for s in text.replace("\n", ",").split(","):
        s = s.strip().upper().replace(" ", "")
        if s and s not in out:
            out.append(s)
    return out


def to_yf(sym):
    if sym.startswith("^") or sym.endswith((".NS", ".BO")):
        return sym
    return sym + ".NS"


def short_name(yf_sym):
    return yf_sym.replace(".NS", "").replace(".BO", "")


def clean_frame(frame):
    frame = frame[["Open", "High", "Low", "Close"]].copy()
    idx = pd.to_datetime(frame.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)
    frame.index = idx.normalize()
    frame = frame.apply(pd.to_numeric, errors="coerce").dropna()
    frame = frame[(frame > 0).all(axis=1)]
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    return frame


def fix_glitches(f):
    """Yahoo's old NSE data has bad ticks: one-day spikes, wrong opens and splits/bonuses not adjusted.
    Nifty stocks almost never move more than ~45% in one day, so such moves are treated as data errors."""
    f = f.copy()
    n0 = len(f)
    before = f["Close"].copy()
    for _ in range(3):
        c = f["Close"]
        r1, r2 = c / c.shift(1), c.shift(-1) / c
        spike = ((r1 > 1.8) & (r2 < 0.6)) | ((r1 < 0.55) & (r2 > 1.7))   # jumps and comes straight back
        if not spike.any():
            break
        f = f[~spike]
    # a jump that stays = split/bonus not adjusted: scale all earlier prices
    c = f["Close"]
    r = (c / c.shift(1)).to_numpy()
    for i in np.where((r < 0.55) | (r > 1.8))[0][::-1]:
        f.iloc[:i, :4] = f.iloc[:i, :4].to_numpy() * r[i]
    # open/high/low far away from the closes around them = bad tick: pull back into range
    prev = f["Close"].shift(1).fillna(f["Close"])
    lo, hi = np.minimum(prev, f["Close"]), np.maximum(prev, f["Close"])
    f["Open"] = f["Open"].where((f["Open"] > lo * 0.7) & (f["Open"] < hi * 1.3), prev)
    f["High"] = np.maximum(f["High"].where(f["High"] < hi * 1.3, hi), f[["Open", "Close"]].max(axis=1))
    f["Low"] = np.minimum(f["Low"].where(f["Low"] > lo * 0.7, lo), f[["Open", "Close"]].min(axis=1))
    f.attrs["fixed"] = (len(f) < n0) or not np.allclose(f["Close"].to_numpy(), before.reindex(f.index).to_numpy())
    return f


def add_indicators(df, breakout_days):
    d = df.copy()
    d["EMA20"] = d["Close"].ewm(span=20, adjust=False).mean()
    d["EMA50"] = d["Close"].ewm(span=50, adjust=False).mean()
    d["SMA200"] = d["Close"].rolling(200).mean()
    prev_close = d["Close"].shift(1)
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - prev_close).abs(), (d["Low"] - prev_close).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    d["HH"] = d["High"].rolling(int(breakout_days)).max().shift(1)
    d["MOM63"] = d["Close"] / d["Close"].shift(63) - 1
    d["MOM126"] = d["Close"] / d["Close"].shift(126) - 1
    d["Above200"] = d["Close"] > d["SMA200"]
    d["Trend_OK"] = (d["Close"] > d["SMA200"]) & (d["EMA20"] > d["EMA50"])
    d["Breakout"] = d["Close"] > d["HH"]
    d["Entry"] = d["Trend_OK"] & d["Breakout"] & d["ATR"].notna()
    d["Exit"] = d["Close"] < d["EMA50"]
    return d


def market_filter(nifty_df, days=200):
    """True when the index closes above its `days`-day simple moving average (decided at the close)."""
    sma = nifty_df["Close"].rolling(days).mean()
    return nifty_df["Close"] > sma


def run_backtest(data, market_ok, capital, risk, max_pos, daily_limit, atr_mult, rr, cost_side, warmup=200,
                 exit_mode="target", trail_mult=3.0):
    """Daily portfolio simulation for the breakout strategy.
    Signals are read at the close; entries/trend-exits happen at the next day's open.
    exit_mode="target": fixed stop-loss + fixed target.
    exit_mode="trail": no target; the stop rises behind the highest close (trail_mult x ATR at entry).
    Stop-loss and target are checked with each day's High/Low (stop assumed first if both are touched)."""
    if not data:
        return None
    dates = pd.DatetimeIndex(sorted(set().union(*[set(d.index) for d in data.values()])))
    n = len(dates)
    if n < warmup + 20:
        return None
    A = {}
    for s, d in data.items():
        A[s] = {c: d[c].reindex(dates).to_numpy(dtype=float) for c in ["Open", "High", "Low", "Close", "ATR", "MOM63"]}
        A[s]["Entry"] = d["Entry"].astype(float).reindex(dates).fillna(0).to_numpy() > 0.5
        A[s]["Exit"] = d["Exit"].astype(float).reindex(dates).fillna(0).to_numpy() > 0.5
    if market_ok is not None:
        mk = market_ok.astype(float).reindex(dates).ffill().fillna(0).to_numpy() > 0.5
    else:
        mk = np.ones(n, dtype=bool)

    positions, pending_entries, pending_exits, last_close, trades = {}, {}, set(), {}, []
    state = {"cash": float(capital), "day_pnl": 0.0}
    per_trade_cap = float(capital) / max_pos
    eq_vals, blocked_days = [], 0

    def close_pos(s, day, raw_px, reason):
        pos = positions.pop(s)
        exit_px = raw_px * (1 - cost_side)
        proceeds = pos["qty"] * exit_px
        state["cash"] += proceeds
        pnl = proceeds - pos["qty"] * pos["entry"]
        state["day_pnl"] += pnl
        trades.append({
            "Symbol": short_name(s), "Entry date": pos["entry_date"].date(), "Entry ₹": round(pos["entry"], 2),
            "Exit date": day.date(), "Exit ₹": round(exit_px, 2), "Qty": pos["qty"], "Exit reason": reason,
            "P/L (₹)": round(pnl, 2), "Return %": round((exit_px / pos["entry"] - 1) * 100, 2),
            "Days held": (day - pos["entry_date"]).days,
        })

    for i in range(warmup, n):
        day = dates[i]
        state["day_pnl"] = 0.0

        # 1. Trend exits at today's open (signal came yesterday)
        for s in list(pending_exits):
            if s not in positions:
                pending_exits.discard(s)
                continue
            o = A[s]["Open"][i]
            if np.isnan(o):
                continue
            close_pos(s, day, o, "Trend exit")
            pending_exits.discard(s)

        # 2. New entries at today's open (signal came yesterday)
        for s in list(pending_entries):
            atr = pending_entries.pop(s)
            o = A[s]["Open"][i]
            if np.isnan(o) or s in positions or len(positions) >= max_pos:
                continue
            dist = atr_mult * atr
            if not dist > 0:
                continue
            entry_px = o * (1 + cost_side)
            qty = min(int(risk // dist), int(per_trade_cap // entry_px), int(state["cash"] // entry_px))
            if qty < 1:
                continue
            state["cash"] -= qty * entry_px
            target = o + rr * dist if exit_mode == "target" else float("inf")
            positions[s] = {"qty": qty, "entry": entry_px, "stop": o - dist, "target": target, "entry_date": day,
                            "atr": atr, "high_close": o}

        # 3. Stop-loss / target during the day
        for s in list(positions):
            o, h, l = A[s]["Open"][i], A[s]["High"][i], A[s]["Low"][i]
            if np.isnan(l) or np.isnan(h):
                continue
            pos = positions[s]
            if np.isnan(o):
                o = A[s]["Close"][i]
            if l <= pos["stop"]:
                close_pos(s, day, min(o, pos["stop"]), "Stop-loss")
            elif h >= pos["target"]:
                close_pos(s, day, max(o, pos["target"]), "Target")

        # 4. Trend-exit signals at today's close; raise trailing stops
        for s, p in positions.items():
            if A[s]["Exit"][i]:
                pending_exits.add(s)
            if exit_mode == "trail":
                c = A[s]["Close"][i]
                if not np.isnan(c) and c > p["high_close"]:
                    p["high_close"] = c
                p["stop"] = max(p["stop"], p["high_close"] - trail_mult * p["atr"])

        # 5. Mark to market
        for s in positions:
            c = A[s]["Close"][i]
            if not np.isnan(c):
                last_close[s] = c
        equity = state["cash"] + sum(p["qty"] * last_close.get(s, p["entry"]) for s, p in positions.items())
        eq_vals.append(equity)

        # 6. New buy signals for tomorrow
        blocked = state["day_pnl"] <= -daily_limit
        if blocked:
            blocked_days += 1
        slots = max_pos - len(positions) - len(pending_entries)
        if not blocked and mk[i] and slots > 0:
            cands = []
            for s, a in A.items():
                if s in positions or s in pending_entries:
                    continue
                if a["Entry"][i] and a["ATR"][i] > 0:
                    m = a["MOM63"][i]
                    cands.append((m if not np.isnan(m) else -1e9, s, a["ATR"][i]))
            cands.sort(reverse=True)
            for _, s, atr in cands[:slots]:
                pending_entries[s] = atr

    open_pos = [{
        "Symbol": short_name(s), "Entry date": p["entry_date"].date(), "Entry ₹": round(p["entry"], 2), "Qty": p["qty"],
        "Last close ₹": round(last_close.get(s, p["entry"]), 2), "Stop-loss ₹": round(p["stop"], 2),
        "Target ₹": round(p["target"], 2) if np.isfinite(p["target"]) else None,
        "Open P/L (₹)": round(p["qty"] * (last_close.get(s, p["entry"]) - p["entry"]), 2),
    } for s, p in positions.items()]

    return {
        "equity": pd.Series(eq_vals, index=dates[warmup:]),
        "trades": pd.DataFrame(trades),
        "open": pd.DataFrame(open_pos),
        "blocked_days": blocked_days,
    }


def run_momentum(data, market_ok, capital, top_n, cost_side, warmup=200, vol_score=False, every=1, tax=False,
                 monthly_add=0, charges=False, slip=0.0005, spans=None, cover_from=None):
    """Monthly momentum rotation (strategies C and C+). Formulas are listed in Settings → How the strategies work.

    Decision at the CLOSE of the last trading day of each month, using only data up to that close:
      - eligible = close above its 200-day average AND score > 0
      - score: C = 6-month return (126 trading days); C+ (vol_score) = (6-month return + 12-month return) / 2
        divided by 1-year annualised volatility of daily returns
      - target = holdings still ranked in the top 2N, filled up to N from the top of the ranking
      - if Nifty 50 closes below its 200-day average (market_ok False): target = cash
    Execution at the NEXT trading day's OPEN (never at the signal day's price). A target that cannot be bought
    (too costly for one slot, no price) is replaced by the next ranked stock within the top 2N.
    Costs: charges=False -> flat cost_side per side (old model); charges=True -> itemised Zerodha delivery
    charges per order (kush_calc.zerodha_charges) plus `slip` slippage per side.
    Accounting: every holding keeps its purchase lots (FIFO). Gains are short-term if a lot was held 12 months
    or less. tax=True: each financial year's tax (kush_calc.fy_tax, rates by sale date, losses set off and
    carried forward) is paid from cash at the first rebalance after the year ends; at the end, tax on unpaid
    years plus tax on open positions as if sold on the last day is deducted from the final value.
    monthly_add: money added at each month-end (a deposit, never counted as profit); it buys new picks and
    tops up holdings below an equal share at the next open. Nothing is sold just to rebalance weights.
    spans (point-in-time lists, kush_calc.pit_spans): a stock can be ranked only while it was really in the
    index on that date; a holding that left the index is sold at the next rebalance, as in real life."""
    if not data:
        return None
    dates = pd.DatetimeIndex(sorted(set().union(*[set(d.index) for d in data.values()])))
    n = len(dates)
    if n < warmup + 30:
        return None
    A = {}
    for s, d in data.items():
        A[s] = {c: d[c].reindex(dates).to_numpy(dtype=float) for c in ["Open", "Close", "MOM126"]}
        A[s]["Above200"] = d["Above200"].astype(float).reindex(dates).fillna(0).to_numpy() > 0.5
        if vol_score:
            A[s]["MOM126"] = cplus_score(d).reindex(dates).to_numpy(dtype=float)
    M = {s: kc.member_mask(spans.get(short_name(s), []), dates, cover_from) for s in A} if spans is not None else None
    mk = (market_ok.astype(float).reindex(dates).ffill().fillna(0).to_numpy() > 0.5) if market_ok is not None else np.ones(n, dtype=bool)

    cash = float(capital)
    holdings, last_close, trades, eq_vals = {}, {}, [], []
    pending_target, pending_order = None, []
    sales, paid, carry = {}, set(), {"st": 0.0, "lt": 0.0}      # sales[fy] = [(date, 'ST'/'LT', gain)]
    flows = [(dates[warmup], -float(capital))]
    deposits, tax_log, selections, checks = {}, [], [], []
    tot = {"charges": 0.0, "tax": 0.0, "bought": 0.0, "sold": 0.0}

    def buy_cost(value, day):
        if charges:
            return kc.zerodha_charges("buy", value, day)["total"]
        return value * cost_side

    def sell_cost(value, day):
        if charges:
            return kc.zerodha_charges("sell", value, day)["total"]
        return value * cost_side

    def fill(o, side):
        if charges:
            return o * (1 + slip) if side == "buy" else o * (1 - slip)
        return o

    def buy(s, qty, px, day):
        nonlocal cash
        gross = qty * px
        fee = buy_cost(gross, day)
        if gross + fee > cash + 1e-6:
            return False
        cash -= gross + fee
        tot["charges"] += fee
        tot["bought"] += gross
        lot = (day, qty, (gross + fee) / qty)
        h = holdings.get(s)
        if h is None:
            holdings[s] = {"qty": qty, "lots": [lot], "entry_date": day}
        else:
            h["lots"].append(lot)
            h["qty"] += qty
        h = holdings[s]
        h["entry"] = sum(q * c for _, q, c in h["lots"]) / h["qty"]
        return True

    def sell(s, qty, i, day, reason):
        """Sell qty shares of s at day i's open, oldest lots first (FIFO). Returns cash raised."""
        nonlocal cash
        h = holdings[s]
        o = A[s]["Open"][i]
        px = fill(o, "sell")
        gross = qty * px
        fee = sell_cost(gross, day)
        cash += gross - fee
        tot["charges"] += fee
        tot["sold"] += gross
        net_px = (gross - fee) / qty
        pnl, left, cost_out, new_lots = 0.0, qty, 0.0, []
        for ld, q, c in h["lots"]:
            take = min(q, left)
            if take > 0:
                g = take * (net_px - c)
                pnl += g
                cost_out += take * c
                sales.setdefault(kc.fy_of(day), []).append((day, "LT" if (day - ld).days > 365 else "ST", g))
                left -= take
            if q - take > 0:
                new_lots.append((ld, q - take, c))
        trades.append({
            "Symbol": short_name(s), "Entry date": h["entry_date"].date(), "Entry ₹": round(cost_out / qty, 2),
            "Exit date": day.date(), "Exit ₹": round(net_px, 2), "Qty": qty, "Exit reason": reason,
            "P/L (₹)": round(pnl, 2), "Return %": round((net_px / (cost_out / qty) - 1) * 100, 2),
            "Days held": (day - h["entry_date"]).days,
        })
        if new_lots:
            h["lots"], h["qty"] = new_lots, h["qty"] - qty
            h["entry"] = sum(q * c for _, q, c in new_lots) / h["qty"]
            h["entry_date"] = new_lots[0][0]
        else:
            holdings.pop(s)
        return gross - fee

    def raise_cash(need, i, day):
        """Sell just enough shares (largest holdings first) to cover a bill such as tax."""
        for s in sorted(holdings, key=lambda x: -holdings[x]["qty"] * np.nan_to_num(A[x]["Open"][i])):
            if cash >= need:
                break
            o = A[s]["Open"][i]
            if np.isnan(o):
                continue
            per = fill(o, "sell") * 0.998
            q = min(holdings[s]["qty"], int(np.ceil((need - cash) / per)) + 1)
            if q >= 1:
                sell(s, q, i, day, "Sold to pay tax")

    def value_now(i, use_open=False):
        total = cash
        for s, h in holdings.items():
            px = A[s]["Open"][i] if use_open else A[s]["Close"][i]
            if np.isnan(px):
                px = last_close.get(s, h["entry"])
            total += h["qty"] * px
        return total

    def pay_tax(upto_fy):
        nonlocal cash
        for f in sorted(k for k in sales if k < upto_fy and k not in paid):
            t, new_carry, info = kc.fy_tax(f, sales[f], carry)
            carry.update(new_carry)
            cash -= t
            tot["tax"] += t
            paid.add(f)
            tax_log.append({"Financial year": f"{f}-{str(f + 1)[-2:]}", "Short-term taxable ₹": round(info["st_taxable"]),
                            "Long-term taxable ₹": round(info["lt_taxable"]), "Tax paid ₹": round(t)})

    for i in range(warmup, n):
        day = dates[i]
        # Execute last month-end decision at today's open
        if pending_target is not None:
            for s in list(holdings):
                if s not in pending_target:
                    if np.isnan(A[s]["Open"][i]):
                        checks.append(f"{day:%d %b %Y}: {short_name(s)} had no price, sale delayed")
                        continue
                    sell(s, holdings[s]["qty"], i, day, "Monthly rebalance" if mk[i - 1] else "Market filter (cash)")
            if tax:
                due = sum(kc.fy_tax(f, sales[f], carry)[0] for f in sorted(k for k in sales if k < kc.fy_of(day) and k not in paid))
                if due > cash:
                    raise_cash(due, i, day)
                pay_tax(kc.fy_of(day))
            slot_value = value_now(i, use_open=True) / top_n
            pad = 1.0015 if charges else 1.0 + cost_side
            # the picks first; if one is too costly for a slot, the next ranked stock (top 2N) takes its place
            for s in list(pending_target) + [x for x in pending_order if x not in pending_target]:
                if len(holdings) >= top_n:
                    break
                if s in holdings:
                    continue
                o = A[s]["Open"][i]
                if np.isnan(o):
                    continue
                px = fill(o, "buy")
                qty = int(min(slot_value, cash) // (px * pad))
                if qty >= 1:
                    buy(s, qty, px, day)
            if monthly_add:
                for s in pending_target:
                    h = holdings.get(s)
                    o = A[s]["Open"][i]
                    if h is None or np.isnan(o):
                        continue
                    px = fill(o, "buy")
                    extra = int(min(slot_value - h["qty"] * o, cash) // (px * pad))
                    if extra >= 1:
                        buy(s, extra, px, day)
            if cash < -1.0:
                checks.append(f"{day:%d %b %Y}: cash went negative (₹{cash:,.0f}) - accounting error")
            pending_target, pending_order = None, []   # a rebalance's list is never carried into a later one

        for s in holdings:
            c = A[s]["Close"][i]
            if not np.isnan(c):
                last_close[s] = c
        eq_vals.append(value_now(i))

        # Month-end decision (uses only data up to today's close)
        is_month_end = (i == n - 1) or (dates[i + 1].month != day.month)
        if is_month_end and i < n - 1:
            if monthly_add:
                cash += monthly_add
                eq_vals[-1] += monthly_add
                flows.append((day, -float(monthly_add)))
                deposits[day] = float(monthly_add)
            if not mk[i]:
                pending_target, pending_order = [], []      # market filter says cash: buy nothing
                selections.append({"Date": day.date(), "Market filter": "Cash", "Hold": ""})
            elif every > 1 and day.month % every != 0 and holdings:
                if monthly_add:
                    pending_target = list(holdings)         # only top up with the new money
            else:
                ranked = sorted(
                    [(A[s]["MOM126"][i], s) for s in A
                     if A[s]["Above200"][i] and not np.isnan(A[s]["MOM126"][i]) and A[s]["MOM126"][i] > 0
                     and (M is None or M[s][i])],
                    reverse=True)
                order = [s for _, s in ranked]
                keep = [s for s in holdings if s in order[: 2 * top_n]]
                target = list(keep)
                for s in order:
                    if len(target) >= top_n:
                        break
                    if s not in target:
                        target.append(s)
                pending_target = list(target)           # ranked order, so runs are repeatable
                pending_order = order[: 2 * top_n]
                selections.append({"Date": day.date(), "Market filter": "OK",
                                   "Hold": ", ".join(short_name(x) for x in target),
                                   "Next in line": ", ".join(short_name(x) for x in order[:2 * top_n] if x not in target)})

    final_tax = 0.0
    if tax and eq_vals:
        # unpaid years, then this year plus open positions as if sold on the last day (after selling charges)
        last_fy = kc.fy_of(dates[n - 1])
        before = tot["tax"]
        pay_tax(last_fy)
        eq_vals[-1] -= tot["tax"] - before
        end_sales = list(sales.get(last_fy, [])) if last_fy not in paid else []
        for s_, h in holdings.items():
            px = last_close.get(s_, h["entry"])
            gross = h["qty"] * px
            net_px = (gross - sell_cost(gross, dates[n - 1])) / h["qty"]
            for ld, q, c in h["lots"]:
                end_sales.append((dates[n - 1], "LT" if (dates[n - 1] - ld).days > 365 else "ST", q * (net_px - c)))
        final_tax, _, info = kc.fy_tax(last_fy, end_sales, carry)
        tot["tax"] += final_tax
        tax_log.append({"Financial year": f"{last_fy}-{str(last_fy + 1)[-2:]} (incl. selling everything at the end)",
                        "Short-term taxable ₹": round(info["st_taxable"]), "Long-term taxable ₹": round(info["lt_taxable"]),
                        "Tax paid ₹": round(final_tax)})
        eq_vals[-1] -= final_tax
    equity = pd.Series(eq_vals, index=dates[warmup:])
    open_pos = [{
        "Symbol": short_name(s), "Entry date": h["entry_date"].date(), "Entry ₹": round(h["entry"], 2), "Qty": h["qty"],
        "Last close ₹": round(last_close.get(s, h["entry"]), 2),
        "Open P/L (₹)": round(h["qty"] * (last_close.get(s, h["entry"]) - h["entry"]), 2),
    } for s, h in holdings.items()]
    # reconciliation: value = cash + holdings (minus the final tax that is only an estimate)
    recon = cash + sum(h["qty"] * last_close.get(s, h["entry"]) for s, h in holdings.items()) - final_tax
    if abs(recon - eq_vals[-1]) > 1.0:
        checks.append(f"Final value does not reconcile: ledger ₹{recon:,.0f} vs reported ₹{eq_vals[-1]:,.0f}")
    # second, independent identity: start + deposits + booked P/L + open P/L - tax = final value
    booked = sum(t["P/L (₹)"] for t in trades)
    open_pl = sum(h["qty"] * last_close.get(s, h["entry"]) - sum(q * c for _, q, c in h["lots"]) for s, h in holdings.items())
    ident = capital + sum(deposits.values()) + booked + open_pl - tot["tax"]
    if abs(ident - eq_vals[-1]) > max(5.0, 1e-6 * abs(eq_vals[-1])):
        checks.append(f"P/L does not add up: start + deposits + P/L - tax = ₹{ident:,.0f} vs value ₹{eq_vals[-1]:,.0f}")
    return {"equity": equity, "trades": pd.DataFrame(trades), "open": pd.DataFrame(open_pos), "blocked_days": 0,
            "flows": flows, "deposits": deposits, "tax_log": pd.DataFrame(tax_log), "selections": pd.DataFrame(selections),
            "checks": checks, "totals": tot, "cash": cash}


def xirr(flows):
    """Annual money-weighted return in % (kush_calc.xirr); NaN when it cannot be calculated."""
    v, _ = kc.xirr(flows)
    return float("nan") if v is None else v


def cplus_score(d):
    """C+ score: average of the 6- and 12-month return, divided by 1-year volatility (needs ~1 year of data)."""
    vol = d["Close"].pct_change().rolling(252).std() * np.sqrt(252)
    return (d["MOM126"] + (d["Close"] / d["Close"].shift(252) - 1)) / 2 / vol


def momentum_picks(data, market_ok_now, top_n):
    rows = []
    for s, d in data.items():
        last = d.iloc[-1]
        sc = cplus_score(d).iloc[-1]
        if pd.notna(sc) and pd.notna(last["MOM126"]):
            rows.append({"Symbol": short_name(s), "Score": round(float(sc), 2),
                         "6M return %": round(float(last["MOM126"]) * 100, 1),
                         "12M return %": round(float(last["Close"] / d["Close"].iloc[-253] - 1) * 100, 1) if len(d) > 252 else None,
                         "Above 200-day avg": "Yes" if bool(last["Above200"]) else "No",
                         "Close ₹": round(float(last["Close"]), 2)})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values("Score", ascending=False).reset_index(drop=True)
    eligible = (df["Above 200-day avg"] == "Yes") & (df["Score"] > 0)
    df["Rank"] = np.where(eligible, eligible.cumsum(), None)
    df["Pick"] = np.where(eligible & (df["Rank"].fillna(999).astype(int) <= top_n) & market_ok_now, "BUY / HOLD", "")
    return df[["Rank", "Symbol", "Pick", "Score", "6M return %", "12M return %", "Above 200-day avg", "Close ₹"]]


def summarize(eq, trades, capital):
    final = float(eq.iloc[-1])
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    out = {
        "final": final,
        "total": (final / capital - 1) * 100,
        "cagr": ((final / capital) ** (1 / years) - 1) * 100 if final > 0 else -100.0,
        # the last point may include the final tax-on-exit, which is not a market fall
        "max_dd": float((eq.iloc[:-1] / eq.iloc[:-1].cummax() - 1).min() * 100) if len(eq) > 2 else 0.0,
        "dd_low": (eq.iloc[:-1] / eq.iloc[:-1].cummax() - 1).idxmin() if len(eq) > 2 else eq.index[-1],
        "n": len(trades), "win_rate": 0.0, "avg_win": 0.0, "avg_loss": 0.0, "pf": 0.0,
    }
    if len(trades):
        pl = trades["P/L (₹)"]
        wins, losses = pl[pl > 0], pl[pl <= 0]
        out["win_rate"] = len(wins) / len(pl) * 100
        out["avg_win"] = wins.mean() if len(wins) else 0.0
        out["avg_loss"] = losses.mean() if len(losses) else 0.0
        gl = abs(losses.sum())
        out["pf"] = wins.sum() / gl if gl > 0 else float("inf")
    return out


def scan(data, capital, risk, max_pos, atr_mult, rr):
    rows = []
    for s, d in data.items():
        if d.empty:
            continue
        last = d.iloc[-1]
        close, atr = float(last["Close"]), float(last["ATR"]) if pd.notna(last["ATR"]) else np.nan
        dist = atr_mult * atr if atr == atr else np.nan
        qty = int(min(risk // dist, (capital / max_pos) // close)) if dist == dist and dist > 0 else 0
        if bool(last["Entry"]):
            signal = "BUY"
        elif bool(last["Trend_OK"]):
            signal = "Uptrend, wait"
        else:
            signal = "No trade"
        rows.append({
            "Symbol": short_name(s), "Signal": signal, "Candle date": d.index[-1].date(),
            "Close ₹": round(close, 2),
            "Stop-loss ₹": round(close - dist, 2) if dist == dist else None,
            "Target ₹": round(close + rr * dist, 2) if dist == dist else None,
            "Qty": qty,
            "3M momentum %": round(float(last["MOM63"]) * 100, 1) if pd.notna(last["MOM63"]) else None,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    order = {"BUY": 0, "Uptrend, wait": 1, "No trade": 2}
    df["_o"] = df["Signal"].map(order)
    df["_m"] = df["3M momentum %"].fillna(-1e9)
    return df.sort_values(["_o", "_m"], ascending=[True, False]).drop(columns=["_o", "_m"]).reset_index(drop=True)

# =============================== ENGINE END ===============================


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_many(yf_symbols, period):
    result, failed = {}, []
    raw = None
    # "2007-01-01:2018-12-31" = a fixed date range (old-data test); otherwise a yfinance period like "10y"
    when = dict(start=period.split(":")[0], end=period.split(":")[1]) if ":" in period else dict(period=period)
    try:
        raw = yf.download(list(yf_symbols), **when, interval="1d", group_by="ticker",
                          auto_adjust=True, progress=False, threads=True)
    except Exception:
        raw = None
    for s in yf_symbols:
        try:
            frame = None
            if raw is not None and not raw.empty:
                if isinstance(raw.columns, pd.MultiIndex):
                    if s in raw.columns.get_level_values(0):
                        frame = raw[s]
                elif len(yf_symbols) == 1:
                    frame = raw
            if frame is None or frame.dropna(how="all").empty:
                frame = yf.Ticker(s).history(**when, interval="1d", auto_adjust=True)
            frame = clean_frame(frame)
            if len(frame) < 60:
                failed.append(s)
                continue
            result[s] = frame
        except Exception:
            failed.append(s)
    return result, failed


# ================================== UI ==================================

st.set_page_config(page_title="Kush Algo Trader", page_icon="📈", layout="centered",
                   initial_sidebar_state="collapsed")

if not YF_AVAILABLE:
    st.error("yfinance is not installed. Add `yfinance` to requirements.txt and redeploy.")
    st.stop()

# ---------- Settings kept in session (survive page switches) ----------
DEFAULTS = {
    "capital": 50000, "risk": 500, "max_pos": 3, "daily_limit": 1000,
    "top_n": 8, "use_mf": True, "monthly_add": 0, "add_from": "",
    "breakout_days": 20, "atr_mult": 2.0, "rr": 2.0, "trail_mult": 3.0,
    "cost_pct": 0.15, "slip_pct": 0.05, "itemised": True, "use_pit": True, "symbols_text": DEFAULT_SYMBOLS, "holidays_text": DEFAULT_HOLIDAYS, "nav": "Home",
}


def _enc(obj):
    raw = json.dumps(obj, separators=(",", ":"), default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return base64.urlsafe_b64encode(zlib.compress(raw.encode("utf-8"), 9)).decode("ascii")


def _dec(text):
    return json.loads(zlib.decompress(base64.urlsafe_b64decode(text.encode("ascii"))).decode("utf-8"))


# ---------- Permanent storage: a JSON file in a private GitHub repo (set in Streamlit Secrets) ----------
def _jdefault(o):
    return o.item() if hasattr(o, "item") else str(o)


def gh_cfg():
    try:
        g = st.secrets.get("github", {})
        if g.get("token") and g.get("repo"):
            return {"token": g["token"], "repo": g["repo"], "path": g.get("path", "paper_log.json")}
    except Exception:
        pass
    return None


def _gh_req(method, cfg, body=None):
    import requests
    url = f"https://api.github.com/repos/{cfg['repo']}/contents/{cfg['path']}"
    headers = {"Authorization": f"Bearer {cfg['token']}", "Accept": "application/vnd.github+json",
               "X-GitHub-Api-Version": "2022-11-28"}
    return requests.request(method, url, headers=headers, json=body, timeout=12)


def gh_load(cfg):
    r = _gh_req("GET", cfg)
    if r.status_code == 404:
        return {}, None
    r.raise_for_status()
    j = r.json()
    return json.loads(base64.b64decode(j["content"]).decode("utf-8") or "{}"), j["sha"]


def gh_save(cfg, obj, sha):
    text = json.dumps(obj, ensure_ascii=False, indent=1, default=_jdefault)
    body = {"message": "Paper log " + datetime.now(IST).strftime("%d %b %Y %I:%M %p"),
            "content": base64.b64encode(text.encode("utf-8")).decode("ascii")}
    if sha:
        body["sha"] = sha
    r = _gh_req("PUT", cfg, body)
    if r.status_code in (409, 422):          # file changed elsewhere: take the latest version id and retry once
        _, body["sha"] = gh_load(cfg)
        if not body["sha"]:
            body.pop("sha")
        r = _gh_req("PUT", cfg, body)
    r.raise_for_status()
    return r.json()["content"]["sha"]


def _state_key(obj):
    return json.dumps(obj, sort_keys=True, default=_jdefault)


SAVE_KEYS = [k for k in DEFAULTS if k != "nav"]
if not st.session_state.get("_restored"):
    st.session_state["_restored"] = True
    saved = {}
    _cfg = gh_cfg()
    if _cfg:
        try:
            saved, _sha = gh_load(_cfg)
            st.session_state["_gh_ok"] = True
            st.session_state["_gh_sha"] = _sha
            st.session_state["_gh_saved"] = _state_key(saved) if saved else ""
        except Exception as e:
            st.session_state["_gh_ok"] = False
            st.session_state["_gh_err"] = str(e)[:200]
            saved = {}
    if not saved and st.query_params.get("s"):   # older logs kept in the web address
        try:
            saved = _dec(st.query_params.get("s", ""))
        except Exception:
            saved = {}
    try:
        for k, v in (saved.get("set") or {}).items():
            if k in SAVE_KEYS:
                st.session_state[k] = v
        if isinstance(saved.get("p"), list):
            st.session_state["paper"] = saved["p"]
    except Exception:
        pass

for _k, _v in DEFAULTS.items():
    st.session_state[_k] = st.session_state.get(_k, _v)

capital = int(st.session_state.capital)
risk = int(st.session_state.risk)
max_pos = int(st.session_state.max_pos)
daily_limit = int(st.session_state.daily_limit)
top_n = int(st.session_state.top_n)
use_mf = bool(st.session_state.use_mf)
breakout_days = int(st.session_state.breakout_days)
atr_mult = float(st.session_state.atr_mult)
rr = float(st.session_state.rr)
trail_mult = float(st.session_state.trail_mult)
cost_side = (float(st.session_state.cost_pct) + float(st.session_state.slip_pct)) / 100
slip = float(st.session_state.slip_pct) / 100
itemised = bool(st.session_state.get("itemised", True))
use_pit = bool(st.session_state.get("use_pit", True))
@st.cache_data(ttl=86400, show_spinner=False)
def fetch_index_lists():
    """Current Nifty 50 and Nifty Next 50 members from niftyindices.com (NSE's index site), checked once a day.
    NSE changes these lists every March and September; if the site cannot be reached the built-in lists are used."""
    out = {"ok": False, "n50": [], "nn50": [], "checked": datetime.now(IST).strftime("%d %b %Y, %I:%M %p")}
    try:
        import requests
        headers = {"User-Agent": "Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 (KHTML, like Gecko) "
                                 "Chrome/124.0 Mobile Safari/537.36"}
        got = {}
        for key, name in (("n50", "ind_nifty50list.csv"), ("nn50", "ind_niftynext50list.csv")):
            r = requests.get(f"https://niftyindices.com/IndexConstituent/{name}", headers=headers, timeout=6)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
            col = next(c for c in df.columns if c.strip().lower() == "symbol")
            got[key] = [str(x).strip().upper() for x in df[col].dropna() if str(x).strip()]
        if 45 <= len(got["n50"]) <= 55 and 45 <= len(got["nn50"]) <= 55:
            out.update(ok=True, **got)
    except Exception:
        pass
    return out


index_lists = fetch_index_lists()
# Nifty 50: NSE's live list, unless you typed your own list in Settings
if index_lists["ok"] and st.session_state.symbols_text == DEFAULT_SYMBOLS:
    symbols = index_lists["n50"]
else:
    symbols = parse_symbols(st.session_state.symbols_text)
next50 = index_lists["nn50"] if index_lists["ok"] else parse_symbols(NEXT50)
live_syms = sorted(set(symbols) | set(next50))   # Nifty 100 for strategy C+

# Point-in-time index lists (who was in Nifty 50 / Nifty 100 on each date), see data/pit/README.md
PIT_FROM, PIT_ASOF = "2000-01-01", "2026-11-30"
MOM_ETFS = ["MOM30IETF.NS", "MOMOMENTUM.NS", "MOMENTUM30.NS"]   # real Nifty200 Momentum 30 ETFs (reality check)


@st.cache_data(show_spinner=False)
def pit_table(name):
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(globals().get("__file__", "app.py"))), "data", "pit", f"{name}.csv")
    try:
        return pd.read_csv(path, dtype=str)
    except Exception:
        return None


def pit_universe(kind, start, end):
    """(symbols, spans) of the real index members between start and end, or None when switched off or missing.
    kind 'n50' = Nifty 50 (strategy C), 'n100' = Nifty 100 (C+). After the table's last date, today's NSE list."""
    if not use_pit:
        return None
    df = pit_table("NIFTY50" if kind == "n50" else "NIFTY100")
    if df is None or df.empty:
        return None
    live = (index_lists["n50"] if kind == "n50" else index_lists["n50"] + index_lists["nn50"]) if index_lists["ok"] else None
    spans = kc.pit_spans(df, live, PIT_ASOF)
    return kc.pit_symbols(spans, start, end, PIT_FROM), spans


def pit_coverage(spans, data, index, cover_from=PIT_FROM):
    """At each month-end of the test: how many real index members had Yahoo prices. Returns
    (average % covered, sorted list of members never found)."""
    ends = [d for k, d in enumerate(index[:-1]) if index[k + 1].month != d.month] or [index[-1]]
    ends = pd.DatetimeIndex(ends)
    have, total, missing = 0, 0, set()
    for sym, sp in spans.items():
        m = kc.member_mask(sp, ends, cover_from)
        if not m.any():
            continue
        df = data.get(to_yf(sym))
        for d in ends[m]:
            total += 1
            ok = df is not None and len(df) and df.index[0] <= d and not np.isnan(df["Close"].asof(d))
            have += bool(ok)
            if not ok and (df is None or not len(df)):
                missing.add(sym)
    return (round(100.0 * have / total, 1) if total else None), sorted(missing)


def data_status(bt):
    """One line on how trustworthy the stock lists of this backtest are."""
    pit = bt.get("pit")
    if not pit:
        return "UNVERIFIED - today's Nifty 50 / Nifty 100 lists used for the past (survivorship bias)"
    cov = f"{pit['coverage']}%" if pit.get("coverage") is not None else "n/a"
    if pd.Timestamp(bt["start"]) >= pd.Timestamp(PIT_FROM):
        return (f"POINT-IN-TIME - real Nifty 50 / Nifty 100 members on each date (NSE index changes 2000-2026); "
                f"price data found for {cov} of members")
    return (f"PARTLY VERIFIED - real members from Jan 2000; before that the Jan 2000 list is used; "
            f"price data found for {cov} of members")
today = datetime.now(IST).date()

if "paper" not in st.session_state:
    st.session_state.paper = []

# ---------------------------------- Look ----------------------------------
NAVY, ACC, GOOD, BAD = "#0B1F3A", "#0E9F6E", "#059669", "#DC2626"
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,500,1,0');
:root {{ --navy:{NAVY}; --acc:{ACC}; --good:{GOOD}; --bad:{BAD}; --line:#E6E9EF; --muted:#64748B; }}
html, body, .stApp, .stMarkdown, button, input, textarea, select {{ font-family:'Inter', sans-serif; }}
.stApp {{ background:#F6F7FB; }}
#MainMenu, footer {{ visibility:hidden; }}
header[data-testid="stHeader"] {{ background:#F6F7FB; }}
.block-container {{ padding-top:3.2rem; padding-bottom:4rem; max-width:760px; }}
.ms {{ font-family:'Material Symbols Rounded'; font-weight:normal; font-style:normal; line-height:1;
       letter-spacing:normal; text-transform:none; display:inline-block; white-space:nowrap;
       -webkit-font-feature-settings:'liga'; font-feature-settings:'liga'; vertical-align:middle; }}

/* Header */
.kt-hero {{ display:flex; align-items:center; gap:12px; padding:16px 16px; border-radius:18px;
           background:linear-gradient(135deg, #0B1F3A 0%, #15325C 100%); color:#fff; margin-bottom:12px;
           box-shadow:0 6px 18px rgba(11,31,58,.18); }}
.kt-logo {{ width:42px; height:42px; border-radius:12px; background:var(--acc); display:flex; align-items:center;
           justify-content:center; font-weight:800; font-size:20px; color:#fff; flex:none; }}
.kt-title {{ font-size:18px; font-weight:700; letter-spacing:.2px; }}
.kt-sub {{ font-size:12.5px; color:#B8C4D6; margin-top:1px; }}
.kt-badge {{ margin-left:auto; font-size:11px; font-weight:700; letter-spacing:.8px; color:#0B1F3A;
            background:#D1FAE5; padding:4px 9px; border-radius:999px; }}

/* Navigation: 2 rows of 3 buttons; columns stay side by side on phones */
.st-key-navbox {{ background:#ECEFF4; border-radius:14px; padding:5px; gap:5px !important; }}
.st-key-navbox [data-testid="stHorizontalBlock"] {{ flex-wrap:nowrap !important; gap:5px !important; }}
.st-key-navbox [data-testid="stColumn"], .st-key-navbox [data-testid="column"] {{
    min-width:0 !important; width:auto !important; flex:1 1 0 !important; }}
.st-key-navbox button {{ width:100%; min-height:42px; padding:4px 2px !important; border-radius:10px !important;
    background:transparent !important; border:1.5px solid transparent !important; color:#475569 !important;
    box-shadow:none !important; }}
.st-key-navbox button p {{ font-size:13px !important; font-weight:500; white-space:nowrap; }}
.st-key-navbox button[kind="primary"], .st-key-navbox button[data-testid="stBaseButton-primary"] {{
    background:#fff !important; border-color:var(--acc) !important; color:var(--acc) !important;
    box-shadow:0 1px 3px rgba(15,23,42,.08) !important; }}
.st-key-navbox button[kind="primary"] p, .st-key-navbox button[data-testid="stBaseButton-primary"] p {{
    font-weight:700; color:var(--acc) !important; }}

/* Chart timeframe buttons: two full-width rows of real buttons */
.st-key-tfbox {{ gap:7px !important; }}
.st-key-tfbox [data-testid="stHorizontalBlock"] {{ flex-wrap:nowrap !important; gap:7px !important; }}
.st-key-tfbox [data-testid="stColumn"], .st-key-tfbox [data-testid="column"] {{
    min-width:0 !important; width:auto !important; flex:1 1 0 !important; }}
.st-key-tfbox button {{ width:100%; min-height:42px; padding:4px 2px !important; border-radius:10px !important;
    background:#fff !important; border:1.5px solid #CBD5E1 !important; color:#334155 !important;
    box-shadow:0 1px 2px rgba(15,23,42,.06) !important; }}
.st-key-tfbox button p {{ font-size:14px !important; font-weight:600; white-space:nowrap; }}
.st-key-tfbox button[kind="primary"], .st-key-tfbox button[data-testid="stBaseButton-primary"] {{
    background:var(--acc) !important; border-color:var(--acc) !important; }}
.st-key-tfbox button[kind="primary"] p, .st-key-tfbox button[data-testid="stBaseButton-primary"] p {{
    color:#fff !important; font-weight:700; }}

/* Tiles */
.kt-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:10px; margin:4px 0 14px; }}
.kt-tile {{ background:#fff; border:1px solid var(--line); border-radius:16px; padding:12px 14px; }}
.kt-lab {{ font-size:12.5px; color:var(--muted); display:flex; gap:6px; align-items:center; }}
.kt-lab .ms {{ color:var(--acc); font-size:19px; }}
.kt-val {{ font-size:20px; font-weight:700; color:#0F172A; margin-top:6px; }}
.kt-val.good {{ color:var(--good); }} .kt-val.bad {{ color:var(--bad); }}
.kt-subt {{ font-size:12px; color:#94A3B8; margin-top:2px; }}

/* Section title */
.kt-sec {{ display:flex; align-items:center; gap:8px; font-size:16px; font-weight:700; color:#0F172A; margin:18px 0 8px; }}
.kt-sec .ms {{ color:var(--acc); font-size:22px; }}

/* Buy / sell boxes */
.kt-act {{ display:grid; grid-template-columns:1fr; gap:10px; margin:4px 0 12px; }}
.kt-box {{ background:#fff; border:1px solid var(--line); border-radius:16px; padding:12px 14px; }}
.kt-box .kt-lab {{ font-weight:600; }}
.kt-box.sell .kt-lab .ms {{ color:var(--bad); }}
.kt-chip {{ display:inline-block; margin:6px 6px 0 0; padding:4px 10px; border-radius:999px; font-size:12.5px;
           font-weight:600; background:#E7F6F0; color:#065F46; }}
.kt-box.sell .kt-chip {{ background:#FEE2E2; color:#991B1B; }}
.kt-none {{ font-size:13px; color:#94A3B8; margin-top:6px; }}

/* Status banner */
.kt-status {{ display:flex; gap:10px; align-items:center; padding:12px 14px; border-radius:14px; margin:4px 0 10px;
             font-size:13.5px; font-weight:500; }}
.kt-status .ms {{ font-size:22px; }}
.kt-status.good {{ background:#ECFDF5; color:#065F46; border:1px solid #A7F3D0; }}
.kt-status.bad {{ background:#FEF2F2; color:#991B1B; border:1px solid #FECACA; }}
.kt-status.info {{ background:#EFF6FF; color:#1E3A8A; border:1px solid #BFDBFE; }}

/* List card */
.kt-list {{ background:#fff; border:1px solid var(--line); border-radius:16px; overflow:hidden; margin-bottom:10px; }}
.kt-row {{ display:flex; align-items:center; gap:12px; padding:11px 14px; border-top:1px solid #F1F3F7; }}
.kt-row:first-child {{ border-top:none; }}
.kt-rank {{ width:28px; height:28px; border-radius:50%; background:#E7F6F0; color:var(--acc); font-weight:700;
           font-size:13px; display:flex; align-items:center; justify-content:center; flex:none; }}
.kt-sym {{ font-weight:600; color:#0F172A; font-size:14.5px; }}
.kt-meta {{ font-size:12px; color:var(--muted); }}
.kt-right {{ margin-left:auto; text-align:right; }}
.kt-chg {{ font-weight:700; font-size:14px; }}
.kt-chg.good {{ color:var(--good); }} .kt-chg.bad {{ color:var(--bad); }}

/* Native widgets */
[data-testid="stMetric"] {{ background:#fff; border:1px solid var(--line); border-radius:14px; padding:10px 14px; }}
[data-testid="stMetricValue"] {{ font-size:22px; font-weight:700; }}
[data-testid="stExpander"] details {{ background:#fff; border:1px solid var(--line); border-radius:14px; }}
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{ border-radius:12px; font-weight:600; }}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {{ background:var(--acc); border-color:var(--acc); }}
.stButton > button:disabled, .stButton > button[disabled] {{ background:#E2E8F0 !important; border-color:#E2E8F0 !important;
    color:#94A3B8 !important; opacity:1; cursor:not-allowed; }}
.stButton > button:disabled p, .stButton > button[disabled] p {{ color:#94A3B8 !important; }}
[data-testid="stForm"] {{ background:#fff; border:1px solid var(--line); border-radius:16px; }}
[data-testid="stDataFrame"] {{ border-radius:12px; overflow:hidden; }}
.kt-foot {{ font-size:11.5px; color:#94A3B8; text-align:center; margin-top:28px; line-height:1.5; }}
</style>
""", unsafe_allow_html=True)


# --------------------------------- Helpers ---------------------------------
def money(x, signed=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    s = f"₹{abs(x):,.0f}"
    if signed and round(x) != 0:
        return ("+" if x > 0 else "−") + s
    return ("−" if x < 0 else "") + s


def tone(x):
    return "good" if x > 0 else ("bad" if x < 0 else "")


def section(icon, text):
    st.markdown(f'<div class="kt-sec"><span class="ms">{icon}</span>{text}</div>', unsafe_allow_html=True)


def status(kind, icon, text):
    st.markdown(f'<div class="kt-status {kind}"><span class="ms">{icon}</span><div>{text}</div></div>',
                unsafe_allow_html=True)


def tiles(items):
    html = ""
    for icon, label, value, sub, tn in items:
        html += (f'<div class="kt-tile"><div class="kt-lab"><span class="ms">{icon}</span>{label}</div>'
                 f'<div class="kt-val {tn}">{value}</div><div class="kt-subt">{sub}</div></div>')
    st.markdown(f'<div class="kt-grid">{html}</div>', unsafe_allow_html=True)


def price_chart(frame, colors, height=300):
    import altair as alt
    long = frame.reset_index().rename(columns={frame.index.name or "index": "Date"})
    long = long.rename(columns={long.columns[0]: "Date"}).melt("Date", var_name="Line", value_name="₹")
    ch = (alt.Chart(long).mark_line(strokeWidth=1.8)
          .encode(x=alt.X("Date:T", title=None),
                  y=alt.Y("₹:Q", title=None, scale=alt.Scale(zero=False)),
                  color=alt.Color("Line:N", scale=alt.Scale(domain=list(frame.columns), range=colors),
                                  legend=alt.Legend(orient="bottom", title=None)),
                  tooltip=["Date:T", "Line:N", alt.Tooltip("₹:Q", format=",.2f")])
          .properties(height=height))
    st.altair_chart(ch, width="stretch")


def pl_chart(series):
    """Horizontal bars per stock: green for profit, red for loss (fits a phone screen)."""
    import altair as alt
    df = series.sort_values(ascending=False).rename("P/L").reset_index()
    df.columns = ["Stock", "P/L"]
    df["Result"] = np.where(df["P/L"] >= 0, "Profit", "Loss")
    ch = (alt.Chart(df).mark_bar(cornerRadius=2)
          .encode(y=alt.Y("Stock:N", sort=list(df["Stock"]), title=None),
                  x=alt.X("P/L:Q", title="₹", scale=alt.Scale(zero=True)),
                  color=alt.Color("Result:N", scale=alt.Scale(domain=["Profit", "Loss"], range=[GOOD, BAD]), legend=None),
                  tooltip=["Stock:N", alt.Tooltip("P/L:Q", format=",.0f")])
          .properties(height=max(160, 18 * len(df))))
    st.altair_chart(ch, width="stretch")


def data_date(data):
    dates = [d.index[-1] for d in data.values() if not d.empty]
    return max(dates).date() if dates else None


def footer():
    st.markdown(f'<div class="kt-foot">Version {APP_VERSION} · {APP_DATE}<br>Paper / research only · Not investment advice · Not connected to any broker<br>'
                'Prices from Yahoo Finance may be delayed or incomplete</div>', unsafe_allow_html=True)


def load_universe(syms, period):
    old_test = ":" in period and period < "2007-10"
    yfs = tuple([to_yf(s) for s in syms] + ["^NSEI", "NIFTYBEES.NS"] + MOM_ETFS + (["^BSESN"] if old_test else []))
    raw, failed = fetch_many(yfs, period)
    failed = [f for f in failed if f not in MOM_ETFS and f != "NIFTYBEES.NS"]
    moms = [(k, raw.pop(k)) for k in MOM_ETFS if k in raw]
    moms = [(k, fix_glitches(v)) for k, v in moms if v is not None and len(v) > 250]
    # the momentum ETF with the longest history: a real fund to compare the backtest with
    st.session_state["mom_etf"] = min(moms, key=lambda kv: kv[1].index[0]) if moms else None
    nifty = raw.pop("^NSEI", None)
    sensex = raw.pop("^BSESN", None)
    etf = raw.pop("NIFTYBEES.NS", None)
    # the ETF had a 1:10 split in Dec 2019 that Yahoo does not always adjust: clean it like the stocks
    st.session_state["bench_etf"] = fix_glitches(etf) if etf is not None and len(etf) > 5 else etf
    if old_test and sensex is not None:
        # Yahoo has Nifty 50 only from Sept 2007: before that, use Sensex scaled to join the Nifty line
        if nifty is None or nifty.empty:
            nifty = sensex
        else:
            early = sensex[sensex.index < nifty.index[0]]
            if len(early):
                k = float(nifty["Close"].iloc[0]) / float(sensex["Close"].asof(nifty.index[0]))
                nifty = pd.concat([early * k, nifty])
    quality = []
    for s_, df in raw.items():
        days = len(df)
        span = np.busday_count(df.index[0].date(), df.index[-1].date()) if days else 0
        quality.append({"Symbol": short_name(s_), "From": df.index[0].date() if days else None,
                        "To": df.index[-1].date() if days else None, "Days": days,
                        "Missing %": round(max(0.0, 1 - days / max(span * 0.96, 1)) * 100, 1)})
    raw = {s: fix_glitches(df) for s, df in raw.items()}
    for q in quality:
        q["Cleaned"] = "Yes" if raw.get(to_yf(q["Symbol"]), pd.DataFrame()).attrs.get("fixed") else ""
    st.session_state["data_quality"] = quality
    fixed = [short_name(s) for s, df in raw.items() if df.attrs.get("fixed")]
    if fixed:
        st.session_state["data_fixed"] = sorted(set(st.session_state.get("data_fixed", [])) | set(fixed))
    data = {s: add_indicators(df, breakout_days) for s, df in raw.items()}
    mk = market_filter(nifty) if (nifty is not None and use_mf) else None
    return data, nifty, mk, [short_name(f) for f in failed if not f.startswith("^")]


def market_state(nifty):
    if nifty is None or len(nifty) < 200:
        return None, None, None
    c = float(nifty["Close"].iloc[-1])
    a = float(nifty["Close"].rolling(200).mean().iloc[-1])
    return c > a, c, a


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_nse_holidays():
    """Trading holidays from the NSE website, refreshed once a day.
    NSE often blocks cloud servers, so failure is normal; the saved list is always used as well."""
    try:
        import requests
        headers = {
            "User-Agent": "Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 (KHTML, like Gecko) "
                          "Chrome/124.0 Mobile Safari/537.36",
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": "https://www.nseindia.com/resources/exchange-communication-holidays",
        }
        sess = requests.Session()
        sess.get("https://www.nseindia.com", headers=headers, timeout=5)
        r = sess.get("https://www.nseindia.com/api/holiday-master?type=trading", headers=headers, timeout=5)
        r.raise_for_status()
        rows = r.json().get("CM") or []
        dates = set()
        for row in rows:
            try:
                d = datetime.strptime(str(row.get("tradingDate", "")).strip(), "%d-%b-%Y").date()
                if d.weekday() < 5:
                    dates.add(d.isoformat())
            except Exception:
                pass
        if not dates:
            return {"ok": False, "dates": [], "checked": datetime.now(IST).strftime("%d %b %Y, %I:%M %p")}
        return {"ok": True, "dates": sorted(dates), "checked": datetime.now(IST).strftime("%d %b %Y, %I:%M %p")}
    except Exception:
        return {"ok": False, "dates": [], "checked": datetime.now(IST).strftime("%d %b %Y, %I:%M %p")}


def saved_holidays():
    out = set()
    for part in str(st.session_state.get("holidays_text", "")).replace("\n", ",").split(","):
        try:
            out.add(pd.Timestamp(part.strip()).date())
        except Exception:
            pass
    return out


def holiday_set():
    """Saved list + NSE list (if NSE could be reached). A day counts as a holiday if either list has it."""
    out = saved_holidays()
    try:
        out |= {pd.Timestamp(x).date() for x in fetch_nse_holidays()["dates"]}
    except Exception:
        pass
    return out


def is_trading_day(d):
    return d.weekday() < 5 and d not in holiday_set()


def last_weekday(y, m):
    """Last NSE trading day of the month (skips weekends and listed holidays)."""
    d = (pd.Timestamp(y, m, 1) + pd.offsets.MonthEnd(0)).date()
    while not is_trading_day(d):
        d -= pd.Timedelta(days=1)
    return d


def first_trading_days(y, m, n=3):
    d, out = pd.Timestamp(y, m, 1).date(), []
    while len(out) < n:
        if is_trading_day(d):
            out.append(d)
        d += pd.Timedelta(days=1)
    return out


def money_added(upto):
    """Monthly money added automatically: Settings 'add every month' for each month-end rebalance day
    from the chosen start month up to (and including) the date `upto`."""
    add = int(st.session_state.get("monthly_add", 0) or 0)
    start = str(st.session_state.get("add_from") or "")
    if add <= 0 or len(start) != 7:
        return 0, 0
    y, m = int(start[:4]), int(start[5:])
    n = 0
    while (y, m) <= (upto.year, upto.month):
        if last_weekday(y, m) <= upto:
            n += 1
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return n * add, n


def next_rebalance(d):
    lw = last_weekday(d.year, d.month)
    if d > lw:
        nm = pd.Timestamp(d.year, d.month, 1) + pd.offsets.MonthBegin(1)
        lw = last_weekday(nm.year, nm.month)
    return lw


def last_price(data, sym):
    key = to_yf(sym)
    if key in data and not data[key].empty:
        return float(data[key]["Close"].iloc[-1])
    return None


def split_warnings(data, trades):
    """Open positions whose price is less than half or more than double the entry: usually a split, bonus or
    demerger that Yahoo has adjusted, which makes the paper quantity wrong."""
    out = []
    for t in trades:
        px = last_price(data, t["Symbol"])
        if px and t["Entry ₹"] and not (0.5 <= px / t["Entry ₹"] <= 2.0):
            out.append(t["Symbol"])
    return out


def tax_view(paper):
    """Booked profit by Indian financial year, split short-term (held up to 1 year) and long-term, with a rough tax."""
    rows = {}
    for t in paper:
        if t["Status"] != "Closed" or t["P/L (₹)"] is None:
            continue
        try:
            d_in = datetime.strptime(str(t["Date"])[:10], "%Y-%m-%d").date()
            d_out = datetime.strptime(str(t["Exit date"])[:10], "%Y-%m-%d").date()
        except ValueError:
            continue
        fy = d_out.year if d_out.month >= 4 else d_out.year - 1
        r = rows.setdefault(fy, [0.0, 0.0])
        r[0 if (d_out - d_in).days <= 365 else 1] += float(t["P/L (₹)"])
    out = []
    for fy in sorted(rows):
        st_g, lt_g = rows[fy]
        if st_g < 0 and lt_g > 0:
            use = min(lt_g, -st_g)
            st_g, lt_g = st_g + use, lt_g - use
        tax = max(0.0, st_g) * 0.208 + max(0.0, lt_g - 125000) * 0.13
        out.append({"Financial year": f"{fy}-{str(fy + 1)[-2:]}", "Short-term P/L ₹": round(rows[fy][0]),
                    "Long-term P/L ₹": round(rows[fy][1]), "Rough tax ₹": round(tax)})
    return pd.DataFrame(out)


def paper_summary(data):
    paper = st.session_state.paper
    invested = open_pl = realized = 0.0
    n_open = 0
    for t in paper:
        if t["Status"] == "Open":
            n_open += 1
            px = last_price(data, t["Symbol"]) if data else None
            px = px if px is not None else t["Entry ₹"]
            invested += t["Qty"] * t["Entry ₹"]
            open_pl += t["Qty"] * (px - t["Entry ₹"])
        elif t["P/L (₹)"] is not None:
            realized += float(t["P/L (₹)"])
    return {"invested": invested, "open_pl": open_pl, "realized": realized, "n_open": n_open}


def add_paper(sym, qty, entry, stop=None, target=None, strategy="Manual"):
    paper = st.session_state.paper
    paper.append({
        "ID": max([t["ID"] for t in paper], default=0) + 1, "Date": str(today), "Strategy": strategy,
        "Symbol": sym.strip().upper(), "Qty": int(qty), "Entry ₹": round(float(entry), 2),
        "Stop-loss ₹": round(float(stop), 2) if stop else None,
        "Target ₹": round(float(target), 2) if target else None,
        "Status": "Open", "Exit date": "", "Exit ₹": None, "P/L (₹)": None,
    })


def picks_html(df, slot):
    rows = ""
    for _, r in df.iterrows():
        ch = r["6M return %"]
        qty = int(slot // r["Close ₹"]) if r["Close ₹"] else 0
        buy = f"{qty} sh · {money(qty * r['Close ₹'])}" if qty else "too costly for one slot"
        rows += (f'<div class="kt-row"><div class="kt-rank">{int(r["Rank"])}</div>'
                 f'<div><div class="kt-sym">{r["Symbol"]}</div><div class="kt-meta">₹{r["Close ₹"]:,.2f} · {buy}</div></div>'
                 f'<div class="kt-right"><div class="kt-chg {tone(ch)}">{ch:+.1f}%</div>'
                 f'<div class="kt-meta">6 months · score {r["Score"]:.2f}</div></div></div>')
    return f'<div class="kt-list">{rows}</div>'


# --------------------------------- Header & nav ---------------------------------
st.markdown(f"""
<div class="kt-hero">
  <div class="kt-logo">K</div>
  <div><div class="kt-title">Kush Algo Trader</div><div class="kt-sub">Momentum · Paper trading · v{APP_VERSION}</div></div>
  <div class="kt-badge">PAPER</div>
</div>
""", unsafe_allow_html=True)

NAV = ["Home", "Scanner", "Backtest", "Paper", "Stock", "Settings"]
NAV_ICON = {"Home": ":material/home:", "Scanner": ":material/radar:", "Backtest": ":material/query_stats:",
            "Paper": ":material/receipt_long:", "Stock": ":material/candlestick_chart:", "Settings": ":material/tune:"}
if st.session_state.nav not in NAV:
    st.session_state.nav = "Home"


def _go(name):
    st.session_state.nav = name


with st.container(key="navbox"):
    for row in (NAV[:3], NAV[3:]):
        cols = st.columns(3)
        for col, name in zip(cols, row):
            col.button(name, key=f"nav_{name}", icon=NAV_ICON[name], width="stretch",
                       type="primary" if st.session_state.nav == name else "secondary",
                       on_click=_go, args=(name,))
page = st.session_state.nav


# =================================== HOME ===================================
def page_home():
    with st.spinner("Loading market data..."):
        data, nifty, mk, failed = load_universe(live_syms, "2y")
    ok, n_close, n_avg = market_state(nifty)
    mk_now = True if (ok is None or not use_mf) else ok
    reb = next_rebalance(today)
    days_left = (reb - today).days
    ps = paper_summary(data)

    if ok is None:
        status("info", "info", "Could not load Nifty 50 data, so the market filter could not be checked.")
    elif ok:
        status("good", "trending_up", f"<b>Market OK.</b> Nifty 50 {n_close:,.0f} is above its 200-day average {n_avg:,.0f}. Buying allowed.")
    else:
        status("bad", "trending_down", f"<b>Market weak.</b> Nifty 50 {n_close:,.0f} is below its 200-day average {n_avg:,.0f}. "
               + ("Rules say: stay in cash." if use_mf else "Market filter is OFF in Settings."))

    tiles([
        ("event", "Next rebalance", "Today" if days_left == 0 else f"{days_left} days", reb.strftime("%a, %d %b %Y"), ""),
        ("account_balance_wallet", "Paper invested", money(ps["invested"]), f"{ps['n_open']} open positions", ""),
        ("show_chart", "Open P/L", money(ps["open_pl"], signed=True), "on open positions", tone(ps["open_pl"])),
        ("savings", "Booked P/L", money(ps["realized"], signed=True), "closed paper trades", tone(ps["realized"])),
    ])

    dd = data_date(data)
    now = datetime.now(IST)
    if dd:
        mins = now.hour * 60 + now.minute
        if dd == today and is_trading_day(today) and mins < 15 * 60 + 30:
            st.caption(f"Market open: live prices for today, {dd.strftime('%a, %d %b')} (refreshed up to 1 hour ago). "
                       "These change during the day; final close after 3:30 pm.")
        else:
            st.caption(f"Prices as of close on {dd.strftime('%a, %d %b %Y')}")
    picks = momentum_picks(data, mk_now, top_n)
    month_end = last_weekday(today.year, today.month)
    in_window = (today == month_end) or (today in first_trading_days(today.year, today.month))
    if today == month_end:
        title, note = f"Top {top_n} for this rebalance", (
            "List is final after 3:30 pm today." if now.hour * 60 + now.minute < 930 else "Final list for this month.")
    elif in_window:
        title, note = f"Top {top_n} for this rebalance", "Month-end rebalance window is open."
    else:
        title, note = f"Current top {top_n}", (
            f"This list can still change. The final list comes after 3:30 pm on {reb.strftime('%a, %d %b')}.")
    section("workspace_premium", title)
    st.caption(note)
    if picks is None or picks.empty:
        st.info("No data for picks.")
        return
    chosen = picks[picks["Pick"] != ""]
    # money per stock = starting money + booked profit/loss + open profit/loss, so gains keep working
    added, n_added = money_added(today if in_window else reb)
    pv = max(0.0, capital + added + ps["realized"] + ps["open_pl"])
    slot = pv / top_n
    if chosen.empty:
        status("bad", "block", "No stock qualifies right now (market filter or no stock in an uptrend). "
               "Rules say: sell everything you hold for this strategy and wait in cash.")
    else:
        st.markdown(picks_html(chosen, slot), unsafe_allow_html=True)
        st.caption(f"Money per stock about {money(slot)}: whole paper portfolio {money(pv)} "
                   f"(starting {money(capital)} + profit/loss so far) ÷ {top_n}.")

    # What the paper portfolio should change on rebalance day
    open_c = [t for t in st.session_state.paper if t["Status"] == "Open" and t.get("Strategy") == "C"]
    keep_zone = set(picks.loc[picks["Rank"].notna() & (picks["Rank"].fillna(999).astype(int) <= 2 * top_n), "Symbol"])
    no_price = [t["Symbol"] for t in open_c if last_price(data, t["Symbol"]) is None]
    # never tell the user to sell a stock only because its prices failed to load
    to_sell = [t["Symbol"] for t in open_c if t["Symbol"] not in no_price
               and ((not mk_now) or t["Symbol"] not in keep_zone)]
    held = {t["Symbol"] for t in open_c}
    free_slots = max(0, top_n - (len(held) - len(set(to_sell))))
    ranked_ok = [] if not mk_now else list(
        picks.loc[picks["Rank"].notna() & (picks["Rank"].fillna(999).astype(int) <= 2 * top_n)]
        .sort_values("Rank")["Symbol"])
    rank_of = dict(zip(picks["Symbol"], picks["Rank"]))

    # 1) new stocks get one equal share each, in rank order; a stock too costly for one share is skipped
    #    and the next ranked stock (within the top 2N) takes its place, as in the backtest
    orders, buy_labels, to_buy, skipped = [], [], [], []   # orders: (symbol, qty, price)
    top_set = set(chosen["Symbol"])
    for s_ in [x for x in ranked_ok if x in top_set] + [x for x in ranked_ok if x not in top_set]:
        if len(orders) >= free_slots:
            break
        if s_ in held:
            continue
        px = last_price(data, s_)
        q = int(slot // px) if px else 0
        if q < 1:
            skipped.append(s_)
            continue
        to_buy.append(s_)
        orders.append((s_, q, px))
        extra = "" if s_ in top_set else f" (rank {int(rank_of[s_])})"
        buy_labels.append(f"{s_}{extra} · {q} sh · {money(q * px)}")
    # 2) money left over (new monthly money, profits, rounding) tops up the kept stocks that are most below
    #    an equal share, one whole share at a time; whatever cannot buy a whole share waits for next month
    kept = {}
    for t in open_c:
        if t["Symbol"] not in to_sell and t["Symbol"] not in no_price:
            kept[t["Symbol"]] = kept.get(t["Symbol"], 0) + t["Qty"]
    kept_val = sum(q * last_price(data, s_) for s_, q in kept.items())
    cash_left = pv - kept_val - sum(q * px for _, q, px in orders)
    topups, top_labels = [], []
    if mk_now and cash_left > 0:
        short = sorted(((slot - q * last_price(data, s_), s_) for s_, q in kept.items()), reverse=True)
        for gap, s_ in short:
            px = last_price(data, s_)
            q = int(min(gap, cash_left) // px) if gap > 0 else 0
            if q >= 1:
                topups.append((s_, q, px))
                top_labels.append(f"{s_} · +{q} sh · {money(q * px)}")
                cash_left -= q * px

    def box(kind, icon, label, items):
        inner = "".join(f'<span class="kt-chip">{x}</span>' for x in items) or '<div class="kt-none">Nothing</div>'
        return (f'<div class="kt-box {kind}"><div class="kt-lab"><span class="ms">{icon}</span>{label}</div>{inner}</div>')

    section("swap_horiz", "Rebalance plan" if in_window else f"Plan for {reb.strftime('%d %b')} (preview)")
    st.markdown('<div class="kt-act">' + box("sell", "remove_shopping_cart", "Sell", to_sell)
                + box("buy", "add_shopping_cart", "Buy (new)", buy_labels) + '</div>', unsafe_allow_html=True)
    if topups:
        st.markdown('<div class="kt-act">' + box("buy", "add_circle", "Add more (top-up)", top_labels) + '</div>',
                    unsafe_allow_html=True)
    if skipped:
        st.caption("Skipped (one share costs more than a stock's fair share): " + ", ".join(skipped)
                   + ". The next stock in the ranking was taken instead.")
    if to_buy or topups or (mk_now and kept):
        add_note = (f"starting {money(capital)} + {money(added)} added over {n_added} month(s)"
                    if added else f"starting {money(capital)}")
        st.caption(f"Each stock's fair share is about {money(slot)}: whole portfolio {money(pv)} "
                   f"({add_note} + profit/loss) ÷ {top_n}. New stocks get a full share; spare money tops up the "
                   f"stocks furthest below their share. Left in cash for next month: about {money(max(cash_left, 0))}.")

    if no_price:
        status("bad", "warning", "Prices could not be loaded for <b>" + ", ".join(no_price) + "</b>, so the app cannot "
               "rank them. Do not sell them on this basis: tap Refresh on the Scanner page and check again. "
               "If a stock left the Nifty 100, update the list in Settings.")
    if ok is None and use_mf:
        status("bad", "warning", "Nifty 50 data did not load, so the market filter is unknown. "
               "Do not trade until it loads (tap Refresh on the Scanner page).")
    odd = split_warnings(data, open_c)
    if odd:
        status("bad", "call_split", "Big price change since entry for <b>" + ", ".join(odd) + "</b>. If there was a split, "
               "bonus or demerger, fix the quantity on the Paper page (Adjust for split / bonus) before trading.")
    if not index_lists["ok"] and today > LISTS_DATE + timedelta(days=200):
        status("info", "update", f"The Nifty 50 / Next 50 lists were last checked on {LISTS_DATE:%d %b %Y}. NSE changes them "
               "every March and September; check the latest list (Settings → Stock list).")
    after_close = now.hour * 60 + now.minute >= 15 * 60 + 30
    prices_ready = not (today == month_end and (dd is None or dd < today or not after_close)) \
        and not (ok is None and use_mf)
    if in_window and today == month_end and not after_close:
        status("info", "schedule", "Recording opens at <b>3:30 pm today</b>, after the market closes. "
               "Before that the prices are still moving and the list can change.")
    elif in_window and not prices_ready:
        status("bad", "hourglass_top", f"Today's closing prices are not in yet (latest: "
               f"{dd.strftime('%d %b') if dd else 'none'}). Yahoo usually adds them by the evening. "
               "Tap Refresh on the Scanner page later, then record.")
    elif not in_window:
        status("info", "schedule", f"Recording opens on <b>{reb.strftime('%a, %d %b')}</b>. Buying now would use "
               "today's prices, not the month-end prices the strategy was tested on.")
    if not in_window and (to_sell or orders or topups):
        st.caption(f"On {reb.strftime('%a, %d %b')} after 3:30 pm these buttons open (prices will be updated then):")
        if to_sell:
            st.button(f"Step 1: record {len(to_sell)} sell(s) at the latest close", width="stretch",
                      icon=":material/remove_shopping_cart:", disabled=True, key="pv_sell")
        if orders or topups:
            st.button(f"{'Step 2: r' if to_sell else 'R'}ecord {len(orders) + len(topups)} buy(s) as paper trades",
                      type="primary", width="stretch", icon=":material/add_task:", disabled=True, key="pv_buy")
    if in_window and prices_ready:
        st.caption("Tip: after 3:30 pm, place these as AMO (after-market) orders in Zerodha; they fill at the next "
                   "morning's open, the same way the backtest assumed.")
        if to_sell and st.button(f"Step 1: record {len(to_sell)} sell(s) at the latest close", width="stretch",
                                 icon=":material/remove_shopping_cart:"):
            n_sold = 0
            for t in st.session_state.paper:
                if t["Status"] == "Open" and t.get("Strategy") == "C" and t["Symbol"] in to_sell:
                    px = last_price(data, t["Symbol"])
                    if px:
                        t["Status"], t["Exit date"], t["Exit ₹"] = "Closed", str(today), round(px, 2)
                        t["P/L (₹)"] = round((px - t["Entry ₹"]) * t["Qty"], 2)
                        n_sold += 1
            st.toast(f"{n_sold} paper sell(s) recorded")
            st.rerun()
        n_ord = len(orders) + len(topups)
        if n_ord and st.button(f"{'Step 2: r' if to_sell else 'R'}ecord {n_ord} buy(s) as paper trades",
                               type="primary", width="stretch", icon=":material/add_task:", disabled=bool(to_sell)):
            for s_, q, px in orders + topups:
                add_paper(s_, q, px, strategy="C")
            st.toast(f"{n_ord} paper trade(s) recorded")
            st.rerun()
        if to_sell and n_ord:
            st.caption("Record the sells first; the buy button opens after that, so the money from the sells is counted.")
    if failed:
        st.caption("Could not load: " + ", ".join(failed))


# ================================== SCANNER ==================================
def page_scanner():
    top = st.columns([3, 1])
    top[0].caption("Prices refresh every hour. Best checked after 3:30 pm.")
    if top[1].button("Refresh", icon=":material/refresh:", width="stretch"):
        fetch_many.clear()
        st.rerun()
    with st.spinner("Loading prices for all stocks..."):
        data, nifty, mk, failed = load_universe(live_syms, "2y")
    ok, n_close, n_avg = market_state(nifty)
    mk_now = True if (ok is None or not use_mf) else ok
    if ok is not None:
        status("good" if ok else "bad", "trending_up" if ok else "trending_down",
               f"Nifty 50 {n_close:,.0f} vs 200-day average {n_avg:,.0f}")

    section("workspace_premium", "Momentum ranking (strategy C+)")
    st.caption(f"Nifty 100 stocks above their 200-day average, ranked by score (6- and 12-month return, "
               f"adjusted for how jumpy the stock is). Hold the top {top_n}; "
               f"keep an old holding while it ranks {2 * top_n} or better.")
    mom = momentum_picks(data, mk_now, top_n)
    if mom is not None and not mom.empty:
        ranked = mom[mom["Rank"].notna()].head(2 * top_n)
        rows = ""
        for _, r in ranked.iterrows():
            rk = int(r["Rank"])
            tag = ('<span class="kt-chip">Hold</span>' if rk <= top_n and r["Pick"]
                   else '<span class="kt-chip" style="background:#F1F5F9;color:#475569">Keep zone</span>')
            rows += (f'<div class="kt-row"><div class="kt-rank">{rk}</div>'
                     f'<div><div class="kt-sym">{r["Symbol"]}</div><div class="kt-meta">₹{r["Close ₹"]:,.2f}</div></div>'
                     f'<div class="kt-right"><div class="kt-chg {tone(r["6M return %"])}">{r["6M return %"]:+.1f}%</div>'
                     f'{tag}</div></div>')
        st.markdown(f'<div class="kt-list">{rows}</div>', unsafe_allow_html=True)
        with st.expander("Full ranking"):
            st.dataframe(mom, width="stretch", hide_index=True)

    section("bolt", "Breakout signals (strategies A / B)")
    st.caption("Kept for comparison only. These strategies did not pass the 10-year backtest.")
    table = scan(data, capital, risk, max_pos, atr_mult, rr)
    buys = table[table["Signal"] == "BUY"] if not table.empty else table
    with st.expander(f"Breakout BUY signals today: {len(buys)}"):
        if len(buys):
            st.dataframe(buys, width="stretch", hide_index=True)
        else:
            st.write("No breakout signal today.")
    if failed:
        st.caption("Could not load: " + ", ".join(failed))


# ================================== BACKTEST ==================================
STRATS = ["A. Breakout + fixed target", "B. Breakout + trailing stop", "C. Monthly momentum"]
SHORT = {STRATS[0]: "A. Breakout", STRATS[1]: "B. Trailing", STRATS[2]: "C. Momentum"}
LINE_COLORS = {STRATS[0]: "#94A3B8", STRATS[1]: "#CBD5E1", STRATS[2]: ACC, "Nifty 50 buy & hold": NAVY}
# Main strategy C+ = Nifty 100, 6+12-month return / volatility, top_n stocks (kept while in the top 2 x top_n).
TEST_CP = f"C+. Nifty 100, {top_n} stocks"
SHORT[TEST_CP] = TEST_CP
LINE_COLORS[TEST_CP] = ACC
LINE_COLORS[STRATS[2]] = "#F59E0B"


def show_details(result, cap, nifty):
    eq, trades = result["equity"], result["trades"]
    s = summarize(eq, trades, cap)
    low = s["dd_low"]
    peak = eq[:low].idxmax()
    st.caption(f"Worst fall: from ₹{eq[peak]:,.0f} on {peak:%d %b %Y} down to ₹{eq[low]:,.0f} on {low:%d %b %Y}.")
    c1, c2 = st.columns(2)
    c1.metric("Closed trades", s["n"])
    c2.metric("Win rate", f"{s['win_rate']:.1f}%")
    c3, c4 = st.columns(2)
    c3.metric("Avg win / loss", f"₹{s['avg_win']:,.0f} / ₹{abs(s['avg_loss']):,.0f}")
    c4.metric("Profit factor", f"{s['pf']:.2f}" if np.isfinite(s["pf"]) else "∞")
    navs = (st.session_state.get("bt") or {}).get("navs", {})
    nav = kc.nav_series(eq, result.get("deposits"))
    yr = kc.yearly_returns(nav)
    ytab = pd.DataFrame({"Year": yr.index.astype(str), "Strategy %": yr.round(1).values})
    if "Nifty 50 fund" in navs:
        ytab["Nifty 50 fund %"] = kc.yearly_returns(navs["Nifty 50 fund"]).reindex(yr.index).round(1).values
    section("calendar_month", "Return by year (time-weighted)")
    st.dataframe(ytab, width="stretch", hide_index=True)
    st.caption("Each year's own return, with deposits removed, so years can be compared fairly. This is why it "
               "differs from the overall XIRR, which depends on when your money went in. The first and last "
               "years are part-years.")
    if result.get("tax_log") is not None and len(result["tax_log"]):
        with st.expander("Tax paid by financial year"):
            st.dataframe(result["tax_log"], width="stretch", hide_index=True)
            st.caption("Rates by sale date: short-term 10% (to Mar 2008), 15% (to 22 Jul 2024), 20% after; long-term "
                       "exempt to Mar 2018, then 10% above ₹1 lakh, 12.5% above ₹1.25 lakh from 23 Jul 2024; cess "
                       "3% / 4%. Surcharge and grandfathering are not modelled. Check real tax with a CA.")
    if result.get("selections") is not None and len(result["selections"]):
        with st.expander("Stocks chosen at each rebalance"):
            st.dataframe(result["selections"], width="stretch", hide_index=True)
    if s["n"]:
        section("logout", "Exit reasons")
        st.dataframe(trades["Exit reason"].value_counts().rename_axis("Reason").reset_index(name="Trades"),
                     width="stretch", hide_index=True)
        section("bar_chart", "Profit / loss by stock")
        pl_chart(trades.groupby("Symbol")["P/L (₹)"].sum())
        with st.expander(f"All {s['n']} trades"):
            st.dataframe(trades, width="stretch", hide_index=True)
            st.download_button("Download trades CSV", trades.to_csv(index=False).encode("utf-8"),
                               file_name="kush_backtest_trades.csv", mime="text/csv", icon=":material/download:")
    if not result["open"].empty:
        section("hourglass_top", "Still open at the end")
        st.dataframe(result["open"], width="stretch", hide_index=True)
    if result["blocked_days"]:
        st.caption(f"Daily loss limit was hit on {result['blocked_days']} day(s).")


def benchmark_series(nifty, index):
    """Nifty 50 index fund to compare with: the NIFTYBEES ETF (prices adjusted for dividends, fund costs
    included) where Yahoo has it; before that the Nifty 50 price index plus an estimated 1.3% a year dividends."""
    etf = st.session_state.get("bench_etf")
    nc = nifty["Close"].reindex(index).ffill().bfill() if nifty is not None else None
    if nc is None:
        return None, ""
    est = nc * (1.013 ** (np.arange(len(nc)) / 252.0))
    if etf is not None and len(etf) > 250:
        ec = etf["Close"].reindex(index).ffill()
        first = ec.first_valid_index()
        if first is not None and first <= index[-1]:
            k = float(ec[first]) / float(est[first])
            series = pd.concat([est[index < first] * k, ec[index >= first]])
            label = "NIFTYBEES ETF (with dividends)" if first <= index[0] + pd.Timedelta(days=10) else \
                f"NIFTYBEES ETF from {first:%b %Y}; before that Nifty 50 + est. 1.3%/yr dividends"
            return series, label
    return est, "Nifty 50 + estimated 1.3%/yr dividends (ETF data not available)"


def bench_with_money(series, add, cap, with_tax):
    """Same money into the benchmark: start + monthly deposits at month-end closes; tax only when sold
    at the end (each purchase is a lot, short- or long-term by its own date). Returns value series and flows."""
    idx = series.index
    ends = [d for k, d in enumerate(idx[:-1]) if idx[k + 1].month != d.month] if add else []
    units = pd.Series(0.0, index=idx)
    units.iloc[0] = cap / series.iloc[0]
    lots = [(idx[0], cap / series.iloc[0], series.iloc[0])]
    for d in ends:
        u = add / series[d]
        units[d] += u
        lots.append((d, u, series[d]))
    val = units.cumsum() * series
    flows = [(idx[0], -float(cap))] + [(d, -float(add)) for d in ends]
    if with_tax:
        last = idx[-1]
        sales = [(last, "LT" if (last - d).days > 365 else "ST", u * (series.iloc[-1] - p)) for d, u, p in lots]
        val.iloc[-1] -= kc.fy_tax(kc.fy_of(last), sales)[0]
    return val, flows + [(idx[-1], float(val.iloc[-1]))], {d: float(add) for d in ends}


def perf_row(name, eq, trades, flows, deposits, cap, add, totals=None):
    """All return and risk numbers for one strategy, from its value series and dated cash flows."""
    nav = kc.nav_series(eq, deposits)
    dd, pk, low, rec = kc.max_drawdown(nav.iloc[:-1] if len(nav) > 2 else nav)
    rs = kc.risk_stats(nav)
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    fl = list(flows or [(eq.index[0], -float(cap))])
    if fl[-1][1] < 0:
        fl.append((eq.index[-1], float(eq.iloc[-1])))
    xv, xerr = kc.xirr(fl)
    yearly = xv if add else kc.cagr(cap, float(eq.iloc[-1]), yrs)
    invested = cap + sum((deposits or {}).values())
    row = {"Strategy": name, "Yearly %": None if yearly is None else round(yearly, 1),
           "Worst fall %": round(dd, 1), "Ending ₹": round(float(eq.iloc[-1])), "Trades": len(trades)}
    held = trades["Days held"].mean() if len(trades) else None
    avg_val = float(eq.mean())
    extra = {"Strategy": name, "Money put in ₹": round(invested), "Ending ₹": round(float(eq.iloc[-1])),
             "XIRR %": None, "Time-weighted % a year": None if rs["twr"] is None else round(rs["twr"], 1),
             "Volatility %": None if rs["vol"] is None else round(rs["vol"], 1),
             "Sharpe": None if rs["sharpe"] is None else round(rs["sharpe"], 2),
             "Sortino": None if rs["sortino"] is None else round(rs["sortino"], 2),
             "Calmar": None if rs["calmar"] is None else round(rs["calmar"], 2),
             "Worst fall %": round(dd, 1), "Fall dates": f"{pk:%d %b %Y} → {low:%d %b %Y}",
             "Recovered": f"{rec:%d %b %Y}" if rec is not None else "not yet",
             "Avg days held": None if held is None else round(held),
             "Turnover x/yr": round((totals or {}).get("sold", 0) / avg_val / yrs, 2) if totals and yrs > 0 and avg_val > 0 else None,
             "Charges ₹": round((totals or {}).get("charges", 0)), "Tax ₹": round((totals or {}).get("tax", 0))}
    extra["XIRR %"] = round(xv, 1) if xv is not None else f"n/a ({xerr})"
    if yearly is None:
        row["Yearly %"] = None
    return row, extra, nav


WINDOWS = [("2000–2005", "2000-01-01", "2004-12-31"), ("2005–2010", "2005-01-01", "2009-12-31"),
           ("2010–2015", "2010-01-01", "2014-12-31"), ("2015–2020", "2015-01-01", "2019-12-31"),
           ("2020–2023", "2020-01-01", "2022-12-31"), ("2023–now", "2023-01-01", "2030-12-31"),
           ("2008 crash (Jan 08–Mar 09)", "2008-01-01", "2009-03-31"), ("Covid (Jan–Dec 2020)", "2020-01-01", "2020-12-31"),
           ("2022 fall (Jan–Jun 2022)", "2022-01-01", "2022-06-30")]


def reality_check(bt):
    """C+ backtest next to a REAL fund that follows NSE's Nifty200 Momentum 30 index (a similar momentum
    formula), over the years both exist. The fund's price is real money, with no survivorship bias."""
    mom, navs = bt.get("mom"), bt.get("navs", {})
    cp = navs.get(SHORT.get(TEST_CP, TEST_CP))
    if not mom or cp is None:
        return None
    name, df = mom
    a, b = max(df.index[0], cp.index[0]), min(df.index[-1], cp.index[-1])
    if (b - a).days < 365:
        return None
    nb = navs.get("Nifty 50 fund")
    r = {"From": a.date(), "To": b.date(), "C+ backtest % a year": kc.period_return(cp, a, b),
         f"{short_name(name)} (real Momentum 30 fund) % a year": kc.period_return(df["Close"], a, b),
         "Nifty 50 fund % a year": kc.period_return(nb, a, b) if nb is not None else None}
    return pd.DataFrame([{k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()}])


def robustness_section(bt, valid, cap):
    """Sub-period returns and sensitivity checks for C+. Settings are never tuned on these results."""
    navs = bt.get("navs", {})
    cp = navs.get(SHORT.get(TEST_CP, TEST_CP))
    if cp is None:
        return
    section("science", "Robustness of C+")
    rows = []
    for lab, a, b in WINDOWS:
        r1 = kc.period_return(cp, a, b)
        if r1 is None or (pd.Timestamp(b) < cp.index[0]) or (pd.Timestamp(a) > cp.index[-1]):
            continue
        covered = pd.Timestamp(a) >= cp.index[0] - pd.Timedelta(days=10) and pd.Timestamp(b) <= cp.index[-1] + pd.Timedelta(days=10)
        r2 = kc.period_return(navs["Nifty 50 fund"], a, b) if "Nifty 50 fund" in navs else None
        rows.append({"Period": lab + ("" if covered else " (part)"), "C+ % a year": round(r1, 1),
                     "Nifty 50 fund % a year": None if r2 is None else round(r2, 1)})
    if rows:
        st.caption("Time-weighted return in each period of this test (crash windows are not annualised meaningfully "
                   "when shorter than a year; compare the two columns).")
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    bt["periods"] = pd.DataFrame(rows)
    if bt.get("reality") is not None:
        section("fact_check", "Reality check: a real momentum fund")
        st.dataframe(bt["reality"], width="stretch", hide_index=True)
        st.caption("This fund follows NSE's Nifty200 Momentum 30 index, which uses a formula like C+ (6- and 12-month "
                   "return ÷ volatility, 30 stocks, no market filter). Its price is real money: no survivorship bias, "
                   "fees included, before your tax. "
                   + ("C+ here is after tax, so it is a little handicapped. " if bt.get("tax") else "")
                   + "If C+ is far above the real fund, part of that gap is probably not real.")
    st.caption("Sensitivity: does C+ still work if costs are higher or the settings are a little different? "
               "A strong strategy should not depend on one lucky setting. Results are for checking only; "
               "the app's settings are not changed by them.")
    if st.button("Run sensitivity checks (1–3 minutes)", width="stretch", icon=":material/tune:"):
        with st.spinner("Re-running C+ with different costs and settings..."):
            pit = bt.get("pit")
            data100, nifty, _, _ = load_universe(pit["syms"] if pit else live_syms, bt["period"])
            w = start_index(data100, bt["start"])
            base_mk = market_filter(nifty) if (nifty is not None and use_mf) else None
            add, tx = bt.get("add", 0), bt.get("tax")
            out = []

            def one(label, **kw):
                args = dict(top_n=top_n, slip=slip, market_ok=base_mk)
                args.update(kw)
                r = run_momentum(data100, args["market_ok"], cap, args["top_n"], cost_side, warmup=w, vol_score=True,
                                 tax=tx, monthly_add=add, charges=itemised, slip=args["slip"],
                                 spans=pit["spans"] if pit else None, cover_from=PIT_FROM)
                if r is None:
                    return
                row, extra, _ = perf_row(label, r["equity"], r["trades"], r.get("flows"), r.get("deposits"), cap, add,
                                         r.get("totals"))
                out.append({"Test": label, "Yearly %": row["Yearly %"], "Worst fall %": row["Worst fall %"],
                            "Trades": row["Trades"], "Charges ₹": extra["Charges ₹"]})
            one(f"Baseline ({top_n} stocks, 200-day filter, {slip * 100:.2f}% slippage)")
            for extra_slip in (0.0025, 0.0045):
                one(f"Slippage {extra_slip * 100:.2f}% per side", slip=extra_slip)
            for k in (5, 10, 12):
                if k != top_n:
                    one(f"{k} stocks", top_n=k)
            if nifty is not None:
                for days in (100, 150):
                    one(f"{days}-day market filter", market_ok=market_filter(nifty, days))
                one("No market filter", market_ok=None)
        bt["sens"] = pd.DataFrame(out)
        bt["xlsx"] = bt["pdf"] = bt["robust_files"] = None   # rebuild the reports so they include these results
        st.rerun()
    if bt.get("sens") is not None:
        st.dataframe(bt["sens"], width="stretch", hide_index=True)
        st.caption("If small changes swing the result a lot, trust the strategy less. Higher slippage shows what "
                   "happens when orders fill at worse prices, e.g. in a volatile market.")
        if bt.get("robust_files") is None:
            try:
                bt["robust_files"] = robustness_files(bt)
            except Exception as e:
                bt["robust_files"] = (b"", b"")
                st.caption(f"Download files could not be made: {e}")
        xl, pdf = bt["robust_files"]
        d1, d2 = st.columns(2)
        stamp = datetime.now(IST).strftime("%Y%m%d")
        if xl:
            d1.download_button("Excel", xl, icon=":material/table_view:", width="stretch",
                               file_name=f"kush_robustness_{stamp}.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="rb_xl")
        if pdf:
            d2.download_button("PDF", pdf, icon=":material/picture_as_pdf:", width="stretch",
                               file_name=f"kush_robustness_{stamp}.pdf", mime="application/pdf", key="rb_pdf")
        st.caption("These results are also inside the full Excel / PDF report above.")


def robustness_files(bt):
    """Sensitivity and period results as a small Excel file and a one-page PDF."""
    info = pd.DataFrame([("Data period", bt.get("period_label", "")), ("Starting money (Rs)", bt.get("capital")),
                         ("Added every month (Rs)", bt.get("add", 0)), ("After tax", "Yes" if bt.get("tax") else "No"),
                         ("App version", APP_VERSION), ("Made on", datetime.now(IST).strftime("%d %b %Y, %I:%M %p")),
                         ("Status", data_status(bt))], columns=["Setting", "Value"])
    sens = bt.get("sens", pd.DataFrame())
    per = bt.get("periods", pd.DataFrame())
    xb = io.BytesIO()
    with pd.ExcelWriter(xb, engine="xlsxwriter") as xw:
        info.to_excel(xw, sheet_name="Settings", index=False)
        sens.to_excel(xw, sheet_name="Sensitivity", index=False)
        if len(per):
            per.to_excel(xw, sheet_name="Periods", index=False)
        if bt.get("reality") is not None:
            bt["reality"].to_excel(xw, sheet_name="Reality check", index=False)
        for ws in xw.sheets.values():
            ws.set_column(0, 0, 48)
            ws.set_column(1, 6, 16)
    from reportlab.lib import colors as rl
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    ss = getSampleStyleSheet()

    def table(df):
        data = [[str(c).replace("₹", "Rs") for c in df.columns]] + \
               [[("" if pd.isna(v) else str(v)).replace("₹", "Rs") for v in row] for row in df.values]
        t = Table(data, repeatRows=1)
        t.setStyle(TableStyle([
            ("FONT", (0, 0), (-1, -1), "Helvetica", 8.5), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.5),
            ("BACKGROUND", (0, 0), (-1, 0), rl.HexColor("#0B1B3A")), ("TEXTCOLOR", (0, 0), (-1, 0), rl.white),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [rl.white, rl.HexColor("#F1F5F9")]),
            ("GRID", (0, 0), (-1, -1), 0.25, rl.HexColor("#CBD5E1"))]))
        return t
    story = [Paragraph("Kush Algo Trader - C+ robustness checks", ss["Title"]), table(info), Spacer(1, 6 * mm),
             Paragraph("Sensitivity (same test, one setting changed at a time)", ss["Heading2"]), table(sens)]
    if len(per):
        story += [Spacer(1, 6 * mm), Paragraph("Return in each period (time-weighted, % a year)", ss["Heading2"]),
                  table(per)]
    if bt.get("reality") is not None:
        story += [Spacer(1, 6 * mm), Paragraph("Reality check: real Nifty200 Momentum 30 fund", ss["Heading2"]),
                  table(bt["reality"])]
    story += [Spacer(1, 6 * mm), Paragraph(
        "If small changes swing the result a lot, trust the strategy less. Settings are not tuned on these results. "
        + ("Index lists are real (point-in-time) for every date from Jan 2000."
           if bt.get("pit") else "Results use today's index lists for the past (survivorship bias) and are not validated."),
        ss["BodyText"])]
    pb = io.BytesIO()
    SimpleDocTemplate(pb, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=14 * mm,
                      bottomMargin=14 * mm, title="Kush Algo Trader - robustness").build(story)
    return xb.getvalue(), pb.getvalue()


def start_index(data, start):
    """Position of the first trading day on or after `start` in the backtest's date list (at least 200 days in,
    so the 200-day average exists)."""
    if not data:
        return 200
    dates = pd.DatetimeIndex(sorted(set().union(*[set(d.index) for d in data.values()])))
    return max(200, int(dates.searchsorted(pd.Timestamp(start))))


def page_backtest():
    st.caption("Runs A, B and C on the whole stock list with your money rules and costs, "
               "and compares them with simply holding Nifty 50.")
    choices = ["1 year", "3 years", "5 years", "10 years", "Old test: 2008–2018", "Full test: 2000–2026", "Custom dates"]
    if st.session_state.get("bt_period") not in choices:
        st.session_state["bt_period"] = "10 years"
    period_label = st.selectbox("Data period", choices, key="bt_period")
    yrs = {"1 year": 1, "3 years": 3, "5 years": 5, "10 years": 10}
    if period_label in yrs:
        start, end = today - timedelta(days=round(365.25 * yrs[period_label])), today
    elif period_label.startswith("Old"):
        start, end = datetime(2008, 1, 1).date(), datetime(2018, 12, 31).date()
    elif period_label.startswith("Full"):
        start, end = datetime(2000, 1, 1).date(), today
    else:
        c1, c2 = st.columns(2)
        start = c1.date_input("From", value=today - timedelta(days=365 * 3), min_value=datetime(2000, 1, 1).date(),
                              max_value=today, key="bt_from", format="DD/MM/YYYY")
        end = c2.date_input("To", value=today, min_value=datetime(2000, 1, 1).date(), max_value=today,
                            key="bt_to", format="DD/MM/YYYY")
        if (end - start).days < 90:
            st.warning("Pick at least 3 months between the two dates.")
            return
    # download about 14 extra months before the start, so the 200-day average and the 12-month score are ready on day one
    period = f"{start - timedelta(days=430)}:{end + timedelta(days=1)}"
    with_tax = st.toggle("After tax (C strategies)", value=True, key="bt_tax",
                         help="Pays short-term 20.8% / long-term 13% (above Rs 1.25 lakh a year) capital-gains tax "
                              "from the portfolio each year, and tax on what is still held at the end.")
    monthly_add = int(st.number_input("Add every month in this test (₹)", min_value=0, step=1000,
                                      value=int(st.session_state.get("monthly_add", 0) or 0), key="bt_add",
                                      help="Only for this backtest (what-if). Starts with your Settings value; change it freely to test other amounts. 0 = one-time investment."))
    note = f"Test runs from {start:%d %b %Y} to {end:%d %b %Y}."
    if start.year < 2016:
        note += " Today's stock list on old prices; shares listed later are skipped."
    if start < datetime(2008, 9, 1).date():
        note += " Before Sept 2007 Sensex stands in for Nifty 50 (Yahoo has no older Nifty data)."
    st.caption(note)
    if st.button("Run all backtests", type="primary", width="stretch", icon=":material/play_arrow:"):
        st.session_state["data_fixed"] = []
        with st.spinner("Downloading data and simulating... this can take 1–3 minutes"):
            u50, u100 = pit_universe("n50", start, end), pit_universe("n100", start, end)
            data, nifty, mk, failed = load_universe(u50[0] if u50 else symbols, period)
            w = start_index(data, start)
            # A / B have no index-membership rule: they stay on today's Nifty 50 list (comparison only)
            data_ab = {k: v for k, v in data.items() if short_name(k) in set(symbols)} if u50 else data
            results = {} if monthly_add else {
                STRATS[0]: run_backtest(data_ab, mk, capital, risk, max_pos, daily_limit, atr_mult, rr, cost_side,
                                        exit_mode="target", warmup=start_index(data_ab, start)),
                STRATS[1]: run_backtest(data_ab, mk, capital, risk, max_pos, daily_limit, atr_mult, rr, cost_side,
                                        exit_mode="trail", trail_mult=trail_mult, warmup=start_index(data_ab, start)),
            }
            results[STRATS[2]] = run_momentum(data, mk, capital, 5, cost_side, warmup=w, tax=with_tax,
                                              monthly_add=monthly_add, charges=itemised, slip=slip,
                                              spans=u50[1] if u50 else None, cover_from=PIT_FROM)
            data100, _, _, failed100 = load_universe(u100[0] if u100 else live_syms, period)
            w100 = start_index(data100, start)
            results[TEST_CP] = run_momentum(data100, mk, capital, top_n, cost_side, warmup=w100,
                                            vol_score=True, tax=with_tax, monthly_add=monthly_add,
                                            charges=itemised, slip=slip,
                                            spans=u100[1] if u100 else None, cover_from=PIT_FROM)
            failed = sorted(set(failed) | set(failed100))
            pit = None
            if u100 and results[TEST_CP] is not None:
                cov, miss = pit_coverage(u100[1], data100, results[TEST_CP]["equity"].index)
                pit = {"coverage": cov, "missing": miss, "syms": u100[0], "spans": u100[1]}
        st.session_state.bt = {"results": results, "nifty": nifty, "failed": failed, "capital": capital,
                               "add": monthly_add, "tax": with_tax, "period_label": period_label, "xlsx": None,
                               "period": period, "start": start, "pit": pit, "mom": st.session_state.get("mom_etf")}
    bt = st.session_state.get("bt")
    if not (bt and "results" in bt):
        return
    results, cap, nifty = bt["results"], bt["capital"], bt["nifty"]
    valid = {k: v for k, v in results.items() if v is not None}
    if not valid:
        st.error("Not enough data to run the backtest. Try a longer period.")
        return
    first = next(iter(valid.values()))["equity"]
    rows, extras, navs, chart = [], [], {}, pd.DataFrame(index=first.index)
    add = bt.get("add", 0)
    for name, r in valid.items():
        row, extra, nav = perf_row(SHORT[name], r["equity"], r["trades"], r.get("flows"), r.get("deposits"), cap, add,
                                   r.get("totals"))
        rows.append(row)
        extras.append(extra)
        navs[SHORT[name]] = nav
        chart[name] = r["equity"]
    bench, blabel = benchmark_series(nifty, first.index)
    if bench is not None:
        bval, bflows, bdep = bench_with_money(bench, add, cap, bt.get("tax"))
        row, extra, nav = perf_row("Nifty 50 fund", bval, pd.DataFrame(), bflows, bdep, cap, add)
        rows.append(row)
        extras.append(extra)
        navs["Nifty 50 fund"] = nav
        chart["Nifty 50 buy & hold"] = bval
    bt["extras"], bt["navs"], bt["blabel"] = extras, navs, blabel
    bt["reality"] = reality_check(bt)
    comp = pd.DataFrame(rows).sort_values("Yearly %", ascending=False, na_position="last").reset_index(drop=True)
    comp["Ending ₹"] = comp["Ending ₹"].map(lambda v: f"{v:,.0f}")
    best = comp.iloc[0]

    section("emoji_events", "Result")
    st.caption(f"Test period: {first.index[0]:%d %b %Y} to {first.index[-1]:%d %b %Y}")
    tiles([
        ("emoji_events", "Best strategy", best["Strategy"].split(". ")[-1], f"{best['Yearly %']}% a year", "good"),
        ("trending_down", "Its worst fall", f"{best['Worst fall %']}%", "from a peak", "bad"),
    ])
    if add:
        months = sum(1 for k, d in enumerate(first.index[:-1]) if first.index[k + 1].month != d.month)
        st.caption(f"Money put in: {money(cap)} at the start + {money(add)} × {months} months = "
                   f"{money(cap + add * months)}. 'Yearly %' here is XIRR (the real yearly return on all that money). "
                   "Nifty 50 row = index fund with the same monthly money (tax only at the end). "
                   "Worst fall is softened a little by the new money coming in.")
    pit = bt.get("pit")
    if not pit:
        status("info", "warning", "<b>Unverified, likely too high:</b> the test uses today's Nifty 50 / Nifty 100 lists for "
               "past years (survivorship bias). Companies that later dropped out are missing, which research puts at "
               "roughly 2–5% a year of extra return. Turn on 'Real index lists' in Settings.")
    elif pd.Timestamp(bt["start"]) >= pd.Timestamp(PIT_FROM):
        status("good", "verified", f"<b>Real index lists:</b> each month C and C+ choose only from the stocks that were "
               f"really in Nifty 50 / Nifty 100 on that date, including companies that later dropped out. "
               f"Price data found for {pit['coverage']}% of members."
               + (" Many old companies (merged or delisted long ago) have no free price data and could not be "
                  "picked, so the early years are less certain." if (pit.get("coverage") or 100) < 95 else ""))
    else:
        status("info", "warning", f"<b>Partly verified:</b> real Nifty 50 / Nifty 100 members from Jan 2000; "
               f"before that the Jan 2000 list is used. "
               f"Price data found for {pit['coverage']}% of members.")
    if pit and pit.get("missing"):
        st.caption("Members with no price data on Yahoo (merged or delisted, so they could not be picked): "
                   + ", ".join(pit["missing"]))
    st.dataframe(comp, width="stretch", hide_index=True)
    st.caption(f"Nifty 50 fund = {blabel}, same money and dates, tax only when sold at the end. "
               + ("Yearly % = XIRR on all money put in. " if add else "Yearly % = CAGR. ")
               + "Worst fall uses time-weighted values, so new money cannot hide a fall.")
    with st.expander("Risk and return details (all strategies)"):
        ex = pd.DataFrame(extras).set_index("Strategy").T
        st.dataframe(ex.astype(str), width="stretch")
        st.caption("Time-weighted % = return of the strategy itself, ignoring when money was added. XIRR = your own "
                   "yearly return on the dated deposits. Sharpe and Sortino use a 6.5% risk-free rate. "
                   "Turnover = shares sold per year ÷ average portfolio value.")
    chk = [c for r in valid.values() for c in r.get("checks", [])]
    if chk:
        status("bad", "error", "Accounting checks found problems: " + "; ".join(chk[:5]))
    st.line_chart(chart, height=320, color=[LINE_COLORS.get(c, "#64748B") for c in chart.columns])

    if bt.get("xlsx") is None:
        info = {"Data period": bt.get("period_label", ""),
                "Test period": f"{first.index[0]:%d %b %Y} to {first.index[-1]:%d %b %Y}",
                "Starting money (Rs)": cap, "Added every month (Rs)": add,
                "After tax": "Yes - Indian capital-gains rules by sale date, losses set off" if bt.get("tax") else "No",
                "C+ stocks held": top_n, "Market filter": "On (Nifty 50 above 200-day average)" if use_mf else "Off",
                "Costs (C / C+)": (f"Itemised Zerodha charges + {slip * 100:.2f}% slippage per side" if itemised
                                   else f"Flat {cost_side * 100:.2f}% per side"),
                "Benchmark": bt.get("blabel", ""),
                "Data source": "Yahoo Finance (free, unofficial), cleaned for spikes and unadjusted splits",
                "Strategy / app version": f"C+ (6+12-month return / volatility), app v{APP_VERSION}",
                "Run ID": datetime.now(IST).strftime("%Y%m%d-%H%M%S"),
                "Yearly % means": "XIRR (money added monthly)" if add else "CAGR",
                "Made on": datetime.now(IST).strftime("%d %b %Y, %I:%M %p"),
                "Index lists": ("Point-in-time: real Nifty 50 / Nifty 100 members on each date. 2015-2026 from "
                                "marketcalls/india-index-pit-universe; 2000-2014 rebuilt from NSE index press releases "
                                "(checked against NSE's CNX 100 list of Dec 2005 and a Nifty 50 weights dataset 2008-2014)"
                                if pit else "Today's lists for all years"),
                "Status": data_status(bt)}
        try:
            bt["xlsx"] = backtest_report(comp, chart, valid, nifty, info)
        except Exception as e:
            bt["xlsx"] = b""
            st.caption(f"Excel report could not be made: {e}")
        try:
            bt["pdf"] = backtest_pdf(comp, chart, valid, info)
        except Exception as e:
            bt["pdf"] = b""
            st.caption(f"PDF report could not be made: {e}")
    d1, d2 = st.columns(2)
    if bt["xlsx"]:
        d1.download_button("Excel report", bt["xlsx"], icon=":material/table_view:", width="stretch",
                           file_name=f"kush_backtest_{first.index[0]:%Y}-{first.index[-1]:%Y}.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    if bt.get("pdf"):
        d2.download_button("PDF report", bt["pdf"], icon=":material/picture_as_pdf:", width="stretch",
                           file_name=f"kush_backtest_{first.index[0]:%Y}-{first.index[-1]:%Y}.pdf",
                           mime="application/pdf")
    if bt["xlsx"] or bt.get("pdf"):
        st.caption("Full result: settings, results, charts, year-by-year returns and every trade. "
                   "Excel also has daily and month-end values for your own analysis.")

    robustness_section(bt, valid, cap)
    if st.session_state.get("data_quality"):
        with st.expander("Data quality"):
            dq = pd.DataFrame(st.session_state["data_quality"]).sort_values("From", ascending=False)
            st.dataframe(dq, width="stretch", hide_index=True)
            st.caption("Source: Yahoo Finance (free, unofficial; prices adjusted for splits and dividends). "
                       "'Cleaned' = one-day spikes, unadjusted splits or bad opens were fixed. "
                       "Missing % compares trading days found with weekdays in the range (holidays make it ~4%).")
    pick = st.selectbox("See details of", list(valid.keys()), index=len(valid) - 1)
    show_details(valid[pick], cap, nifty)
    st.caption("Limitations: " + ("merged / delisted companies missing on "
               "Yahoo cannot be picked; " if bt.get("pit") else "today's Nifty 50 / Nifty 100 lists are used for the past "
               "(survivorship bias); ") + "Yahoo prices "
               "are adjusted for dividends and splits; orders are assumed to fill at the next open plus slippage "
               "(no circuit limits or partial fills); A/B use a flat cost. Past results do not guarantee future results.")
    if bt["failed"]:
        st.caption("Could not load: " + ", ".join(bt["failed"]))
    if st.session_state.get("data_fixed"):
        st.caption("Bad Yahoo prices cleaned for: " + ", ".join(st.session_state["data_fixed"]))


def nav_frame(chart):
    """Time-weighted unit values for each column of the value chart (deposits removed)."""
    navs = (st.session_state.get("bt") or {}).get("navs", {})
    out = {}
    for c in chart.columns:
        key = "Nifty 50 fund" if c == "Nifty 50 buy & hold" else SHORT.get(c, c)
        out[c] = navs.get(key, chart[c] / chart[c].iloc[0]).reindex(chart.index)
    return pd.DataFrame(out)


def extra_tables(valid):
    bt = st.session_state.get("bt") or {}
    ex = pd.DataFrame(bt.get("extras", []))
    taxes = [r["tax_log"].assign(Strategy=SHORT[k]) for k, r in valid.items()
             if r.get("tax_log") is not None and len(r["tax_log"])]
    sel = next((r["selections"] for k, r in valid.items() if k == TEST_CP and r.get("selections") is not None), None)
    return ex, (pd.concat(taxes, ignore_index=True) if taxes else pd.DataFrame()), sel


def backtest_report(comp, chart, valid, nifty, info):
    """Full backtest result as one Excel file: settings, summary, equity curves, drawdowns, yearly returns,
    month-end values, every trade and the positions still open, with charts."""
    buf = io.BytesIO()
    eq = chart.copy()
    eq.index = pd.to_datetime(eq.index).date
    eq.index.name = "Date"
    navf = nav_frame(chart)
    dd = (navf / navf.cummax() - 1) * 100
    dd.index = eq.index
    yearly = pd.DataFrame({c: kc.yearly_returns(navf[c].dropna()).round(2) for c in navf.columns})
    yearly.index = yearly.index.astype(int)
    yearly.index.name = "Year"
    monthly = chart.groupby([chart.index.year, chart.index.month]).last()
    monthly.index = [f"{y}-{m:02d}" for y, m in monthly.index]
    monthly.index.name = "Month"
    trades = [r["trades"].assign(Strategy=SHORT[k]) for k, r in valid.items() if r["trades"] is not None and len(r["trades"])]
    trades = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame()
    if len(trades):
        trades = trades[["Strategy"] + [c for c in trades.columns if c != "Strategy"]]
    opens = [r["open"].assign(Strategy=SHORT[k]) for k, r in valid.items() if r["open"] is not None and len(r["open"])]
    opens = pd.concat(opens, ignore_index=True) if opens else pd.DataFrame()
    settings = pd.DataFrame(list(info.items()), columns=["Setting", "Value"])
    comp = comp.copy()
    comp["Ending ₹"] = pd.to_numeric(comp["Ending ₹"].astype(str).str.replace(",", ""), errors="coerce").round(0)

    with pd.ExcelWriter(buf, engine="xlsxwriter", datetime_format="dd mmm yyyy", date_format="dd mmm yyyy") as xw:
        wb = xw.book
        bold = wb.add_format({"bold": True, "font_size": 14})
        settings.to_excel(xw, sheet_name="Summary", index=False, startrow=2)
        comp.to_excel(xw, sheet_name="Summary", index=False, startrow=len(settings) + 5)
        ws = xw.sheets["Summary"]
        ws.write(0, 0, "Kush Algo Trader - backtest report", bold)
        ws.set_column(0, 0, 34)
        ws.set_column(1, 5, 16)
        ws.set_column(3, 3, 16, wb.add_format({"num_format": "#,##0"}))
        eq.to_excel(xw, sheet_name="Equity")
        dd.round(2).to_excel(xw, sheet_name="Drawdown %")
        yearly.to_excel(xw, sheet_name="Yearly %")
        monthly.round(0).to_excel(xw, sheet_name="Month-end values")
        (trades if len(trades) else pd.DataFrame({"Note": ["No closed trades"]})).to_excel(xw, sheet_name="Trades", index=False)
        (opens if len(opens) else pd.DataFrame({"Note": ["Nothing open at the end"]})).to_excel(xw, sheet_name="Open at end", index=False)
        ex, taxes, sel = extra_tables(valid)
        if len(ex):
            ex.set_index("Strategy").T.astype(str).to_excel(xw, sheet_name="Risk & return")
        if len(taxes):
            taxes.to_excel(xw, sheet_name="Tax by year", index=False)
        if sel is not None and len(sel):
            sel.to_excel(xw, sheet_name="C+ selections", index=False)
        bt_ = st.session_state.get("bt") or {}
        if bt_.get("sens") is not None:
            bt_["sens"].to_excel(xw, sheet_name="Sensitivity", index=False)
        if bt_.get("reality") is not None:
            bt_["reality"].to_excel(xw, sheet_name="Reality check", index=False)
        if (bt_.get("pit") or {}).get("missing"):
            pd.DataFrame({"Member with no Yahoo prices": bt_["pit"]["missing"]}).to_excel(
                xw, sheet_name="Missing members", index=False)
        if st.session_state.get("data_quality"):
            pd.DataFrame(st.session_state["data_quality"]).to_excel(xw, sheet_name="Data quality", index=False)
        for name in ["Equity", "Drawdown %", "Month-end values", "Yearly %", "Trades", "Open at end"]:
            xw.sheets[name].set_column(0, 0, 14)
            xw.sheets[name].set_column(1, 12, 16, wb.add_format({"num_format": "#,##0"}) if name == "Equity" else None)
            xw.sheets[name].freeze_panes(1, 1)
        n = len(eq)
        colors = [LINE_COLORS.get(c, "#64748B") for c in chart.columns]

        def line_chart(sheet, title, ytitle, rows):
            ch = wb.add_chart({"type": "line"})
            for k, c in enumerate(chart.columns):
                ch.add_series({"name": [sheet, 0, k + 1], "categories": [sheet, 1, 0, rows, 0],
                               "values": [sheet, 1, k + 1, rows, k + 1], "line": {"width": 1.5, "color": colors[k]}})
            ch.set_title({"name": title})
            ch.set_y_axis({"name": ytitle, "major_gridlines": {"visible": True, "line": {"color": "#E5E7EB"}}})
            ch.set_x_axis({"date_axis": True, "num_format": "yyyy"})
            ch.set_legend({"position": "bottom"})
            ch.set_size({"width": 900, "height": 420})
            return ch
        top = len(settings) + len(comp) + 9
        ws.insert_chart(top, 0, line_chart("Equity", "Portfolio value (Rs)", "Rs", n))
        ws.insert_chart(top + 22, 0, line_chart("Drawdown %", "Fall from the last peak (%)", "%", n))
        yc = wb.add_chart({"type": "column"})
        for k, c in enumerate(yearly.columns):
            yc.add_series({"name": ["Yearly %", 0, k + 1], "categories": ["Yearly %", 1, 0, len(yearly), 0],
                           "values": ["Yearly %", 1, k + 1, len(yearly), k + 1], "fill": {"color": colors[k]}})
        yc.set_title({"name": "Return by year (%)"})
        yc.set_legend({"position": "bottom"})
        yc.set_size({"width": 900, "height": 420})
        ws.insert_chart(top + 44, 0, yc)
    return buf.getvalue()


def backtest_pdf(comp, chart, valid, info):
    """The same backtest result as a printable PDF: settings, results, three charts, year-by-year returns,
    every trade and the positions still open."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from reportlab.lib import colors as rl
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

    def clean(v):
        return str(v).replace("₹", "Rs")

    names = {c: SHORT.get(c, c.replace(" buy & hold", "")) for c in chart.columns}
    cols = [LINE_COLORS.get(c, "#64748B") for c in chart.columns]

    def fig_img(fig, h_mm=85):
        b = io.BytesIO()
        fig.savefig(b, format="png", dpi=160, bbox_inches="tight")
        plt.close(fig)
        b.seek(0)
        return Image(b, width=180 * mm, height=h_mm * mm)

    def style_ax(ax, title):
        ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
        ax.grid(alpha=0.25)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper left")

    fig, ax = plt.subplots(figsize=(9, 4.2))
    for c, col in zip(chart.columns, cols):
        ax.plot(chart.index, chart[c], color=col, lw=1.3, label=names[c])
    if chart.max().max() / max(chart.min().min(), 1) > 20:
        ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    style_ax(ax, "Portfolio value (Rs)")
    img_eq = fig_img(fig)

    navf = nav_frame(chart)
    dd = (navf / navf.cummax() - 1) * 100
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for c, col in zip(chart.columns, cols):
        ax.plot(dd.index, dd[c], color=col, lw=1.1, label=names[c])
    style_ax(ax, "Fall from the last peak (%)")
    img_dd = fig_img(fig, 72)

    yearly = pd.DataFrame({names[c]: kc.yearly_returns(navf[c].dropna()).round(1) for c in navf.columns})
    fig, ax = plt.subplots(figsize=(9, 3.8))
    w = 0.8 / max(len(yearly.columns), 1)
    x = np.arange(len(yearly))
    for k, (c, col) in enumerate(zip(yearly.columns, cols)):
        ax.bar(x + k * w - 0.4 + w / 2, yearly[c].fillna(0), width=w, color=col, label=c)
    ax.set_xticks(x)
    ax.set_xticklabels(yearly.index, rotation=90, fontsize=7)
    ax.axhline(0, color="#334155", lw=0.8)
    style_ax(ax, "Return by year (%)")
    img_yr = fig_img(fig, 76)

    ss = getSampleStyleSheet()
    h1, h2, body = ss["Title"], ss["Heading2"], ss["BodyText"]
    small = ss["BodyText"].clone("small", fontSize=7.5, leading=9)

    def table(df, font=8, widths=None):
        data = [[clean(c) for c in df.columns]] + [[clean("" if pd.isna(v) else v) for v in row] for row in df.values]
        t = Table(data, repeatRows=1, colWidths=widths)
        t.setStyle(TableStyle([
            ("FONT", (0, 0), (-1, -1), "Helvetica", font), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", font),
            ("BACKGROUND", (0, 0), (-1, 0), rl.HexColor("#0B1B3A")), ("TEXTCOLOR", (0, 0), (-1, 0), rl.white),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [rl.white, rl.HexColor("#F1F5F9")]),
            ("GRID", (0, 0), (-1, -1), 0.25, rl.HexColor("#CBD5E1")),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ]))
        return t

    story = [Paragraph("Kush Algo Trader - backtest report", h1)]
    story += [table(pd.DataFrame(list(info.items()), columns=["Setting", "Value"]), 8, [62 * mm, 118 * mm]), Spacer(1, 6 * mm)]
    story += [Paragraph("Result", h2), table(comp, 8.5), Spacer(1, 2 * mm), Paragraph(
        info.get("Status", "") + ". Yearly % = XIRR when money is added monthly, otherwise CAGR. Worst fall and year-by-year "
        "returns are time-weighted (deposits removed).", small), Spacer(1, 3 * mm), img_eq]
    ex, taxes, sel = extra_tables(valid)
    if len(ex):
        story += [PageBreak(), Paragraph("Risk and return details", h2),
                  table(ex.set_index("Strategy").T.reset_index().rename(columns={"index": ""}).astype(str), 7)]
    if len(taxes):
        story += [Spacer(1, 4 * mm), Paragraph("Tax by financial year", h2), table(taxes, 7)]
    bt_ = st.session_state.get("bt") or {}
    if bt_.get("sens") is not None:
        story += [Spacer(1, 4 * mm), Paragraph("Sensitivity checks (C+)", h2), table(bt_["sens"], 7.5)]
    if bt_.get("reality") is not None:
        story += [Spacer(1, 4 * mm), Paragraph("Reality check: real Nifty200 Momentum 30 fund", h2),
                  table(bt_["reality"], 7.5), Paragraph(
                      "The fund's price is real money (no survivorship bias, fees included, before tax).", small)]
    if (bt_.get("pit") or {}).get("missing"):
        story += [Spacer(1, 2 * mm), Paragraph("Index members with no Yahoo prices (could not be picked): "
                                               + ", ".join(bt_["pit"]["missing"]), small)]
    story += [PageBreak(), img_dd, Spacer(1, 4 * mm), img_yr, PageBreak()]
    yt = yearly.reset_index().rename(columns={"index": "Year"})
    yt.columns = ["Year"] + list(yearly.columns)
    yt["Year"] = yt["Year"].astype(int).astype(str)
    story += [Paragraph("Return by year (%)", h2), table(yt, 8)]
    for k, r in valid.items():
        tr = r.get("trades")
        if tr is not None and len(tr):
            story += [PageBreak(), Paragraph(f"Trades: {SHORT[k]} ({len(tr)})", h2), table(tr, 6.5)]
    opens = [r["open"].assign(Strategy=SHORT[k]) for k, r in valid.items() if r.get("open") is not None and len(r["open"])]
    if opens:
        od = pd.concat(opens, ignore_index=True)
        od = od[["Strategy"] + [c for c in od.columns if c != "Strategy"]]
        story += [PageBreak(), Paragraph("Still open at the end", h2), table(od, 7)]
    story += [Spacer(1, 6 * mm), Paragraph(
        "Limitations: " + ("merged / delisted companies missing on Yahoo "
        "cannot be picked; " if (st.session_state.get("bt") or {}).get("pit") else
        "today's Nifty 50 / Nifty 100 lists are used for the past (survivorship bias); ") + "dividend- and "
        "split-adjusted Yahoo prices (free, unofficial); orders fill at the next open plus slippage (no circuit limits "
        "or partial fills); tax rules by sale date without surcharge or grandfathering. Past results do not guarantee "
        "future results. Paper / research only, not investment advice.", small)]

    def footer(cv, doc):
        cv.setFont("Helvetica", 7)
        cv.setFillColor(rl.HexColor("#64748B"))
        cv.drawString(15 * mm, 8 * mm, f"Kush Algo Trader v{APP_VERSION}")
        cv.drawRightString(195 * mm, 8 * mm, f"Page {doc.page}")
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=14 * mm, bottomMargin=14 * mm,
                      title="Kush Algo Trader - backtest report").build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


# =================================== PAPER ===================================
def page_paper():
    with st.spinner("Loading prices..."):
        data, _, _, _ = load_universe(live_syms, "2y")
    paper = st.session_state.paper
    ps = paper_summary(data)
    today_pl = sum(float(t["P/L (₹)"] or 0) for t in paper
                   if t["Status"] == "Closed" and str(t["Exit date"]) == str(today))
    tiles([
        ("account_balance_wallet", "Invested", money(ps["invested"]), f"{ps['n_open']} open", ""),
        ("show_chart", "Open P/L", money(ps["open_pl"], signed=True), "at last close", tone(ps["open_pl"])),
        ("savings", "Booked P/L", money(ps["realized"], signed=True), "all closed trades", tone(ps["realized"])),
        ("today", "Booked today", money(today_pl, signed=True), str(today), tone(today_pl)),
    ])
    if today_pl <= -daily_limit:
        status("bad", "block", f"Daily loss limit of {money(daily_limit)} reached. No new trades today.")

    open_trades = [t for t in paper if t["Status"] == "Open"]
    if open_trades:
        section("inventory_2", "Open positions")
        rows = []
        for t in open_trades:
            px = last_price(data, t["Symbol"])
            pl = t["Qty"] * (px - t["Entry ₹"]) if px else None
            rows.append({"#": t["ID"], "Strategy": t.get("Strategy", "Manual"), "Symbol": t["Symbol"], "Qty": t["Qty"],
                         "Entry ₹": t["Entry ₹"], "Last ₹": round(px, 2) if px else None,
                         "P/L ₹": round(pl, 2) if pl is not None else None,
                         "Stop ₹": t.get("Stop-loss ₹"), "Target ₹": t.get("Target ₹")})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        with st.form("close_paper"):
            st.markdown("**Close a position**")
            labels = {t["ID"]: f"#{t['ID']} {t['Symbol']} × {t['Qty']} @ ₹{t['Entry ₹']}" for t in open_trades}
            c_id = st.selectbox("Position", list(labels.keys()), format_func=lambda x: labels[x])
            c_px = st.number_input("Exit price ₹ (leave empty to use last close)", min_value=0.0, value=None, step=0.05)
            if st.form_submit_button("Close position", width="stretch", icon=":material/check_circle:"):
                for t in paper:
                    if t["ID"] == c_id:
                        px = c_px if c_px else last_price(data, t["Symbol"])
                        if not px:
                            st.error("No price found. Enter the exit price.")
                            break
                        t["Status"], t["Exit date"], t["Exit ₹"] = "Closed", str(today), round(px, 2)
                        t["P/L (₹)"] = round((px - t["Entry ₹"]) * t["Qty"], 2)
                        st.rerun()

        odd = split_warnings(data, open_trades)
        if odd:
            status("bad", "call_split", "Price is now less than half or more than double the entry for <b>"
                   + ", ".join(odd) + "</b>. If the company did a split, bonus or demerger, adjust it below.")
        with st.expander("Adjust for split / bonus"):
            st.caption("Example: a 1-to-5 split or a 4:1 bonus gives 5 shares for every 1 share, so enter 5. "
                       "Quantity is multiplied and the entry price divided, so your money stays the same.")
            labels_sp = {t["ID"]: f"#{t['ID']} {t['Symbol']} × {t['Qty']} @ ₹{t['Entry ₹']}" for t in open_trades}
            sp_id = st.selectbox("Position", list(labels_sp.keys()), format_func=lambda x: labels_sp[x], key="sp_id")
            sp_r = st.number_input("New shares for every 1 old share", min_value=0.01, value=2.0, step=0.5, key="sp_r")
            if st.button("Adjust", width="stretch", icon=":material/call_split:"):
                for t in paper:
                    if t["ID"] == sp_id:
                        t["Qty"] = int(round(t["Qty"] * sp_r))
                        t["Entry ₹"] = round(t["Entry ₹"] / sp_r, 2)
                st.toast("Position adjusted")
                st.rerun()

        with st.expander("Remove an entry added by mistake"):
            st.caption("This deletes the entry completely (no profit or loss is booked). "
                       "Use it only for entries that should never have been recorded.")
            labels_rm = {t["ID"]: f"#{t['ID']} {t['Symbol']} × {t['Qty']} @ ₹{t['Entry ₹']} ({t['Date']})" for t in open_trades}
            rm_ids = st.multiselect("Entries to remove", list(labels_rm.keys()), format_func=lambda x: labels_rm[x])
            sure = st.checkbox("Yes, remove the selected entries")
            if st.button("Remove", width="stretch", icon=":material/delete:", disabled=not (rm_ids and sure)):
                st.session_state.paper = [t for t in paper if t["ID"] not in set(rm_ids)]
                st.toast(f"{len(rm_ids)} entr{'y' if len(rm_ids) == 1 else 'ies'} removed")
                st.rerun()

    tv = tax_view(paper)
    if not tv.empty:
        with st.expander("Tax view (booked profit by financial year)"):
            st.dataframe(tv, width="stretch", hide_index=True)
            st.caption("Short-term = held up to 1 year (20% + cess). Long-term = more than 1 year (12.5% + cess, "
                       "first ₹1.25 lakh a year free). Rough guide for paper trades; for real trades use your "
                       "broker's tax P&L report and a CA.")

    with st.form("add_paper", clear_on_submit=True):
        st.markdown("**Add a position**")
        f1, f2 = st.columns(2)
        f_sym = f1.text_input("Symbol")
        f_strat = f2.selectbox("Strategy", ["C", "A", "B", "Manual"])
        f3, f4 = st.columns(2)
        f_qty = f3.number_input("Qty", min_value=1, value=1, step=1)
        f_entry = f4.number_input("Entry ₹ (empty = last close)", min_value=0.0, value=None, step=0.05)
        f5, f6 = st.columns(2)
        f_stop = f5.number_input("Stop-loss ₹ (optional)", min_value=0.0, value=None, step=0.05)
        f_target = f6.number_input("Target ₹ (optional)", min_value=0.0, value=None, step=0.05)
        if st.form_submit_button("Add position", type="primary", width="stretch", icon=":material/add:"):
            entry = f_entry if f_entry else (last_price(data, f_sym) if f_sym else None)
            if not f_sym or not entry:
                st.error("Enter a valid symbol (and entry price if it is not a Nifty 50 stock).")
            elif (f_stop and f_stop >= entry) or (f_target and f_target <= entry):
                st.error("Stop-loss must be below entry and target above entry.")
            else:
                if f_stop and (entry - f_stop) * f_qty > risk:
                    st.warning(f"Planned risk {money((entry - f_stop) * f_qty)} is more than your {money(risk)} rule.")
                add_paper(f_sym, f_qty, entry, f_stop, f_target, f_strat)
                st.toast("Position added")
                st.rerun()

    closed = [t for t in paper if t["Status"] == "Closed"]
    if closed:
        with st.expander(f"Closed trades ({len(closed)})"):
            st.dataframe(pd.DataFrame(closed), width="stretch", hide_index=True)

    section("save", "Save your log")
    if gh_cfg() and st.session_state.get("_gh_ok"):
        t = st.session_state.get("_gh_time")
        status("good", "cloud_done", "Saved permanently. Your log and settings load automatically every time you "
               "open the app" + (f" (last saved {t})." if t else "."))
    elif gh_cfg():
        status("bad", "cloud_off", "Could not reach the saved log. Changes are NOT being saved right now. "
               "Close and reopen the app. Error: " + str(st.session_state.get("_gh_err", ""))[:120])
    else:
        status("info", "info", "Permanent saving is not set up yet. Until then the log is kept only in this page's "
               "web address, so keep a CSV backup.")
    if paper:
        st.download_button("Download paper log", pd.DataFrame(paper).to_csv(index=False).encode("utf-8"),
                           file_name="kush_paper_trades.csv", mime="text/csv", width="stretch", icon=":material/download:")
    up = st.file_uploader("Load a saved log (CSV)", type=["csv"])
    if up is not None and st.button("Load this file", width="stretch", icon=":material/upload:"):
        try:
            df_up = pd.read_csv(up, keep_default_na=False)
            need = ["ID", "Date", "Symbol", "Qty", "Entry ₹", "Stop-loss ₹", "Target ₹", "Status", "Exit date", "Exit ₹", "P/L (₹)"]
            if not set(need).issubset(df_up.columns):
                st.error("This is not a Kush paper log file.")
            else:
                def num(v):
                    v = str(v).strip()
                    return float(v) if v not in ("", "None", "nan") else None
                recs = []
                for r in df_up.to_dict("records"):
                    recs.append({
                        "ID": int(r["ID"]), "Date": str(r["Date"]), "Strategy": str(r.get("Strategy", "") or "Manual"),
                        "Symbol": str(r["Symbol"]), "Qty": int(r["Qty"]), "Entry ₹": num(r["Entry ₹"]),
                        "Stop-loss ₹": num(r["Stop-loss ₹"]), "Target ₹": num(r["Target ₹"]), "Status": str(r["Status"]),
                        "Exit date": "" if str(r["Exit date"]) in ("None", "nan") else str(r["Exit date"]),
                        "Exit ₹": num(r["Exit ₹"]), "P/L (₹)": num(r["P/L (₹)"]),
                    })
                st.session_state.paper = recs
                st.toast(f"Loaded {len(recs)} trades")
                st.rerun()
        except Exception as e:
            st.error(f"Could not read the file: {e}")


# =================================== STOCK ===================================


# ================================ CHART (Stock page) ================================
CHART_TF = {  # label: (yahoo interval, period, intraday?)
    "5m": ("5m", "30d", True), "15m": ("15m", "60d", True), "30m": ("30m", "60d", True), "1h": ("60m", "1y", True),
    "1D": ("1d", "2y", False), "1W": ("1wk", "10y", False), "1M": ("1mo", "max", False),
}
CHART_IND = ["EMA 20", "EMA 50", "EMA 200", "VWAP", "Volume", "RSI", "MACD"]
LWC_URL = "https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"


@st.cache_data(ttl=300, show_spinner=False)
def fetch_chart(yf_symbol, interval, period):
    """OHLCV for the chart. Intraday times are in IST. Returns an empty frame on failure."""
    try:
        h = yf.Ticker(yf_symbol).history(period=period, interval=interval, auto_adjust=False)
    except Exception:
        return pd.DataFrame()
    if h is None or h.empty:
        return pd.DataFrame()
    idx = pd.to_datetime(h.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)
    out = pd.DataFrame({c: pd.to_numeric(h[c], errors="coerce") for c in ["Open", "High", "Low", "Close", "Volume"]})
    out.index = idx
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    out = out[(out[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    return out[~out.index.duplicated(keep="last")].sort_index()


def chart_indicators(df, intraday):
    d = df.copy()
    c = d["Close"]
    for n in (20, 50, 200):
        e = c.ewm(span=n, adjust=False).mean()
        e.iloc[: n - 1] = np.nan          # hide until there is enough history
        d[f"EMA{n}"] = e
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    d["RSI"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    d.loc[(dn == 0) & up.notna(), "RSI"] = 100
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    sig = macd.ewm(span=9, adjust=False).mean()
    d["MACD"], d["SIGNAL"], d["HIST"] = macd, sig, macd - sig
    d.loc[d.index[:33], ["MACD", "SIGNAL", "HIST"]] = np.nan
    d["VWAP"] = np.nan
    vol = d["Volume"].fillna(0)
    if intraday and vol.sum() > 0:
        tp = (d["High"] + d["Low"] + d["Close"]) / 3
        day = d.index.normalize()
        cum_v = vol.groupby(day).cumsum()
        d["VWAP"] = ((tp * vol).groupby(day).cumsum() / cum_v.replace(0, np.nan))
    return d


def chart_payload(d, intraday, show, max_bars=1500):
    d = d.tail(max_bars)
    if intraday:   # show Indian times on the axis (the chart library draws in UTC)
        times = [int((pd.Timestamp(t) - pd.Timestamp("1970-01-01")).total_seconds()) for t in d.index]
    else:
        times = [pd.Timestamp(t).strftime("%Y-%m-%d") for t in d.index]

    def line(col):
        return [{"time": t} if pd.isna(v) else {"time": t, "value": round(float(v), 4)} for t, v in zip(times, d[col])]

    candles = [{"time": t, "open": round(float(o), 2), "high": round(float(h), 2), "low": round(float(l), 2),
                "close": round(float(c), 2)} for t, o, h, l, c in zip(times, d["Open"], d["High"], d["Low"], d["Close"])]
    vols = [{"time": t, "value": float(v) if pd.notna(v) else 0.0,
             "color": "rgba(38,166,154,0.45)" if c >= o else "rgba(239,83,80,0.45)"}
            for t, v, o, c in zip(times, d["Volume"], d["Open"], d["Close"])]
    hist = [{"time": t} if pd.isna(v) else {"time": t, "value": round(float(v), 4),
            "color": "rgba(38,166,154,0.7)" if v >= 0 else "rgba(239,83,80,0.7)"} for t, v in zip(times, d["HIST"])]
    on = lambda k: k in show            # send only what is shown, so the page stays light on mobile data
    return {
        "intraday": intraday, "candles": candles, "volume": vols if on("Volume") else [],
        "ema20": line("EMA20") if on("EMA 20") else [], "ema50": line("EMA50") if on("EMA 50") else [],
        "ema200": line("EMA200") if on("EMA 200") else [], "vwap": line("VWAP") if (on("VWAP") and intraday) else [],
        "rsi": line("RSI") if on("RSI") else [], "macd": line("MACD") if on("MACD") else [],
        "signal": line("SIGNAL") if on("MACD") else [], "hist": hist if on("MACD") else [],
        "show": {k: on(k) for k in CHART_IND},
    }


CHART_HTML = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<script src="__LWC__"></script>
<style>
 html,body{margin:0;padding:0;background:#0B0F17;font-family:Inter,system-ui,sans-serif;color:#C9D1D9;overflow:hidden}
 .wrap{border-radius:14px;overflow:hidden;background:#0B0F17}
 .pane{position:relative;width:100%}
 .legend{position:absolute;left:8px;top:6px;z-index:5;max-width:calc(100% - 150px);font-size:11.5px;line-height:1.5;pointer-events:none;
         background:rgba(11,15,23,.72);padding:2px 6px;border-radius:6px}
 .legend b{color:#E6EDF3;font-weight:600} .up{color:#26A69A} .dn{color:#EF5350}
 .tag{display:inline-block;margin-right:8px} .sub{position:absolute;left:8px;top:4px;z-index:5;font-size:11px;color:#8B949E}
 .sep{height:1px;background:#1B2230}
 .err{padding:24px;font-size:13px;color:#EF5350}
 .fs{position:absolute;right:62px;top:6px;z-index:6;width:34px;height:34px;border-radius:9px;border:1px solid #2D3646;
     background:rgba(20,26,37,.9);color:#C9D1D9;font-size:19px;line-height:30px;text-align:center;padding:0;cursor:pointer}
 .rz{position:absolute;right:102px;top:6px;z-index:6;height:34px;border-radius:9px;border:1px solid #2D3646;
     background:rgba(20,26,37,.9);color:#C9D1D9;font-size:12px;padding:0 9px;cursor:pointer;display:none}
 .wrap:fullscreen{height:100vh;display:flex;flex-direction:column;border-radius:0}
 .wrap:fullscreen #main{flex:1 1 auto;height:auto !important}
 .wrap:-webkit-full-screen{height:100vh;display:flex;flex-direction:column;border-radius:0}
 .wrap:-webkit-full-screen #main{flex:1 1 auto;height:auto !important}
</style></head><body><div class="wrap" id="wrap">
 <div class="pane" id="main" style="height:__MAINH__px"><div class="legend" id="lg"></div>
   <button class="rz" id="rz">Reset</button>
   <button class="fs" id="fs" title="Full screen" style="display:none">⛶</button></div>
 <div class="sep" id="s1"></div><div class="pane" id="rsi" style="height:140px"><div class="sub">RSI 14</div></div>
 <div class="sep" id="s2"></div><div class="pane" id="macd" style="height:150px"><div class="sub">MACD 12, 26, 9</div></div>
</div>
<script>
(function(){
 const D = __DATA__;
 if (typeof LightweightCharts === 'undefined') { document.getElementById('wrap').innerHTML='<div class="err">Chart library could not load. Check the internet connection and reopen the page.</div>'; return; }
 const S = D.show;
 if (!S.RSI) { document.getElementById('rsi').remove(); document.getElementById('s1').remove(); }
 if (!S.MACD) { document.getElementById('macd').remove(); document.getElementById('s2').remove(); }
 const base = {
   autoSize: true,
   layout: { background: { type: 'solid', color: '#0B0F17' }, textColor: '#8B949E', fontSize: 11,
             fontFamily: 'Inter, system-ui, sans-serif' },
   grid: { vertLines: { color: '#141A25' }, horzLines: { color: '#141A25' } },
   rightPriceScale: { borderColor: '#1F2633' },
   timeScale: { borderColor: '#1F2633', timeVisible: D.intraday, secondsVisible: false, rightOffset: 4, barSpacing: 7 },
   crosshair: { mode: 0, vertLine: { color: '#5C6370', labelBackgroundColor: '#2D3646' },
                horzLine: { color: '#5C6370', labelBackgroundColor: '#2D3646' } },
   handleScroll: { vertTouchDrag: false }, kineticScroll: { touch: true, mouse: false },
   handleScale: { pinch: false, mouseWheel: true, axisPressedMouseMove: true },
 };
 // vertical zoom factor (2-finger pinch up/down); 1 = normal auto fit
 let vf = 1, vfr = 0.5;   // vfr = where the fingers were (0 bottom .. 1 top), kept fixed while zooming
 const vProv = (orig) => { const r = orig(); if (!r || vf === 1 || !r.priceRange) return r;
   const lo = r.priceRange.minValue, hi = r.priceRange.maxValue, a = lo + vfr * (hi - lo), h = (hi - lo) / vf;
   return { priceRange: { minValue: a - vfr * h, maxValue: a + (1 - vfr) * h }, margins: r.margins }; };
 const lineProv = (orig) => vf === 1 ? orig() : null;
 const charts = [];
 const main = LightweightCharts.createChart(document.getElementById('main'), base); charts.push(main);
 const cs = main.addCandlestickSeries({ upColor: '#26A69A', downColor: '#EF5350', borderVisible: false,
   wickUpColor: '#26A69A', wickDownColor: '#EF5350', priceLineColor: '#5C6370', autoscaleInfoProvider: vProv });
 cs.setData(D.candles);
 cs.priceScale().applyOptions({ scaleMargins: { top: 0.06, bottom: S.Volume ? 0.24 : 0.06 } });
 if (S.Volume) {
   const vs = main.addHistogramSeries({ priceFormat: { type: 'volume' }, priceScaleId: '', lastValueVisible: false, priceLineVisible: false });
   vs.priceScale().applyOptions({ scaleMargins: { top: 0.8, bottom: 0 } }); vs.setData(D.volume);
 }
 const lines = [];
 const addLine = (key, data, color, title) => { if (!S[key]) return; const s = main.addLineSeries({ color, lineWidth: 1.6,
   lastValueVisible: false, priceLineVisible: false, crosshairMarkerVisible: false, autoscaleInfoProvider: lineProv }); s.setData(data); lines.push([title, s, color]); };
 addLine('EMA 20', D.ema20, '#F5A524', 'EMA20'); addLine('EMA 50', D.ema50, '#3B82F6', 'EMA50');
 addLine('EMA 200', D.ema200, '#A78BFA', 'EMA200'); if (D.intraday) addLine('VWAP', D.vwap, '#E879F9', 'VWAP');
 let rsiC = null, macdC = null;
 const subOpts = Object.assign({}, base, { timeScale: Object.assign({}, base.timeScale, { visible: false }),
   layout: Object.assign({}, base.layout, { attributionLogo: false }) });
 if (S.RSI) {
   rsiC = LightweightCharts.createChart(document.getElementById('rsi'), subOpts); charts.push(rsiC);
   const r = rsiC.addLineSeries({ color: '#22D3EE', lineWidth: 1.5, priceLineVisible: false });
   r.setData(D.rsi); r.createPriceLine({ price: 70, color: '#EF5350', lineWidth: 1, lineStyle: 2, axisLabelVisible: false });
   r.createPriceLine({ price: 30, color: '#26A69A', lineWidth: 1, lineStyle: 2, axisLabelVisible: false });
   r.priceScale().applyOptions({ scaleMargins: { top: 0.15, bottom: 0.1 } });
 }
 if (S.MACD) {
   macdC = LightweightCharts.createChart(document.getElementById('macd'), subOpts); charts.push(macdC);
   const h = macdC.addHistogramSeries({ priceLineVisible: false, lastValueVisible: false }); h.setData(D.hist);
   const m = macdC.addLineSeries({ color: '#3B82F6', lineWidth: 1.4, priceLineVisible: false, lastValueVisible: false }); m.setData(D.macd);
   const g = macdC.addLineSeries({ color: '#F5A524', lineWidth: 1.4, priceLineVisible: false, lastValueVisible: false }); g.setData(D.signal);
 }
 // keep the panels scrolled together
 let busy = false;
 charts.forEach((c) => c.timeScale().subscribeVisibleLogicalRangeChange((r) => {
   if (busy || !r) return; busy = true; charts.forEach((o) => { if (o !== c) o.timeScale().setVisibleLogicalRange(r); }); busy = false; }));
 const n = D.candles.length; main.timeScale().setVisibleLogicalRange({ from: Math.max(0, n - (D.intraday ? 90 : 120)), to: n + 3 });
 // two-finger pinch: spread sideways = zoom time, spread up/down = zoom price, diagonal = both
 const mainEl = document.getElementById('main'), rz = document.getElementById('rz'), ts = main.timeScale();
 let pz = null;
 const refreshV = () => { cs.applyOptions({ autoscaleInfoProvider: (o) => vProv(o) });
   lines.forEach(([, s]) => s.applyOptions({ autoscaleInfoProvider: (o) => lineProv(o) })); };
 const span = (t) => [Math.abs(t[0].clientX - t[1].clientX), Math.abs(t[0].clientY - t[1].clientY)];
 mainEl.addEventListener('touchstart', (e) => {
   if (e.touches.length !== 2) return; e.preventDefault(); e.stopPropagation();
   const [dx, dy] = span(e.touches), box = mainEl.getBoundingClientRect();
   const mx = (e.touches[0].clientX + e.touches[1].clientX) / 2 - box.left;
   const my = (e.touches[0].clientY + e.touches[1].clientY) / 2 - box.top;
   if (vf === 1) { const top = box.height * 0.06, bot = box.height * (S.Volume ? 0.76 : 0.94);
     vfr = Math.min(1, Math.max(0, 1 - (my - top) / (bot - top))); }
   pz = { dx: Math.max(dx, 40), dy: Math.max(dy, 40), vf, lr: ts.getVisibleLogicalRange(), anchor: ts.coordinateToLogical(mx) };
 }, { capture: true, passive: false });
 mainEl.addEventListener('touchmove', (e) => {
   if (!pz || e.touches.length !== 2) return; e.preventDefault(); e.stopPropagation();
   const [dx, dy] = span(e.touches);
   const kx = pz.dx / Math.max(dx, 40), ky = Math.max(dy, 40) / pz.dy;
   if (pz.lr && pz.anchor != null) {
     const a = pz.anchor, len = (pz.lr.to - pz.lr.from) * kx;
     if (len >= 10 && len <= D.candles.length + 50) ts.setVisibleLogicalRange({ from: a - (a - pz.lr.from) * kx, to: a + (pz.lr.to - a) * kx });
   }
   const nv = Math.min(8, Math.max(0.3, pz.vf * ky));
   if (Math.abs(nv - vf) > 0.01) { vf = nv; refreshV(); }
   rz.style.display = 'block';
 }, { capture: true, passive: false });
 mainEl.addEventListener('touchend', (e) => { if (e.touches.length < 2) pz = null; }, { capture: true });
 rz.addEventListener('click', () => { vf = 1; refreshV(); rz.style.display = 'none';
   ts.setVisibleLogicalRange({ from: Math.max(0, n - (D.intraday ? 90 : 120)), to: n + 3 }); });
 // legend
 const lg = document.getElementById('lg');
 const fmt = (v) => v == null ? '—' : Number(v).toLocaleString('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
 const showBar = (bar, extra) => {
   if (!bar) { lg.innerHTML = ''; return; }
   const cls = bar.close >= bar.open ? 'up' : 'dn';
   let h = `<span class="tag">O <b>${fmt(bar.open)}</b></span><span class="tag">H <b>${fmt(bar.high)}</b></span>` +
           `<span class="tag">L <b>${fmt(bar.low)}</b></span><span class="tag">C <b class="${cls}">${fmt(bar.close)}</b></span>`;
   if (extra && extra.length) h += '<br>' + extra.map(([t, v, c]) => `<span class="tag" style="color:${c}">${t} ${fmt(v)}</span>`).join('');
   lg.innerHTML = h;
 };
 // full screen (only when the browser allows it inside the app frame)
 const wrap = document.getElementById('wrap'), fsb = document.getElementById('fs');
 const canFs = document.fullscreenEnabled || document.webkitFullscreenEnabled;
 if (canFs) {
   fsb.style.display = 'block';
   fsb.addEventListener('click', async () => {
     const on = document.fullscreenElement || document.webkitFullscreenElement;
     try {
       if (on) { (document.exitFullscreen || document.webkitExitFullscreen).call(document); }
       else {
         await (wrap.requestFullscreen || wrap.webkitRequestFullscreen).call(wrap);
         try { await screen.orientation.lock('landscape'); } catch (e) { /* not supported */ }
       }
     } catch (e) { fsb.style.display = 'none'; }
   });
   const onFs = () => { const on = document.fullscreenElement || document.webkitFullscreenElement; fsb.textContent = on ? '✕' : '⛶';
     if (!on) { try { screen.orientation.unlock(); } catch (e) {} } };
   document.addEventListener('fullscreenchange', onFs); document.addEventListener('webkitfullscreenchange', onFs);
 }
 const lastExtra = () => lines.map(([t, s, c]) => { const d = s.data(); for (let i = d.length - 1; i >= 0; i--) if (d[i].value != null) return [t, d[i].value, c]; return [t, null, c]; });
 showBar(D.candles[n - 1], lastExtra());
 main.subscribeCrosshairMove((p) => {
   if (!p || !p.time || !p.seriesData) { showBar(D.candles[n - 1], lastExtra()); return; }
   const bar = p.seriesData.get(cs); if (!bar) return;
   showBar(bar, lines.map(([t, s, c]) => { const v = p.seriesData.get(s); return [t, v && v.value, c]; }));
 });
})();
</script></body></html>"""


def render_chart(payload, main_h=360):
    import streamlit.components.v1 as components
    html = (CHART_HTML.replace("__LWC__", LWC_URL).replace("__MAINH__", str(main_h))
            .replace("__DATA__", json.dumps(payload, separators=(",", ":"))))
    h = main_h + (141 if payload["show"]["RSI"] else 0) + (151 if payload["show"]["MACD"] else 0) + 4
    components.html(html, height=h, scrolling=False)
    return html


def page_stock():
    names = ["NIFTY 50 (index)"] + sorted(short_name(to_yf(s)) for s in symbols)
    if st.session_state.get("chart_sym") not in names:
        st.session_state["chart_sym"] = "TCS" if "TCS" in names else names[0]
    sel = st.selectbox("Stock", names, key="chart_sym")
    with st.expander("Another NSE stock"):
        other = st.text_input("NSE symbol (e.g. IRCTC, PIDILITIND)", key="chart_other").strip().upper()
    sym = other or sel
    yf_sym = "^NSEI" if sym.startswith("NIFTY 50") else to_yf(sym)
    disp = "NIFTY 50" if yf_sym == "^NSEI" else short_name(yf_sym)

    if st.session_state.get("chart_tf") not in CHART_TF:
        st.session_state["chart_tf"] = "1D"

    def _set_tf(v):
        st.session_state["chart_tf"] = v

    with st.container(key="tfbox"):
        for row in (["5m", "15m", "30m", "1h"], ["1D", "1W", "1M"]):
            for col, lab in zip(st.columns(len(row)), row):
                col.button(lab, key=f"tf_{lab}", width="stretch", on_click=_set_tf, args=(lab,),
                           type="primary" if st.session_state["chart_tf"] == lab else "secondary")
    tf = st.session_state["chart_tf"]
    interval, period, intraday = CHART_TF[tf]
    st.caption(("Intraday view · " if intraday else "Swing view · ") +
               {"5m": "last 30 days", "15m": "last 60 days", "30m": "last 60 days", "1h": "last 1 year",
                "1D": "last 2 years", "1W": "last 10 years", "1M": "full history"}[tf] + " · Yahoo data, may be delayed")
    show = st.pills("Indicators", CHART_IND, selection_mode="multi", default=["EMA 20", "EMA 50", "Volume"],
                    key="chart_ind", label_visibility="collapsed") or []

    with st.spinner("Loading chart..."):
        raw = fetch_chart(yf_sym, interval, period)
        daily = fetch_chart(yf_sym, "1d", "1mo")
    if raw.empty:
        st.error(f"No data found for {disp}. Check the symbol spelling.")
        return

    # Header: last price and change against the previous daily close
    last_px = float(raw["Close"].iloc[-1])
    prev = float(daily["Close"].iloc[-2]) if len(daily) >= 2 else float(raw["Close"].iloc[0])
    if len(daily) >= 2 and daily.index[-1].normalize() < raw.index[-1].normalize():
        prev = float(daily["Close"].iloc[-1])
    chg = last_px - prev
    pct = chg / prev * 100 if prev else 0
    stamp = raw.index[-1].strftime("%d %b %Y, %I:%M %p") if intraday else raw.index[-1].strftime("%d %b %Y")
    st.markdown(f'<div class="kt-tile" style="margin:6px 0 10px"><div class="kt-lab">{disp}</div>'
                f'<div class="kt-val">₹{last_px:,.2f} <span class="kt-chg {tone(chg)}" style="font-size:15px">'
                f'{"+" if chg >= 0 else "−"}{abs(chg):,.2f} ({pct:+.2f}%)</span></div>'
                f'<div class="kt-subt">Last candle: {stamp}</div></div>', unsafe_allow_html=True)
    if "VWAP" in show and not intraday:
        st.caption("VWAP is shown only on intraday timeframes (5m, 15m, 30m, 1h).")

    big = st.toggle("Bigger chart", key="chart_big")
    with st.container(key="chartbox"):
        render_chart(chart_payload(chart_indicators(raw, intraday), intraday, show), main_h=620 if big else 460)
    st.caption("Two fingers: spread sideways to zoom time, up/down to zoom price. Tap Reset to go back. ⛶ = full screen.")

    # Strategy C card
    if yf_sym != "^NSEI":
        section("workspace_premium", "Strategy C+ (momentum)")
        with st.spinner("Checking the momentum ranking..."):
            data, nifty, mk, _ = load_universe(live_syms, "2y")
        ok, _, _ = market_state(nifty)
        mk_now = True if (ok is None or not use_mf) else ok
        picks = momentum_picks(data, mk_now, top_n)
        row = picks[picks["Symbol"] == disp] if picks is not None and not picks.empty else pd.DataFrame()
        if row.empty:
            status("info", "info", f"{disp} is not in the Nifty 100 list the strategy uses, so strategy C+ does not trade it.")
        else:
            r = row.iloc[0]
            rank = int(r["Rank"]) if pd.notna(r["Rank"]) else None
            if r["Pick"]:
                verdict, kind = f"In the top {top_n}: strategy C+ holds it", "good"
            elif rank is not None and rank <= 2 * top_n:
                verdict, kind = f"Rank {rank}: an existing holding can be kept (top {2 * top_n})", "info"
            else:
                verdict, kind = "Not in the momentum list now", "bad"
            tiles([
                ("military_tech", "Momentum rank", f"#{rank}" if rank else "—", "among stocks above the 200-day avg", ""),
                ("trending_up", "6-month return", f"{r['6M return %']:+.1f}%", f"score {r['Score']:.2f} (used for ranking)", tone(r["6M return %"])),
            ])
            status(kind, "flag", verdict + ". Decisions are made only on the last trading day of the month.")

    with st.expander("Breakout backtest on this stock (A / B)"):
        sym_period_label = st.session_state.get("stock_period", "5 years")
        st.selectbox("Backtest period", ["2 years", "5 years", "10 years"], key="stock_period",
                     index=["2 years", "5 years", "10 years"].index(sym_period_label))
        if yf_sym == "^NSEI":
            st.info("Choose a stock (not the index) for this test.")
            return
        sym_period = {"2 years": "2y", "5 years": "5y", "10 years": "10y"}[sym_period_label]
        data1, nifty1, mk1, failed1 = load_universe([disp], sym_period)
        if not data1:
            st.info("Not enough history for a backtest on this stock.")
            return
        style = st.radio("Exit style", ["Fixed target (A)", "Trailing stop (B)"], horizontal=True)
        r1 = run_backtest(data1, mk1, capital, risk, 1, daily_limit, atr_mult, rr, cost_side,
                          exit_mode="target" if style.startswith("Fixed") else "trail", trail_mult=trail_mult)
        if r1 is None:
            st.info("Not enough history for a backtest on this stock.")
        else:
            s1 = summarize(r1["equity"], r1["trades"], capital)
            b1, b2 = st.columns(2)
            b1.metric("Strategy return", f"{s1['total']:.1f}%")
            b2.metric("Closed trades", s1["n"])
            if s1["n"]:
                st.dataframe(r1["trades"], width="stretch", hide_index=True)
            st.caption("One stock alone is a weak test. The Backtest page (all stocks) matters more.")


# ================================== SETTINGS ==================================
def page_settings():
    section("account_balance", "Money")
    c1, c2 = st.columns(2)
    c1.number_input("Capital (₹)", min_value=10000, max_value=10000000, step=5000, key="capital")
    c2.number_input("Momentum: stocks to hold", min_value=3, max_value=15, key="top_n")
    c5, c6 = st.columns(2)
    c5.number_input("Add every month (₹), my plan", min_value=0, max_value=1000000, step=1000, key="monthly_add",
                    help="Added automatically on each month-end rebalance day. No need to change Capital every month.")
    months = []
    y, m = today.year - 1, today.month
    for _ in range(36):
        months.append(f"{y}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    if st.session_state.get("add_from") not in months:
        st.session_state["add_from"] = f"{today.year}-{today.month:02d}"
    c6.selectbox("Starting from month", months, key="add_from",
                 format_func=lambda v: datetime(int(v[:4]), int(v[5:]), 1).strftime("%b %Y"))
    if int(st.session_state.monthly_add or 0) > 0:
        tot, n = money_added(today)
        st.caption(f"Added so far: {money(tot)} ({n} month-end(s)). Capital stays your starting money; "
                   "the monthly money is added on top automatically, and any amount that cannot buy a whole share "
                   "is carried to the next month.")
    st.toggle("Market filter: buy only when Nifty 50 is above its 200-day average", key="use_mf")

    section("receipt", "Costs")
    c3, c4 = st.columns(2)
    c3.number_input("Trading cost per side (%)", min_value=0.0, max_value=1.0, step=0.01, key="cost_pct",
                    help="Rough estimate for delivery trades: STT, stamp duty, exchange, GST, DP charges.")
    c4.number_input("Slippage per side (%)", min_value=0.0, max_value=1.0, step=0.01, key="slip_pct")
    st.toggle("Itemised Zerodha charges for C / C+", key="itemised",
              help="STT 0.1% both sides, stamp duty 0.015% on buys, NSE charges, SEBI fee, GST, and ₹15.93 DP charge "
                   "per stock sold, worked out for each order. Slippage above is added on top. "
                   "When off, the flat 'Trading cost per side' is used.")
    st.caption("With itemised charges on, 'Trading cost per side' is used only for the A / B comparison strategies.")
    st.toggle("Real index lists in backtests (point-in-time)", key="use_pit",
              help="Each month C and C+ choose only from stocks that were really in Nifty 50 / Nifty 100 on that date "
                   "(NSE index changes from 2000), including companies that later dropped out. This removes most of the "
                   "survivorship bias. Off = today's lists for all past years (results look too good).")

    with st.expander("Breakout strategies A / B (comparison only)"):
        d1, d2 = st.columns(2)
        d1.number_input("Risk per trade (₹)", min_value=100, max_value=100000, step=100, key="risk")
        d2.number_input("Max open trades", min_value=1, max_value=10, key="max_pos")
        d3, d4 = st.columns(2)
        d3.number_input("Max loss per day (₹)", min_value=100, max_value=1000000, step=100, key="daily_limit")
        d4.number_input("Breakout lookback (days)", min_value=10, max_value=100, key="breakout_days")
        st.slider("Stop-loss distance (× ATR)", 1.0, 4.0, step=0.5, key="atr_mult")
        st.slider("Target (× risk), strategy A", 1.0, 4.0, step=0.5, key="rr")
        st.slider("Trailing stop (× ATR), strategy B", 2.0, 6.0, step=0.5, key="trail_mult")

    with st.expander("Market holidays (NSE)"):
        nse = fetch_nse_holidays()
        if nse["ok"]:
            status("good", "cloud_done", f"Loaded {len(nse['dates'])} holidays from NSE (checked {nse['checked']}). "
                   "Refreshed once a day.")
        else:
            status("info", "cloud_off", f"Could not reach NSE (checked {nse['checked']}). Using the saved list below. "
                   "This is normal: NSE often blocks cloud servers.")
        upcoming = sorted(d for d in holiday_set() if d >= today)[:6]
        if upcoming:
            st.caption("Next holidays: " + ", ".join(d.strftime("%d %b %Y") for d in upcoming))
        st.text_area("Saved list (YYYY-MM-DD, comma separated)", height=140, key="holidays_text")
        st.caption("Used together with the NSE list to find the last trading day of each month.")

    with st.expander("Stock list (Nifty 50)"):
        st.text_area("NSE symbols, comma separated", height=200, key="symbols_text")
        if index_lists["ok"]:
            st.caption(f"Lists come from NSE (niftyindices.com) automatically, checked {index_lists['checked']}. "
                       "When NSE changes them (every March and September) the app follows on its own. "
                       + ("You have typed your own Nifty 50 list here, so that one is used; clear your changes "
                          "(restore the original text) to follow NSE again." if st.session_state.symbols_text != DEFAULT_SYMBOLS
                          else "The text below is only a backup used when NSE cannot be reached."))
        else:
            st.caption(f"NSE's site could not be reached, so the built-in lists (checked {LISTS_DATE:%d %b %Y}) are used. "
                       "The app tries NSE again every day. Symbols that fail to load are skipped.")

    section("menu_book", "How the strategies work")
    with st.expander("C+. Monthly momentum, Nifty 100 (main strategy)"):
        st.markdown(f"""
- On the **last trading day of each month** (after 3:30 pm), take the Nifty 100 stocks that are above their 200-day average.
- Rank them by **score** = average of the 6-month and 12-month return, divided by the stock's 1-year volatility.
- Hold the **top {top_n}** in equal amounts (about {money(capital / top_n)} each). A share too costly for one slot is skipped.
- Keep an old holding while it stays in the top {2 * top_n}; sell it when it drops out.
- If Nifty 50 is below its 200-day average, sell everything and wait in cash.
- About 15–30 minutes of work per month.
""")
    with st.expander("C. Monthly momentum, Nifty 50 (old, comparison only)"):
        st.markdown("""
- Same idea on Nifty 50 only, ranked by 6-month return, top 5, kept while in the top 10.
""")
    with st.expander("A / B. Breakout (comparison only)"):
        st.markdown(f"""
- Buy when the close is above the 200-day average, EMA20 is above EMA50, and the close breaks the {breakout_days}-day high.
- Stop-loss: entry − {atr_mult:g} × ATR. **A:** target {rr:g} × risk. **B:** no target, stop trails {trail_mult:g} × ATR below the highest close.
- Risk {money(risk)} per trade, max {max_pos} trades, no new trade after a {money(daily_limit)} loss day.
""")


PAGES = {"Home": page_home, "Scanner": page_scanner, "Backtest": page_backtest,
         "Paper": page_paper, "Stock": page_stock, "Settings": page_settings}
PAGES[page]()
footer()

_state = {"set": {k: st.session_state[k] for k in SAVE_KEYS if st.session_state[k] != DEFAULTS[k]},
          "p": st.session_state.paper}
_cfg = gh_cfg()
if _cfg and st.session_state.get("_gh_ok"):
    _key = _state_key(_state)
    if _key != st.session_state.get("_gh_saved", ""):
        try:
            st.session_state["_gh_sha"] = gh_save(_cfg, _state, st.session_state.get("_gh_sha"))
            st.session_state["_gh_saved"] = _key
            st.session_state["_gh_time"] = datetime.now(IST).strftime("%d %b, %I:%M %p")
        except Exception as e:
            st.toast("Could not save the paper log. Please try again.", icon=":material/error:")
            st.session_state["_gh_err"] = str(e)[:200]
    if "s" in st.query_params:
        try:
            del st.query_params["s"]
        except Exception:
            pass
else:
    try:
        if _state["set"] or _state["p"]:
            _code = _enc(_state)
            if st.query_params.get("s") != _code:
                st.query_params["s"] = _code
        elif "s" in st.query_params:
            del st.query_params["s"]
    except Exception:
        pass
