"""Kush Algo Trader - financial calculations.

Pure functions only (no Streamlit, no downloads), so every formula can be unit-tested on its own.
Tests: tests/test_calc.py (expected values worked out independently, e.g. Microsoft Excel's XIRR example).

Conventions
- Investor cash flows: money put in is NEGATIVE, money taken out (or the final value) is POSITIVE.
- XIRR uses actual dates and a 365-day year (same as Excel's XIRR).
- Time-weighted return (TWR) removes the effect of deposits: each day's return is
  (value today - money added today) / value yesterday - 1.
"""
from datetime import date
import math

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------------------------- returns
def _days(d0, d1):
    return (pd.Timestamp(d1) - pd.Timestamp(d0)).days


def xirr(flows):
    """Annual money-weighted return in % for dated cash flows [(date, amount), ...].
    Returns (value, None) on success or (None, reason) when it cannot be calculated."""
    flows = [(pd.Timestamp(d), float(a)) for d, a in flows if a is not None and not math.isnan(float(a))]
    if len(flows) < 2:
        return None, "needs at least two cash flows"
    if not any(a < 0 for _, a in flows) or not any(a > 0 for _, a in flows):
        return None, "needs money in (negative) and money out (positive)"
    flows.sort(key=lambda x: x[0])
    t0 = flows[0][0]
    yrs = [_days(t0, d) / 365.0 for d, _ in flows]
    if max(yrs) <= 0:
        return None, "all cash flows are on the same day"

    def npv(r):
        return sum(a / (1.0 + r) ** y for (_, a), y in zip(flows, yrs))
    lo, hi = -0.9999, 100.0
    f_lo, f_hi = npv(lo), npv(hi)
    if f_lo * f_hi > 0:
        return None, "no solution found (cash flows never balance)"
    for _ in range(300):
        mid = (lo + hi) / 2
        f_mid = npv(mid)
        if abs(f_mid) < 1e-9:
            break
        if f_lo * f_mid <= 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return mid * 100.0, None


def cagr(start_value, end_value, years):
    """Compound annual growth rate in %. Only meaningful when no money is added or taken out."""
    if start_value <= 0 or years <= 0:
        return None
    if end_value <= 0:
        return -100.0
    return ((end_value / start_value) ** (1.0 / years) - 1.0) * 100.0


def nav_series(equity, deposits=None):
    """Unit value (starts at 1.0) that removes deposits from the return: the time-weighted return path.
    equity: pd.Series of portfolio value (the value on a deposit day already includes that deposit).
    deposits: {date: amount added that day} (positive numbers, excluding the starting capital)."""
    eq = equity.astype(float)
    dep = pd.Series(0.0, index=eq.index)
    for d, a in (deposits or {}).items():
        d = pd.Timestamp(d)
        if d in dep.index:
            dep[d] += float(a)
    prev = eq.shift(1)
    r = ((eq - dep) / prev - 1.0).fillna(0.0)
    r[prev <= 0] = 0.0
    return (1.0 + r).cumprod()


def max_drawdown(nav):
    """Largest fall from a peak, in %, with peak date, lowest date and recovery date (None if not recovered)."""
    nav = nav.astype(float)
    peak = nav.cummax()
    dd = nav / peak - 1.0
    low = dd.idxmin()
    pk = nav[:low].idxmax()
    after = nav[low:]
    rec = after[after >= nav[pk]]
    return float(dd.min() * 100.0), pk, low, (rec.index[0] if len(rec) else None)


def yearly_returns(nav):
    """Calendar-year time-weighted returns in % from a unit-value series (first year: from the first day)."""
    ye = nav.groupby(nav.index.year).last()
    prev = ye.shift(1)
    prev.iloc[0] = nav.iloc[0]
    return (ye / prev - 1.0) * 100.0


def period_return(nav, start, end):
    """Annualised time-weighted return in % between two dates (None if the window is not covered)."""
    s = nav[(nav.index >= pd.Timestamp(start)) & (nav.index <= pd.Timestamp(end))]
    if len(s) < 20:
        return None
    yrs = _days(s.index[0], s.index[-1]) / 365.25
    return cagr(s.iloc[0], s.iloc[-1], yrs)


def risk_stats(nav, rf=6.5):
    """Volatility, Sharpe, Sortino and Calmar from daily unit values. rf = risk-free rate in % a year."""
    r = nav.pct_change().dropna()
    yrs = _days(nav.index[0], nav.index[-1]) / 365.25
    ann = cagr(nav.iloc[0], nav.iloc[-1], yrs) if yrs > 0 else None
    vol = float(r.std() * np.sqrt(252) * 100.0) if len(r) > 2 else None
    rf_d = (1 + rf / 100.0) ** (1 / 252.0) - 1
    down = np.minimum(r - rf_d, 0.0)
    dvol = float(np.sqrt((down ** 2).mean()) * np.sqrt(252) * 100.0) if len(r) > 2 else None
    mdd = max_drawdown(nav)[0]
    if not vol:
        vol = dvol = None
    return {
        "twr": ann,
        "vol": vol,
        "sharpe": (ann - rf) / vol if ann is not None and vol else None,
        "sortino": (ann - rf) / dvol if ann is not None and dvol else None,
        "calmar": ann / abs(mdd) if ann is not None and mdd < 0 else None,
    }


# ------------------------------------------------------------------------------------------- India tax
# Equity shares / equity funds held as investment, STT paid (sections 111A and 112A). Rates by sale date.
# Not modelled: surcharge (only above Rs 50 lakh income, capped at 15% on these gains), the 31 Jan 2018
# grandfathering rule, basic-exemption adjustment, and the 8-year limit on carrying losses forward.
def cg_rules(sale_date):
    d = pd.Timestamp(sale_date).date()
    if d >= date(2024, 7, 23):
        st_rate, lt_rate = 0.20, 0.125
    elif d >= date(2018, 4, 1):
        st_rate, lt_rate = 0.15, 0.10
    elif d >= date(2008, 4, 1):
        st_rate, lt_rate = 0.15, 0.0
    else:
        st_rate, lt_rate = 0.10, 0.0      # from Oct 2004 (STT); earlier years are approximated with this
    return {"st": st_rate, "lt": lt_rate, "approx": d < date(2004, 10, 1)}


def fy_of(d):
    d = pd.Timestamp(d)
    return d.year if d.month >= 4 else d.year - 1


def fy_exemption(fy):
    if fy < 2018:
        return float("inf")               # long-term gains fully exempt before 1 Apr 2018
    return 100000.0 if fy < 2024 else 125000.0


def fy_cess(fy):
    return 0.03 if fy < 2018 else 0.04


def fy_tax(fy, sales, carry=None):
    """Tax for one financial year.
    sales: list of (sale_date, kind, gain) with kind 'ST' (held up to 12 months) or 'LT'.
    carry: {'st': loss, 'lt': loss} brought forward (positive numbers); updated copy is returned.
    Order: this year's short-term loss against short- then long-term gains; long-term loss only against
    long-term gains; then losses brought forward the same way. Before FY 2018-19 long-term gains and
    losses were exempt, so they are ignored."""
    carry = dict(carry or {"st": 0.0, "lt": 0.0})
    exempt_lt = fy < 2018
    st = sum(g for _, k, g in sales if k == "ST")
    lt = 0.0 if exempt_lt else sum(g for _, k, g in sales if k == "LT")

    def rate(kind):
        pos = [(g, cg_rules(d)[kind.lower()]) for d, k, g in sales if k == kind and g > 0]
        tot = sum(g for g, _ in pos)
        return sum(g * r for g, r in pos) / tot if tot else 0.0
    st_r, lt_r = rate("ST"), rate("LT")
    if st < 0 and lt > 0:                 # this year's short-term loss against long-term gain
        use = min(-st, lt)
        st, lt = st + use, lt - use
    if lt < 0:                            # long-term loss can only wait for long-term gains
        carry["lt"] += -lt
        lt = 0.0
    if st < 0:
        carry["st"] += -st
        st = 0.0
    use = min(carry["st"], st)            # brought-forward short-term loss
    st, carry["st"] = st - use, carry["st"] - use
    use = min(carry["st"], lt)
    lt, carry["st"] = lt - use, carry["st"] - use
    use = min(carry["lt"], lt)            # brought-forward long-term loss
    lt, carry["lt"] = lt - use, carry["lt"] - use
    lt_taxable = max(0.0, lt - fy_exemption(fy))
    tax = (st * st_r + lt_taxable * lt_r) * (1 + fy_cess(fy))
    return tax, carry, {"st_taxable": st, "lt_taxable": lt_taxable, "st_rate": st_r, "lt_rate": lt_r}


# ------------------------------------------------------------------------------------ Zerodha charges
# Equity delivery on NSE. Today's published rates, applied to every year of a backtest (the question being
# "what would this strategy cost me today"). Slippage is separate.
DP_CHARGE = 15.93          # Rs per stock per day on the sell side (13.50 + 18% GST)


def zerodha_charges(side, value, on=None):
    """Itemised charges in Rs for one delivery order of `value` rupees. side: 'buy' or 'sell'."""
    value = float(value)
    d = pd.Timestamp(on).date() if on is not None else date.today()
    exch_rate = 0.0000297 if d >= date(2024, 10, 1) else 0.0000325
    c = {
        "brokerage": 0.0,
        "stt": value * 0.001,
        "exchange": value * exch_rate,
        "sebi": value * 0.000001,
        "stamp": value * 0.00015 if side == "buy" else 0.0,
        "dp": DP_CHARGE if side == "sell" and value > 0 else 0.0,
    }
    c["gst"] = 0.18 * (c["brokerage"] + c["exchange"] + c["sebi"])
    c["total"] = sum(c.values())
    return c


# ------------------------------------------------------------------------------- point-in-time universe
def pit_spans(intervals, live=None, asof=None):
    """Membership spans from an intervals table (columns current_symbol, start, end; end exclusive, empty = still in).

    `live` (today's official list) and `asof` (last date the table covers) join the table to today: a stock in
    `live` but not open in the table enters the day after `asof`; an open stock missing from `live` leaves then.
    Returns {symbol: [(start, end or None), ...]} with Timestamps."""
    spans = {}
    for r in intervals.itertuples(index=False):
        end = None if (r.end is None or (isinstance(r.end, float) and math.isnan(r.end)) or r.end == "") else pd.Timestamp(r.end)
        spans.setdefault(r.current_symbol, []).append((pd.Timestamp(r.start), end))
    if live is not None and asof is not None:
        cut = pd.Timestamp(asof) + pd.Timedelta(days=1)
        live = set(live)
        for s, sp in spans.items():
            if s not in live:
                spans[s] = [(a, cut if b is None else b) for a, b in sp]
        for s in live:
            if not any(b is None for _, b in spans.get(s, [])):
                spans.setdefault(s, []).append((cut, None))
    return spans


def member_mask(spans, dates, cover_from=None):
    """Boolean array: was the stock in the index on each date? Dates before `cover_from` (where the
    table starts) use the list of `cover_from` itself, the earliest known real list."""
    d = pd.DatetimeIndex(dates)
    if cover_from is not None:
        d = d.where(d >= pd.Timestamp(cover_from), pd.Timestamp(cover_from))
    out = np.zeros(len(d), dtype=bool)
    for a, b in spans or []:
        out |= (d >= a) & ((d < b) if b is not None else True)
    return out


def pit_symbols(spans, start, end, cover_from=None):
    """Every symbol that was in the index at any time between start and end."""
    s0, e0 = pd.Timestamp(start), pd.Timestamp(end)
    if cover_from is not None:
        s0, e0 = max(s0, pd.Timestamp(cover_from)), max(e0, pd.Timestamp(cover_from))
    return sorted(k for k, sp in spans.items() if any(a <= e0 and (b is None or b > s0) for a, b in sp))
