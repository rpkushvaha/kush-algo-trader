"""Integration tests: run the real app.py with fake Streamlit and fake (random, seeded) Yahoo data.
They check that pages load, the backtest is repeatable and the portfolio ledger always balances.
The fake prices are NOT market data; the numbers mean nothing, only the accounting is tested."""
import os
import sys

import pytest

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "fakes"))
sys.path.insert(0, ROOT)

import streamlit as st  # noqa: E402  (the fake one)

SRC = open(os.path.join(ROOT, "app.py"), encoding="utf-8").read()


def run_app(page, buttons=(), **state):
    st.session_state.clear()
    st.session_state.update(state)
    st.session_state["nav"] = page
    st.BUTTONS[:] = list(buttons)
    g = {"__name__": "__main__"}
    try:
        exec(compile(SRC, "app.py", "exec"), g)
    except SystemExit:
        pass
    return g


@pytest.mark.parametrize("page", ["Home", "Scanner", "Backtest", "Paper", "Settings"])
def test_pages_load(page):
    run_app(page, buttons=[True] if page == "Backtest" else [])


@pytest.fixture(scope="module")
def app():
    g = run_app("Settings")
    data, nifty, mk, _ = g["load_universe"](g["live_syms"], "10y")
    return g, data, mk


CONFIGS = [dict(), dict(tax=True), dict(charges=True), dict(charges=True, tax=True, monthly_add=5000),
           dict(tax=True, monthly_add=3000, every=6), dict(charges=True, tax=True, market_ok=None)]


@pytest.mark.parametrize("cfg", CONFIGS)
def test_ledger_balances(app, cfg):
    g, data, mk = app
    cfg = dict(cfg)
    market = cfg.pop("market_ok", mk)
    r = g["run_momentum"](data, market, 100000, 8, 0.002, vol_score=True, **cfg)
    assert r["checks"] == []                       # both reconciliation identities hold, cash never negative
    assert r["equity"].iloc[-1] > 0


def test_backtest_is_repeatable(app):
    g, data, mk = app
    a = g["run_momentum"](data, mk, 100000, 8, 0.002, vol_score=True, charges=True, tax=True, monthly_add=5000)
    b = g["run_momentum"](data, mk, 100000, 8, 0.002, vol_score=True, charges=True, tax=True, monthly_add=5000)
    assert a["equity"].iloc[-1] == b["equity"].iloc[-1] and len(a["trades"]) == len(b["trades"])


def test_cash_filter_buys_nothing(app):
    g, data, mk = app
    never = mk & False
    r = g["run_momentum"](data, never, 100000, 8, 0.002, vol_score=True, charges=True)
    assert len(r["trades"]) == 0 and r["equity"].iloc[-1] == pytest.approx(100000)


def test_deposits_are_not_profit(app):
    g, data, mk = app
    never = mk & False                              # stays in cash, so value = start + deposits exactly
    r = g["run_momentum"](data, never, 100000, 8, 0.002, vol_score=True, monthly_add=5000)
    assert r["equity"].iloc[-1] == pytest.approx(100000 + 5000 * len(r["deposits"]))


def test_point_in_time_lists_used_in_backtest():
    g = run_app("Backtest", buttons=[True])
    bt = g["st"].session_state["bt"]
    assert bt["pit"] is not None and bt["pit"]["coverage"] is not None
    assert len(bt["pit"]["syms"]) > 100                   # includes companies that later left the index
    assert g["data_status"](bt).startswith("POINT-IN-TIME")  # 10-year test starts after Jan 2015
    r = bt["results"][g["TEST_CP"]]
    assert r["checks"] == []


def test_only_real_members_are_picked(app):
    g, data, mk = app
    import pandas as pd
    import kush_calc as kc
    syms = [g["short_name"](s) for s in data]
    half = sorted(syms)[: len(syms) // 2]
    # first half of the stocks are members until mid-2022, the rest only after that
    iv = pd.DataFrame({"current_symbol": syms, "start": ["2015-01-01" if s in half else "2022-07-01" for s in syms],
                       "end": ["2022-07-01" if s in half else None for s in syms]})
    sp = kc.pit_spans(iv)
    r = g["run_momentum"](data, None, 100000, 8, 0.002, vol_score=True, charges=True, tax=True,
                          spans=sp, cover_from="2015-01-01")
    assert r["checks"] == []
    for row in r["selections"].itertuples():
        held = [x.strip() for x in row.Hold.split(",") if x.strip()]
        allowed = half if pd.Timestamp(row.Date) < pd.Timestamp("2022-07-01") else [s for s in syms if s not in half]
        assert set(held) <= set(allowed), (row.Date, held)
    # nothing bought before July 2022 is still held at the end
    assert all(pd.Timestamp(d) >= pd.Timestamp("2022-07-01") for d in r["open"]["Entry date"])
