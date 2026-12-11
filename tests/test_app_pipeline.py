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
