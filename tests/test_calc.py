"""Unit tests for kush_calc. Expected values are worked out by hand or taken from outside references,
never from the functions being tested. Run: python -m pytest -q"""
import math
from datetime import date

import pandas as pd
import pytest

import kush_calc as kc


# ---------------------------------------------------------------- XIRR
def test_xirr_excel_reference():
    # Microsoft's documented XIRR example: result 0.373362535 (37.34%)
    flows = [(date(2008, 1, 1), -10000), (date(2008, 3, 1), 2750), (date(2008, 10, 30), 4250),
             (date(2009, 2, 15), 3250), (date(2009, 4, 1), 2750)]
    v, err = kc.xirr(flows)
    assert err is None and v == pytest.approx(37.3362535, abs=1e-4)


def test_xirr_one_year_ten_percent():
    v, _ = kc.xirr([(date(2021, 1, 1), -1000), (date(2022, 1, 1), 1100)])   # exactly 365 days
    assert v == pytest.approx(10.0, abs=1e-6)


def test_xirr_negative_return():
    v, _ = kc.xirr([(date(2021, 1, 1), -1000), (date(2022, 1, 1), 900)])
    assert v == pytest.approx(-10.0, abs=1e-6)


def test_xirr_zero_return():
    v, _ = kc.xirr([(date(2021, 1, 1), -1000), (date(2021, 7, 1), -500), (date(2022, 1, 1), 1500)])
    assert v == pytest.approx(0.0, abs=1e-6)


def test_xirr_monthly_sip_matches_hand_value():
    # 12 deposits of 1000 at month starts, worth 12,000 * 1.0 + growth; check against direct NPV root
    flows = [(date(2023, m, 1), -1000) for m in range(1, 13)] + [(date(2024, 1, 1), 12800)]
    v, _ = kc.xirr(flows)
    t0 = pd.Timestamp(flows[0][0])
    npv = sum(a / (1 + v / 100) ** ((pd.Timestamp(d) - t0).days / 365) for d, a in flows)
    assert abs(npv) < 1e-4 and 10 < v < 15


def test_xirr_invalid_inputs():
    assert kc.xirr([(date(2021, 1, 1), -1000), (date(2022, 1, 1), -10)])[0] is None
    assert kc.xirr([(date(2021, 1, 1), 1000)])[0] is None
    assert kc.xirr([(date(2021, 1, 1), -1000), (date(2021, 1, 1), 1100)])[0] is None


# ---------------------------------------------------------------- CAGR, drawdown, TWR
def test_cagr_doubling_in_five_years():
    assert kc.cagr(100, 200, 5) == pytest.approx(14.8698355, abs=1e-6)   # 2 ** 0.2 - 1


def test_max_drawdown_and_recovery():
    s = pd.Series([100, 120, 90, 130], index=pd.date_range("2024-01-01", periods=4))
    dd, pk, low, rec = kc.max_drawdown(s)
    assert dd == pytest.approx(-25.0)
    assert pk == s.index[1] and low == s.index[2] and rec == s.index[3]


def test_drawdown_not_recovered():
    s = pd.Series([100, 80, 90], index=pd.date_range("2024-01-01", periods=3))
    assert kc.max_drawdown(s)[3] is None


def test_nav_removes_deposits():
    # day0 100, day1 110 (+10%), day2: 50 added and value 170 -> market return (170-50)/110-1 = 9.0909%
    eq = pd.Series([100.0, 110.0, 170.0], index=pd.date_range("2024-01-01", periods=3))
    nav = kc.nav_series(eq, {eq.index[2]: 50.0})
    assert nav.iloc[-1] == pytest.approx(1.2)          # 1.10 * 1.090909
    assert kc.max_drawdown(nav)[0] == 0.0              # deposits are not gains, no fall either


def test_deposit_cannot_hide_a_fall():
    # value falls 100 -> 80 while 30 is added: raw value rises to 110, NAV shows the 20% loss
    eq = pd.Series([100.0, 110.0], index=pd.date_range("2024-01-01", periods=2))
    nav = kc.nav_series(eq, {eq.index[1]: 30.0})
    assert nav.iloc[-1] == pytest.approx(0.8)


def test_yearly_returns_chain_to_total():
    idx = pd.to_datetime(["2022-06-01", "2022-12-30", "2023-12-29", "2024-12-31"])
    nav = pd.Series([1.0, 1.1, 0.99, 1.188], index=idx)
    yr = kc.yearly_returns(nav)
    assert list(yr.round(6)) == [10.0, -10.0, 20.0]
    assert math.prod(1 + yr / 100) == pytest.approx(nav.iloc[-1] / nav.iloc[0])


# ---------------------------------------------------------------- tax
def test_short_term_rate_change_july_2024():
    assert kc.cg_rules(date(2024, 7, 22))["st"] == 0.15
    assert kc.cg_rules(date(2024, 7, 23))["st"] == 0.20
    assert kc.cg_rules(date(2024, 7, 23))["lt"] == 0.125


def test_fy_tax_short_term_old_and_new():
    assert kc.fy_tax(2023, [(date(2023, 9, 1), "ST", 100000)])[0] == pytest.approx(15600)   # 15% + 4%
    assert kc.fy_tax(2025, [(date(2025, 9, 1), "ST", 100000)])[0] == pytest.approx(20800)   # 20% + 4%


def test_fy_tax_long_term_exemption():
    # (3,00,000 - 1,25,000) * 12.5% * 1.04 = 22,750
    assert kc.fy_tax(2025, [(date(2025, 9, 1), "LT", 300000)])[0] == pytest.approx(22750)
    # FY 2019-20: (2,00,000 - 1,00,000) * 10% * 1.04 = 10,400
    assert kc.fy_tax(2019, [(date(2019, 9, 1), "LT", 200000)])[0] == pytest.approx(10400)
    # before FY 2018-19 long-term equity gains were exempt
    assert kc.fy_tax(2016, [(date(2016, 9, 1), "LT", 500000)])[0] == 0


def test_fy_tax_set_off_and_carry_forward():
    # short-term loss 50,000 against long-term gain 2,00,000 -> 1,50,000; minus 1,25,000 -> 25,000 * 13%
    tax, carry, _ = kc.fy_tax(2025, [(date(2025, 6, 1), "ST", -50000), (date(2025, 8, 1), "LT", 200000)])
    assert tax == pytest.approx(3250) and carry == {"st": 0.0, "lt": 0.0}
    tax1, carry1, _ = kc.fy_tax(2025, [(date(2025, 6, 1), "ST", -50000)])
    assert tax1 == 0 and carry1["st"] == 50000
    tax2, carry2, _ = kc.fy_tax(2026, [(date(2026, 6, 1), "ST", 80000)], carry1)
    assert tax2 == pytest.approx(30000 * 0.208) and carry2["st"] == 0


def test_long_term_loss_not_used_against_short_term_gain():
    tax, carry, _ = kc.fy_tax(2025, [(date(2025, 6, 1), "LT", -40000), (date(2025, 8, 1), "ST", 100000)])
    assert tax == pytest.approx(20800) and carry["lt"] == 40000


def test_financial_year():
    assert kc.fy_of(date(2025, 3, 31)) == 2024 and kc.fy_of(date(2025, 4, 1)) == 2025


# ---------------------------------------------------------------- Zerodha charges
def test_zerodha_buy_charges():
    c = kc.zerodha_charges("buy", 100000, date(2026, 1, 1))
    # STT 100 + stamp 15 + exchange 2.97 + SEBI 0.10 + GST 18% of 3.07 = 118.6226
    assert c["total"] == pytest.approx(118.6226, abs=1e-4) and c["brokerage"] == 0


def test_zerodha_sell_charges_include_dp():
    c = kc.zerodha_charges("sell", 100000, date(2026, 1, 1))
    assert c["stamp"] == 0 and c["dp"] == pytest.approx(15.93)
    assert c["total"] == pytest.approx(100 + 2.97 + 0.10 + 0.5526 + 15.93, abs=1e-4)


def test_point_in_time_membership():
    iv = pd.DataFrame({"current_symbol": ["AAA", "BBB", "CCC", "AAA"],
                       "start": ["2015-01-01", "2015-01-01", "2018-03-29", "2020-06-26"],
                       "end": ["2018-03-29", None, None, None]})
    sp = kc.pit_spans(iv, live=["AAA", "CCC", "DDD"], asof="2026-11-30")
    dates = pd.to_datetime(["2014-06-30", "2018-03-28", "2018-03-29", "2020-06-26", "2026-12-31"])
    cf = "2015-01-01"
    assert list(kc.member_mask(sp["AAA"], dates, cf)) == [True, True, False, True, True]
    assert list(kc.member_mask(sp["BBB"], dates, cf)) == [True, True, True, True, False]   # left: not in today's list
    assert list(kc.member_mask(sp["CCC"], dates, cf)) == [False, False, True, True, True]
    assert list(kc.member_mask(sp["DDD"], dates, cf)) == [False, False, False, False, True]  # joined after the table
    assert kc.pit_symbols(sp, "2016-01-01", "2017-12-31", cf) == ["AAA", "BBB"]
    assert kc.pit_symbols(sp, "2008-01-01", "2010-12-31", cf) == ["AAA", "BBB"]           # before 2015: Jan 2015 list


def test_point_in_time_files_have_right_sizes():
    import os
    root = os.path.join(os.path.dirname(__file__), "..", "data", "pit")
    for name, size in (("NIFTY50", 50), ("NIFTY100", 100)):
        sp = kc.pit_spans(pd.read_csv(os.path.join(root, f"{name}.csv"), dtype=str))
        for d in pd.date_range("2000-01-31", "2026-11-30", freq="QE"):
            assert sum(kc.member_mask(v, [d])[0] for v in sp.values()) == size, (name, d)
