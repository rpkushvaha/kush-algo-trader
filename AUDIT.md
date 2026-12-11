# Kush Algo Trader – audit and upgrade (v2.0, 11 Dec 2026)

Priority used: data accuracy > calculation accuracy > risk control > realistic execution > performance > design.

## Readiness: AMBER – research and paper trading only

The engine's calculations are tested and reconciled. Since v2.1 backtests from 2015 use real (point-in-time)
index lists; earlier years and merged / delisted companies without prices are still not validated (see D1).
No live trading exists in the app.

## Findings

| # | Area | Finding | Severity | Status in v2.0 |
|---|------|---------|----------|----------------|
| D1 | Data | Backtests use today's Nifty 50 / Next 50 lists for all past years (survivorship bias). Research suggests 2–5% a year overstatement. | Critical | **Mostly fixed in v2.1** for 2015 onwards: point-in-time Nifty 50 / Nifty 100 lists (data/pit, from marketcalls/india-index-pit-universe, rebuilt from NSE press releases and checked against archived official lists). C and C+ rank only real members on each date; ex-members are sold at the next rebalance. Before 2015 the Jan 2015 list is used (status PARTLY VERIFIED). Merged / delisted companies with no Yahoo prices cannot be picked; the app lists them and shows the % of members with prices. A real Nifty200 Momentum 30 ETF is shown as a reality check. |
| D2 | Data | Yahoo Finance is free and unofficial; prices are split/dividend-adjusted; old data has bad ticks. | High | Cleaner for spikes, unadjusted splits and bad opens (since v1.26); new Data quality table (coverage, missing %, cleaned). Licensed data (NSE/vendor) still needed for validation. |
| C1 | Returns | With monthly deposits, "Return by year" and "Worst fall" were computed on the raw value, so deposits inflated yearly returns and hid falls. | Critical | Fixed: time-weighted unit values (NAV) remove deposits; yearly returns and drawdown use them. XIRR kept for the investor's own return. |
| C2 | Tax | One tax rate (today's) applied to every year; short- and long-term decided on the first purchase date even after top-ups. | High | Fixed: rates by sale date (10%/15%/20% short-term; long-term exempt to Mar 2018, 10% above ₹1 L, 12.5% above ₹1.25 L), cess 3%/4%, set-off and carry-forward, FIFO lots. Surcharge and 2018 grandfathering not modelled. |
| C3 | Accounting | Tax could be paid with money that was invested, leaving negative cash. | High | Fixed: shares are sold (FIFO) to pay the bill; ledger checks stop silent errors. |
| C4 | Reproducibility | Buy order came from a Python set, so the same backtest could give different results on each run. | High | Fixed: ranked order. Test added. |
| C5 | Costs | Flat 0.2% per side for every trade. | Medium | Itemised Zerodha delivery charges per order (STT, stamp, NSE, SEBI, GST, DP ₹15.93 per stock sold) plus configurable slippage. Today's rates are used for every year. |
| C6 | Benchmark | Nifty 50 price index without dividends (understates an index fund by ~1.5%/yr). | High | Benchmark is now the NIFTYBEES ETF (dividends and fund costs included) where Yahoo has it, else Nifty 50 + an estimated 1.3%/yr, labelled. Same deposits and tax-at-sale. |
| C7 | XIRR | Own bisection without input checks. | Medium | kush_calc.xirr: validated against Excel's documented example, explicit errors, never replaced by CAGR. |
| C8 | v1.42 bug | Substitute list carried over months re-bought stocks while the market filter said cash. | Critical | Fixed in v1.44; test added (`test_cash_filter_buys_nothing`). |
| E1 | Execution | Signals at the close, fills at the next open plus slippage – no look-ahead. No circuit limits, partial fills or suspensions. | Medium | Documented; missing prices delay a sale and are logged. |
| R1 | Risk | Only max drawdown and win rate. | Medium | Added volatility, Sharpe, Sortino, Calmar, recovery date, holding days, turnover, charges and tax totals. |
| V1 | Validation | No out-of-sample or sensitivity checks. | High | Added sub-period returns (2000–05 … 2023–now, 2008, Covid, 2022) and sensitivity runs (slippage 0.25/0.45%, 5/10/12 stocks, 100/150-day filter, no filter). Parameters are not tuned on them. |
| B1 | Broker | No Zerodha connection exists; orders are placed by hand. | – | Unchanged by design (planned later: Kite Connect, manual confirmation, kill switch, static IP). |
| S1 | Security | GitHub token in Streamlit Secrets, private data repo. | Low | OK. No secrets in code. |

## Formulas (C+)

- Eligible: close > 200-day SMA and score > 0. Score = (126-day return + 252-day return) / 2 ÷ (std of daily returns over 252 days × √252).
- Hold top N (default 8) equal-weight; keep a holding while ranked within the top 2N.
- Market filter: Nifty 50 close > its 200-day SMA at the month-end close; otherwise all cash.
- Decision at the last trading day's close; execution at the next open. Monthly deposits buy new picks and top up holdings below an equal share; nothing is sold just to rebalance weights.

## Tests (`python -m pytest -q`)

- `tests/test_calc.py` – 20 tests with independent expected values (Excel XIRR example 37.3362535%, hand-worked TWR, drawdown, tax cases, charge arithmetic).
- `tests/test_app_pipeline.py` – 14 tests running the real app with fake Streamlit and seeded random prices: pages load; ledger reconciles under 6 configurations; repeatable results; cash filter buys nothing; deposits are not profit.
- Result on 11 Dec 2026: 34 passed, 0 failed.

## Not done (needs data, money or a decision)

1. Prices of merged / delisted members (not on Yahoo) – would need NSE bhavcopy archives with corporate-action adjustment; membership before 2015 – needs press releases from 2000–2014.
2. Raw (unadjusted) price set and corporate-action table – Yahoo provides adjusted prices only.
3. Live trading through Zerodha – not built; requires Kite Connect (₹500/month), static IP and the user's approval.
4. Sector exposure, liquidity-based slippage, circuit and suspension handling, VWAP fills.
5. Walk-forward with parameter selection – parameters were fixed by the user's design choices, not optimised; old periods (2000–2015) act as out-of-sample checks, still affected by D1.
