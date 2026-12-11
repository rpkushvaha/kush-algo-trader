# Point-in-time index lists

`NIFTY50.csv` and `NIFTY100.csv`: who was in each index and when (start inclusive, end exclusive; empty end = still in).
Covered from 1 Jan 2015 to 30 Nov 2026. Demerger "dummy" lines are removed.

Source: marketcalls/india-index-pit-universe (MIT licence, see LICENSE-marketcalls.txt),
commit 10bd1e25 of 2 Dec 2026. It is an independent reconstruction from NSE Indices press releases,
checked against archived official constituent files (no unexplained differences). Not official NSE data.

To refresh: copy `broad/intervals/NIFTY50.csv` and `NIFTY100.csv` from that repository, drop rows whose
`symbol_at_entry` starts with DUMMY, and keep the columns current_symbol, symbol_at_entry, start, end, company.
