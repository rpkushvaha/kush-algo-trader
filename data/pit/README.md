# Point-in-time index lists

`NIFTY50.csv` and `NIFTY100.csv`: who was in each index and when (start inclusive, end exclusive; empty end = still in),
from 1 Jan 2000 to 30 Nov 2026. Symbols are today's NSE tickers (or the last ticker of a company that no longer trades).
Nifty 100 = Nifty 50 + Nifty Next 50 (called CNX Nifty Junior before 2015). Demerger "dummy" lines and the Tata Motors DVR (an extra share class, 2016-2024) are removed.

## 2015 - 2026
Source: marketcalls/india-index-pit-universe (MIT licence, see LICENSE-marketcalls.txt), commit 10bd1e25 of 2 Dec 2026.
An independent reconstruction from NSE Indices press releases, checked against archived official constituent files.

## 2000 - 2014
Rebuilt for this app from NSE Indices (IISL) press releases on niftyindices.com: every Nifty 50 and Nifty Junior
inclusion / exclusion with its effective date is in `changes_2000_2014.csv` (with the press release file name).
The lists are rolled back from the official 1 Jan 2015 lists. Checks:
- every rollback step is consistent (a stock added must be in the later list, a stock removed must not), and both
  indices have exactly 50 members on every date;
- the rolled-back Nifty 100 on 1 Dec 2005 matches NSE's official CNX 100 launch list (press release of 28 Nov 2005)
  exactly, 100 of 100;
- Nifty 50 matches the monthly "Historical Nifty 50 Constituent Weights" dataset (Hugging Face, AMP4010) for
  2008-2014, apart from that dataset's month-end dating of 7 changes and the VSNL / Tata Communications rename.

Not official NSE data. To refresh the 2015+ part, copy `broad/intervals/NIFTY50.csv` and `NIFTY100.csv` from the
marketcalls repository and re-run the merge (old rows end on 2015-01-01 and join the rows that start then).
