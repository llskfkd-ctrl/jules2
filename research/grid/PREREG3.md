# Round 2, part B: trading rules from published research (written and committed BEFORE the first run on real data)

Request (12/2026): look for trading strategies and try to apply them. Code: `research/families2.py` (rules),
`research/round2_families.py` (evaluation). The code was only checked on a synthetic random walk
(`--synthetic`, nothing kept) before this file was committed.

Rules (parameters from the papers' descriptions, not fitted; 18 configurations in `families2.GRID`):
* **Gotobi / Tokyo fixing** (Ito & Yamada 2017, NBER w22820; Bessho, Sugimoto & Suzuki 2023, arXiv 2301.13204):
  on gotobi days (5, 10, 15, 20, 25, month end; weekend -> previous Friday; Japanese holidays ignored)
  long from 07 / 08 / 09 JST to 10 JST (b01-b03); short after the fix 10 JST -> 12 / 15 JST (b04-b05).
* **Local-hours depreciation** (Breedon & Ranaldo 2013, JMCB): long EURJPY 09-15 / 09-12 JST (b06-b07),
  short 08-17 / 08-12 London (b08-b09), both sleeves together (b10). Disclosure: round 1 already saw on
  2008-2021 that European hours drift down (`seasonality.py`), so b08-b10 are not a fresh hypothesis there.
* **Intraday momentum** (Gao, Han, Li & Zhou 2018 JFE; Elaut et al. 2018 JFM for FX): trade the sign of the
  move from the 02:00 server open to server hour k = 10 / 14 / 17, hold to 21:00 server; with no threshold or
  |move| >= 0.25 x average daily range (b11-b16).
* **Month-end London 4 pm fix reversal** (Evans 2018; Melvin & Prins 2015 JFE): last business day of the month,
  trade against the 14:00 -> 16:00 London move, exit 18:00 / 20:00 London (b17-b18).
No stop loss, no target (time exits only), one unit per trade, cost model of section 3 of the report (EURJPY:
real bar spread with 0.6 pip floor + commission 0.6 + slippage 0.3 + swaps).

Selection (walk-forward, same idea as `PREREG.md`): every January 2012..2026, score = annualised daily Sharpe of
each configuration's trades closed from 2008-01-01 up to that January (>= 40 trades); top-1 and equal-weight
top-3 trade the year; **only configurations with a positive score are eligible, otherwise stay flat**.
Benchmark: equal-weight average of all 18.

Success criterion (fixed now): on EURJPY over 2012-2026, top-1 or top-3 has PF >= 1.15, per-trade t >= 2, a
higher Sharpe than the equal-weight benchmark and is not negative in 2024-2026. Independent check: the same
rule on USDJPY (spread floor 0.6) and GBPJPY (floor 1.5), public H1 2008-2023-08; a result is called
"confirmed" only if the criterion also holds (over 2012-2023, recent = 2020-2023) on at least one of them.
Also reported: 2012-2019 / 2020-2026 / 2024-2026, Monte Carlo block bootstrap, Deflated Sharpe of the
hindsight-best configuration with N = 18.
