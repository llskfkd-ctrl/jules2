# Round 2, part C: one follow-up hypothesis on a pair never looked at (written BEFORE running it)

Part B (`PREREG3.md`) failed its criterion, but in hindsight one rule was positive on all three pairs tested
(EURJPY, USDJPY, GBPJPY): **b05 gotobi_fade_15** = on gotobi days short from 10:00 to 15:00 JST, after the
Tokyo fixing (Ito & Yamada 2017: the yen weakens into the 9:55 fix; the move then reverses). Because it was
picked in hindsight out of 18 x 3 results, it needs data that has not been looked at.

* Data: AUDJPY H1, GitHub `ejtraderLabs/historical-data` (`rawdata/ejtrader2/AUDJPYh1.csv`, prices / 1000),
  2012-11 .. 2022-03. The same source's EURJPY H1 has exactly the broker's server-time stamps (return
  correlation 1.000 at lag 0, verified before this file was written), so no conversion. Nothing else of this
  pair has been looked at.
* Costs: spread floor 1.0 pip (no spread column) + commission 0.6 + slippage 0.3 + EURJPY swap convention.
* Primary test, one hypothesis, one-sided: b05 on AUDJPY 2013-01-01 .. 2022-03-04 is **confirmed** only if
  PF >= 1.10 and per-trade t >= 1.65 (5 % one-sided). Nothing is tuned.
* Secondary, information only: b01 gotobi_long_7 (its 07-08 JST hour is the rollover hour, whose spreads this
  feed does not have -> not trusted), and the 18-rule walk-forward selection of part B on AUDJPY.
  `python research/round2_audjpy.py`
