# New bot (branch `claude/novy-pristup-ml`): development plan, written BEFORE the first training run

Nothing of the original bot's models / features / signal logic is used. Taken over: only the MT5 connection,
data download and order execution (`mt5_connector.py`), and the research cost model / bar backtester
(`research/common.py`, `research/bt.py`) so results are comparable with everything before.

## Method
* Features (`fxml/features.py`, 117, causal, `python -m fxml.test_leak` = no look-ahead): returns, EMA / SMA /
  moving medians, crossings, MACD, ADX, RSI / stochastic / CCI / Bollinger / z-scores / Donchian, volatility
  ratios, NR4 / NR7, previous day / week / month high-low, pivots, today's range, Tokyo range, round numbers,
  support / resistance from confirmed swing points (distance, touches, age, breaks), H1 and daily candlestick
  patterns (engulfing, pin bar, inside / outside, doji, runs), autocorrelation, variance ratio, skew, kurtosis,
  hour / weekday.
* Labels (`fxml/labels.py`): triple barrier per bar and side, net of costs: G1 stop 1.5 / target 2.0 ATR / 24 h,
  G2 2.0 / 3.0 / 48 h, G3 1.0 / 1.5 / 12 h.
* Models (`fxml/models.py`): logistic regression, LightGBM, ExtraTrees, kNN (PCA-15), MLP; long and short
  separately; walk-forward (`fxml/wf.py`): retrained every January on all data since 2008 up to the cut, last
  T+2 bars purged. Burn-in year 2011 (only to build the rank pools), out-of-sample years 2012-2023.
* Voting (`fxml/evaluate.py`): soft vote (mean percentile rank, top q of bars) or hard vote (>= 3 of 5 models
  in their top 20 %).

## Development menu and selection (fixed now)
12 variants = 3 geometries x {soft q = 0.05, 0.10, 0.20; hard 3 of 5}. Chosen: the highest daily Sharpe on
**fit = 2012-2021** with >= 150 trades and Sharpe > 0 on **val = 2022-2023**. Single models are reported for
information only. Deflated Sharpe with N = 12.

## Final test (after freezing; run once)
* EURJPY 2024-01-01 .. 2026-12-04 with models retrained each January 2024, 2025, 2026 exactly as in development.
* The same frozen method retrained from scratch on USDJPY, GBPJPY (public H1) and AUDJPY (other MT5 feed),
  out-of-sample 2012-2023 / 2013-2022.
* Success: EURJPY 2024-2026 PF >= 1.15 and per-trade t >= 1.65, and net positive on at least 2 of the 3 other
  pairs. Otherwise the bot is reported as not proven and not recommended for real money.

## Iteration 1 result (development data only, `fxml/logs/dev_iter1.log`, `fxml/out/dev_results.json`)
A coding error (missing predictions ranked as the highest score) was found in the first evaluation and fixed
(`evaluate.ranks`); no model was retrained. Fixed results, fit 2012-2021 / val 2022-2023 Sharpe:
G2 hard 0.68 / −0.05, G2 soft q.05 0.64 / −0.36, G2 soft q.10 0.50 / −0.36, G1 soft q.05 0.17 / −0.06,
**G1 soft q.10 0.10 / 0.31** (= the variant the rule above selects), ... G3 all negative.
The selected variant has no meaningful edge on fit (PF 1.01, t 0.32). Testing it would spend the 2024-2026
period for nothing, so the final test is **not** run for it (decision taken before any 2024+ prediction exists).

## Iteration 2 (written before running it)
Observation from iteration 1: longer horizons were better on fit (costs weigh less), all variants weak on val.
Two pre-declared changes, nothing else:
* geometries G4 (stop 2.5 / target 4.0 ATR / 96 h) and G5 (2.0 / 4.0 / 72 h) next to G2;
* pooled training: rows of USDJPY and GBPJPY (public H1, features are scale-free) are ADDED to the EURJPY
  training set (models still predict EURJPY only). AUDJPY stays out, as an untouched check.
Menu: {G2, G4, G5} x {EURJPY only, pooled} x {soft q 0.05, soft q 0.10, hard 3 of 5}; together with iteration 1
N = 27 variants tried (used for the Deflated Sharpe).
Selection: highest fit Sharpe over all 27 with >= 150 fit trades, val Sharpe > 0 **and fit t >= 2**. If no
variant passes, development has failed and no test is run. Otherwise the final test of the section above is
run once for the chosen variant (AUDJPY: method retrained on AUDJPY alone, and if pooled, pooled with
USDJPY / GBPJPY rows as in development).
