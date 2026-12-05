# EURJPY bot – quantitative research report (12/2026)

## 0. Summary
**Result: no new strategy is recommended for real money. The frozen primary candidate E failed the final
out-of-sample test** (2024-01 .. 2026-12: 168 trades, −739 pips, PF 0.57, Sharpe −1.52, losing in all three
years; Monte Carlo P(loss) 99 %). Of the five frozen candidates only C (breakout + LightGBM filter) was
positive (+273 pips, PF 1.14, Sharpe 0.22, t = 0.39 – not significant). The original bot's H1 default
configuration was positive on the same period (+853 pips, PF 1.40, Sharpe 0.86, t = 1.43), and so was the
recommended M15 configuration (seed 0 / 1: PF 1.11 / 1.07, t 2.43 / 1.72, losing year 2025), but both were
tuned in earlier sessions on data that include 2024-2026, so they are not clean out-of-sample results either
(section 2), and the M15 edge disappears with one extra pip of cost per trade (PF 1.04 / 1.01).

What the work did deliver:
* a leak-free research framework (fixed chronological splits, one data loader that physically cuts the test
  period, freeze + hash + run-once protocol, causality and parity tests, registry of 6 688 runs);
* a realistic, uniform cost model applied to the original bot too, and an honest baseline of the original bot;
* `breakout_bot.py`, a small MT5 bot whose live decision path is tested to reproduce the backtest trade for
  trade (useful as a template, not as a money-maker);
* evidence on what does *not* work on EURJPY H1 after costs (sections 6, 9) and why the selected candidate
  failed (section 10): its development edge was not significant once the number of tried configurations is
  accounted for (deflated Sharpe ratio 0.43 already at 50 effective trials).

Positive development results (E: Sharpe 0.74 / 0.50 / 1.31 on 2008-16 / 2017-21 / 2022-23, 14 of 16 years
profitable, robust to 2× costs, Monte Carlo P(loss) 0.3 %) did **not** carry over to 2024-2026. That is
the most important finding of this report.

## 1. Data
| dataset | source | period | use |
|---|---|---|---|
| EURJPY M5/M15/M30/H1/H4, broker | user upload (RoboForex-ECN MT5 export) | 2016-12-05 .. 2026-12-04 | primary: all splits, original bot |
| EURJPY H1, public | GitHub `TheSnowGuru/Stocks-Futures-Financial-Time-series-Tick-Bar-Data` (UTC) | 2007-08 .. 2023-09 | extends TRAIN back to 2008; independent-feed check |
| GBPJPY, USDJPY H1, public | same repository | 2007-09 .. 2023-09 | cross-pair robustness (frozen parameters) |
| EURJPY M15 (other MT5 feed) | GitHub `ejtraderLabs/historical-data` | 2012-11 .. 2022-03 | only used to verify the time-zone convention |

* Public UTC timestamps were converted to broker server time (New York + 7 h). Check against broker H1 on
  2016-12..2023-09: identical timestamps, median price difference 0.1 pip, return correlation 0.90.
* SHA-256 of the broker files: `research/data_hashes.txt`.
* The broker's recorded spread is the bar minimum and is inconsistent over time (median 09-20 h: 0.1 pip in 2022,
  2.0 pip in 2025, 0.0 in 2026) → not trusted as cost, only as a floor input (see 3).

## 2. Chronological splits (fixed before the first experiment, `research/common.py`)
| split | period | role |
|---|---|---|
| train_ext | 2008-01-01 .. 2016-12-31 (public H1) | development (H1 strategies only) |
| train | 2017-01-01 .. 2021-12-31 | development, parameter search |
| val | 2022-01-01 .. 2023-12-31 | model / parameter selection |
| **test** | **2024-01-01 .. 2026-12-04** | **final out-of-sample, run once after freezing** |

"fit" = train_ext + train (2008-2021): the only period the optimisers' objective sees.
All research scripts load data through `experiment.dev_data()`, which cuts the data at 2023-12-31, so the test
period cannot influence features, signals or selection. Only `final_oos.py` reads the full data, refuses to run
if candidates / code / data changed after `freeze`, and refuses a second run.

Caveat (contamination of the baseline): the original bot's configuration (`.env.odporucane`) was tuned in
earlier sessions on the same broker data 2016-2026, including the years used here as validation and test
(EXPERIMENTY.md reports per-year results up to 2026). The baseline's test numbers are therefore optimistic;
the new candidates never saw 2024+.

## 3. Cost model (identical for every strategy, including the original bot)
per round trip: spread = max(0.6 pip, recorded bar spread) + commission 0.6 pip (RoboForex ECN ≈ $4.3/lot)
+ slippage 0.3 pip; swap +0.1 / −1.45 pip per night (long / short, Wednesday ×3). Long pays spread at entry,
short at exit; short stops trigger on ask. The original bot is run unchanged through
`research/run_original.py`, which only sets `SPREAD_PIPS=0.6`, `SLIPPAGE_PIPS=0.9` (commission + slippage).
Stress tests: costs ×1.5, ×2, +1 pip.

## 4. Framework
| file | purpose |
|---|---|
| `research/common.py` | splits, cost model, data loaders (time-zone conversion) |
| `research/bt.py` | numba backtester; **trade-for-trade identical to `engine.simulate`** (`research/tests/test_parity.py`) |
| `research/metrics.py` | net pips, PF, Sharpe, Sortino, max DD, Calmar, expectancy, t-stat, exposure, regimes, years |
| `research/experiment.py` | runner + registry (`results/registry.jsonl(.gz)`: params, seed, data hash, git rev, metrics per split) |
| `research/strategies.py` | candidate families (causal indicators) |
| `research/optimize.py` | random search, Optuna TPE (Bayesian), genetic algorithm – objective on FIT only |
| `research/select.py` | top-K by objective → plateau test (±15 % perturbations) → validation |
| `research/meta.py` | ML meta-filter (walk-forward, yearly retraining on past trades only) |
| `research/robust.py` | costs, delays, seeds, sweeps, Monte Carlo, regimes, other feed, other pairs |
| `research/final_oos.py` | freeze + single final test |
| `research/run_original.py`, `eval_original.py` | original bot baseline (engine unchanged) |
| `breakout_bot.py` | live/signal/backtest implementation of the final candidate (MT5) |

## 5. The original bot (baseline)
Run unchanged (`engine.run_backtest`, monthly walk-forward on a 5-year window) through
`research/run_original.py` with the cost model of section 3. Its walk-forward starts in 2017 (broker data begin
2016-12), so it has no train_ext period.

| configuration | split | trades | net pips | PF | Sharpe | max DD | t |
|---|---|---|---|---|---|---|---|
| H1 default (`.env.example`), seed 0 | train 2017-21 | 197 | −285 | 0.90 | −0.24 | 658 | −0.58 |
| | val 2022-23 | 153 | +333 | 1.11 | 0.38 | 477 | 0.50 |
| M15 recommended (`.env.odporucane`), seed 0 | train 2017-21 | 5 603 | +7 412 | 1.11 | 0.58 | 3 742 | 3.01 |
| | val 2022-23 | 3 327 | +7 753 | 1.14 | 0.86 | 4 417 | 3.08 |
| M15 recommended, seed 1 | train 2017-21 | 5 579 | +7 923 | 1.12 | 0.62 | 3 227 | 3.22 |
| | val 2022-23 | 3 399 | +9 003 | 1.16 | 0.99 | 4 785 | 3.56 |

The M15 configuration holds up after realistic costs on 2017-2023 (pips summed over up to 7 simultaneous
positions, hence the large drawdowns in pips), but its edge is thin: ≈ 1.3-2.6 pips per trade.

Weaknesses of the original system found while reproducing it:
* **cost sensitivity / realism**: the earlier reports used a 0.3 pip spread; with spread ≥ 0.6 + commission
  0.6 + slippage 0.3 the M15 configuration's edge shrinks markedly (see table above);
* **contaminated configuration**: settings were tuned on 2016-2026 per-year results (EXPERIMENTY.md), so its
  2022-2026 numbers are in-sample; the README's real-account gate also includes the tuning years;
* **seed noise**: LightGBM seeds change individual trades; `MODEL_SEEDS=3` averages but results still move
  between seeds (seed 0 vs 1 above);
* **complexity / compute**: 3 voters, MTF regression over 5 timeframes, pyramiding up to 7 positions, many
  interacting filters → ≈ 2.5 h per walk-forward run, hard to test robustly;
* **spread data**: `MAX_SPREAD_PIPS=2` filters on the recorded bar spread, whose definition changes over time
  (6-13 % of bars > 2 pip in 2024-26 vs < 1 % in 2017-23) → the filter behaves differently in recent years;
* live and backtest code are separate implementations (risk of divergence); the new bot uses one path.

## 6. Approaches tested (development data only, 2008-2023)
All numbers in this section: net of the cost model above, daily Sharpe (annualised, by exit day), pips per
1 unit. "fit" = 2008-2021, "val" = 2022-2023. Every run is in `research/results/registry.jsonl.gz`
(6 688 runs: params, seed, data hash, git revision, metrics per split).

### 6.1 Strategy families with textbook parameters (`explore_families.py`, 70 configurations)
| family | configs | best fit Sharpe | median fit Sharpe | median val Sharpe | share fit > 0 |
|---|---|---|---|---|---|
| Donchian / channel breakout (H1) | 24 | 0.32 | 0.02 | 0.20 | 50 % |
| time-series momentum (daily z, H1 execution) | 8 | 0.34 | −0.12 | −0.44 | 25 % |
| EMA cross | 6 | 0.22 | 0.08 | −0.52 | 67 % |
| RSI mean reversion | 12 | −0.05 | −0.32 | −1.27 | 0 % |
| Bollinger mean reversion | 8 | −0.54 | −0.77 | −0.97 | 0 % |
| Tokyo-range breakout (default params) | 12 | −0.10 | −0.30 | 0.53 | 0 % |

Short-horizon mean reversion loses after costs in every variant. Hour-of-day seasonality (`seasonality.py`) is
weak: European hours drift down ≈ 2.4 pip/day (t ≈ −2.2), and hours 23-01 are a rollover bid/ask artefact,
not a tradable edge. Daily z-score mean reversion (`zrev_daily`) is the mirror image of the breakout: it loses
2008-2016 and wins 2017-2021.

### 6.2 Parameter optimisation (random search, Optuna TPE, genetic algorithm – objective on FIT only)
Objective = fit daily Sharpe − 0.5·max(0, share of losing years − 0.3); < 150 trades → rejected.
Top-K per family → plateau test (30 random ±15 % perturbations of all parameters; robust if the median
perturbed objective ≥ 0.6 × the original and ≥ 0.15).

| family | runs | best fit obj | plateau-robust in top-K | best robust: fit → val Sharpe | verdict |
|---|---|---|---|---|---|
| EMA cross | 1 206 | 0.78 | 0 / 10 | – (spike; val of perturbed −0.5) | rejected |
| TSMOM | 1 268 | 0.45 | 4 / 12 | 0.51 → 0.37 (perturbed val 0.19) | weak |
| Donchian (wide space, N ≤ 720) | 2 886 | 0.58 | 20 / 20 | 0.58 → −0.04 | fit overfit, val ≈ 0 |
| Tokyo-range breakout | 1 272 | 0.57 | 9 / 12 | 0.57 → 0.74 (perturbed val 0.57) | **kept (D)** |

Lesson: a wider search raised the fit Sharpe of the breakout from ≈ 0.50 to 0.58 and dropped val to ≈ 0. The
optimisers find in-sample structure that does not persist; the robust signal is the simple, coarse version.
Walk-forward re-optimisation (`exp_wfo.py`: re-select the breakout parameters every year on the trailing
data) was *worse* (Sharpe 0.11, 2014-2023) than one fixed parameter set (0.29), and 88 % of the coarse
breakout grid (`exp_landscape.py`, `donchian_landscape.csv`) is profitable 2014-2023 → no need for frequent
re-tuning, and it would add noise.

### 6.3 The breakout signal (candidate A)
Long when the H1 close makes a new 240-bar (≈ 10 trading days) closing high, short on a new low; initial stop
1 × ATR(14), ATR trailing stop 4 × ATR, reverse on an opposite signal, flat over the weekend. Three
parameters, chosen by fit Sharpe on a coarse grid, N = 240 partly also by val (disclosed).
* positive every year 2008-2016, flat to negative 2017-2021 on **both** the broker and the public feed (so a
  regime, not a data artefact), positive 2022. Volatility-regime and trend filters did not fix 2017-21.
* timeframe check: the same rule on M15 / H1 / H4 behaves alike (no timeframe free lunch).

### 6.4 ML meta-filter on the breakout (candidates B, C)
Primary signals from A; a classifier predicts whether the trade will be profitable from 55 causal inputs
(the original bot's `features.make_features` + daily trend z-scores + direction). Retrained every January on
trades that **exited** before that date, threshold = median of the training predictions (trade only the better
half), no model before 2012 (pass-through). Logistic regression (C = 0.05) vs LightGBM (5 seeds):

| | train 2017-21 Sharpe | val 2022-23 Sharpe | val max DD (pips) |
|---|---|---|---|
| A (no filter) | −0.33 | 0.44 | 952 |
| B logit | 0.28 | 1.07 | 374 |
| C LightGBM (seeds 0-4) | 0.03 (seeds: 0.03-0.21) | 0.81 (0.81-0.90) | 470 |

Sensitivity of B (`q` = traded share, `C` = regularisation): q 0.3/0.4/0.5/0.6/0.7 → train −0.07 / 0.04 / 0.28
/ 0.14 / 0.13, val 0.97 / 1.02 / 1.07 / 0.69 / 0.70; C 0.005 / 0.05 / 0.5 → train 0.13 / 0.28 / 0.23, val 0.69 /
1.07 / 1.14. Every setting beats the unfiltered signal in train and val; the size of the gain is noisy. The
logistic model was chosen (equal fit, deterministic, simpler). Note the filter *lowers* train_ext 2008-16
(0.75 → 0.59): in strong-trend years it removes winners too.

### 6.5 Tokyo-range breakout (candidate D)
Range = high/low of 03:00-10:59 server time; from 11:00 to 15:59 enter on a close beyond the range ± 0.5 × ATR
buffer (first breakout per day, only if range/ATR(14) ≤ 2.0); stop 2 × range-ATR unit, target 2 × range,
flat at 22:00. Positive in all three development splits (Sharpe 0.50 / 0.51 / 0.72), uncorrelated with B
(daily correlation −0.01). Weak points: two parameters sit at the edge of the search box (start hour, rmax),
it is sensitive to the start hour and the range filter, and it loses on GBPJPY.

### 6.6 Portfolio (candidate E = ½ B + ½ D)
Two uncorrelated sleeves at equal risk. The best development profile of everything tested (table 7).

### 6.7 Other things tried and dropped
* position sizing: fixed-fractional risk on the initial stop is slightly better than fixed lots in every split
  (after fixing a bug where the recorded stop was the final trailing stop); no Kelly / martingale.
* volatility-regime filter, trend-EMA filter, time-based exit on the breakout → no robust gain, removed.
* combinations with the original bot's signals were not pursued (see 5: its cost of computation is high and its
  development-period edge is not independent of its tuning history).

## 7. Candidates on development data (`research/summary_dev.py`, pips, cost model included)
| candidate | train_ext 08-16 Sharpe / PF | train 17-21 Sharpe / PF | val 22-23 Sharpe / PF | val max DD | trades/yr |
|---|---|---|---|---|---|
| A breakout | 0.75 / 1.42 | −0.33 / 0.86 | 0.44 / 1.20 | 952 | 63 |
| B breakout + logit filter | 0.59 / 1.38 | 0.28 / 1.16 | 1.07 / 1.70 | 374 | 42 |
| C breakout + LightGBM filter | 0.62 / 1.39 | 0.03 / 1.02 | 0.81 / 1.51 | 470 | 45 |
| D Tokyo-range breakout | 0.50 / 1.27 | 0.51 / 1.27 | 0.72 / 1.45 | 235 | 28 |
| **E = ½ B + ½ D** | **0.74 / 1.34** | **0.50 / 1.21** | **1.31 / 1.60** | **157** | 70 |

Percent-of-equity view (each trade risks 0.5 % at its initial stop; E: 0.25 % per sleeve): E +36 % (2008-16),
+13 % (2017-21), +18 % (2022-23), max DD 5.7 % / 7.1 % / 2.8 %.

## 8. Robustness (development data, `research/robust.py`, `results/robust_*.json`)
| | A | B | C | D | **E** |
|---|---|---|---|---|---|
| fit Sharpe (2008-21) | 0.49 | 0.50 | 0.48 | 0.49 | **0.66** |
| cost × 1.5 / × 2 | 0.41 / 0.33 | 0.46 / 0.40 | 0.47 / 0.38 | 0.41 / 0.33 | 0.59 / 0.50 |
| cost + 1 pip | 0.39 | 0.44 | 0.45 | 0.39 | 0.56 |
| entry 1 bar (1 h) late | 0.14 | 0.09 | 0.26 | 0.03 | 0.10 |
| val Sharpe, cost × 2 | 0.28 | 1.04 | 0.81 | 0.58 | 1.20 |
| MC block bootstrap fit: Sharpe p5 / P(loss) | 0.11 / 2.2 % | 0.10 / 2.0 % | 0.08 / 2.4 % | 0.08 / 2.7 % | **0.28 / 0.3 %** |
| MC block bootstrap val: Sharpe p5 / P(loss) | −0.87 / 27 % | 0.07 / 4.2 % | −0.29 / 9.3 % | −0.30 / 11 % | **0.42 / 1.0 %** |
| MC trades fit: max DD p95 (pips) | 2 124 | 1 830 | 1 983 | 1 118 | **910** |
| positive years 2008-2023 | 11 / 16 | 12 / 16 | 12 / 16 | 10 / 16 | **14 / 16** |
| 1-D parameter sweeps ×0.6-1.5: share fit > 0 / val > 0 | 100 % / 89 % | 100 % / 100 % | 100 % / 100 % | 92 % / 86 % | (members) |
| EURJPY 2nd feed 2017-23 | −0.02 | 0.29 | 0.13 | 0.52 | **0.52** |
| GBPJPY 2008-23 (+1 pip) | 0.35 | 0.42 | 0.43 | −0.24 | 0.25 |
| USDJPY 2008-23 | 0.12 | 0.03 | 0.11 | 0.54 | 0.25 |

Regimes (trailing 60-day D1 z-score) 2008-2023, E: bull 142 trades / +430 pips / PF 1.35, bear 148 / +1 371
/ 1.79, sideways 832 / +1 889 / 1.25 – profitable in all three.

Execution delay: a full 1-hour delay destroys most of the edge (all candidates), so the signal must be
executed at the open of the next bar. Re-pricing entries on M5/M15 data (`exp_delay.py`) shows minute-level
delays are harmless: E Sharpe 0.56-0.80 for 5-45 min delays; D alone 0.60 (5 min), 0.41 (15 min), 0.25
(30 min); B is unaffected. The live bot acts within seconds of the bar close.

ML seeds: B is deterministic (logistic regression); C varies by seed (fit 0.48-0.54, val 0.81-0.90).

## 9. Final out-of-sample test (run once, 2024-01-01 .. 2026-12-04, `research/final_oos.py`)
Frozen 2026-12-04 (`research/frozen/FROZEN.json`: SHA-256 of candidates, research code and data; commit
`911c845`), then run exactly once on the full data with new seeds (101-103). Integrity check: the run
reproduces every deterministic candidate's development numbers exactly (C differs slightly – other seeds).

| | trades | net pips | PF | Sharpe | Sortino | max DD | expectancy | win rate | t | years 2024 / 2025 / 2026 |
|---|---|---|---|---|---|---|---|---|---|---|
| A breakout | 185 | −729 | 0.80 | −0.54 | −1.15 | 1 511 | −3.9 | 28 % | −0.96 | +464 / −1 081 / −112 |
| B breakout + logit | 103 | −561 | 0.69 | −0.72 | −1.30 | 734 | −5.5 | 28 % | −1.27 | −94 / −374 / −94 |
| C breakout + LightGBM | 103 | +273 | 1.14 | 0.22 | 0.63 | 845 | +2.7 | 30 % | 0.39 | +872 / −538 / −61 |
| D Tokyo-range breakout | 65 | −917 | 0.41 | −1.59 | −1.82 | 971 | −14.1 | 38 % | −2.89 | −246 / −395 / −276 |
| **E = ½ B + ½ D (primary)** | 168 | **−739** | **0.57** | **−1.52** | −2.23 | 756 | −4.4 | 32 % | −2.71 | −170 / −384 / −185 |
| original H1 default (seed 0) | 113 | +853 | 1.40 | 0.86 | 1.33 | 335 | +7.5 | 58 % | 1.43 | +206 / −125 / +772 |
| original M15 recommended, seed 0 | 3 501 | +5 786 | 1.11 | 0.60 | – | 4 059 | +1.7 | – | 2.43 | +1 781 / −1 467 / +5 472 |
| original M15 recommended, seed 1 | 3 473 | +4 098 | 1.07 | 0.43 | – | 3 905 | +1.2 | – | 1.72 | +1 798 / −1 605 / +3 905 |

E in % of equity (each sleeve trade risks 0.25 % at its initial stop, simple sum): −12.4 % over the test,
2024 / 2025 / 2026 = −4.9 / −5.0 / −2.4 %, max DD 12.6 %, PF 0.56, Sharpe −1.69.

Stress on the test period (Sharpe): E cost ×2 −1.84, delay 1 bar −1.10; C cost ×1.5 0.06, cost ×2 −0.19,
delay 1 bar −0.64; original H1 cost +1 pip 0.74; original M15 cost +1 pip: seed 0 PF 1.04 / Sharpe 0.23 / t 0.96, seed 1 PF 1.01 / 0.07 / 0.26
(the M15 edge is about one pip per trade). C seeds 101 / 102 / 103: 0.22 / 0.27 / 0.23.

Monte Carlo on the test trades (5 000 resamples, trade bootstrap / 20-day block bootstrap of daily P&L):
| | P(loss) trades | P(loss) blocks | Sharpe p5 / median | max DD p95 |
|---|---|---|---|---|
| A | 83 % | 74 % | −2.73 / −0.60 | 2 559 |
| B | 89 % | 85 % | −2.27 / −0.71 | 1 338 |
| C | 37 % | 43 % | −1.72 / 0.15 | 1 372 |
| D | 99.9 % | 99.8 % | −2.44 / −1.65 | 1 522 |
| E | 99.4 % | 99.3 % | −2.88 / −1.53 | 1 222 |
| original H1 default | 7 % | 6 % | −0.03 / 0.79 | 646 |
| original M15 recommended s0 / s1 | – | 14 % / 22 % | −0.33 / 0.59, −0.46 / 0.42 | 8 684 / 8 763 |

Regimes on the test period (trades / net pips / PF): E bull 38 / −74 / 0.75, bear 14 / −121 / 0.26,
sideways 116 / −544 / 0.56; original H1 default bull 25 / −16 / 0.97, bear 21 / +453 / 2.46, sideways
67 / +416 / 1.32.

## 10. Why the candidates failed (post-mortem – diagnostics only, nothing re-tuned)
* **Not costs, not data.** Per trade, gross P&L turned negative: B +9.7 (2008-16) / +7.8 (2017-23) → −3.2 pips
  (2024-26); D +7.9 / +6.4 → −12.0 pips. Costs rose (1.66 → 2.16 pip per trade because the recorded spread is
  wider in 2024-26), but even at zero cost E would have lost. Bar counts and volatility in 2024-26 are normal
  (ATR 19-25 pips, like 2022-23).
* **Regime.** 2024-26 EURJPY trended up (155 → 184) with sharp reversals (carry unwind 08/2024, interventions).
  Breakout longs lost (A long PF 0.56); Tokyo-range breakouts failed on both sides (D short PF 0.25).
* **Selection bias (the main methodological lesson).** The search tried ≈ 6 500 configurations with
  ≥ 150 trades; the cross-trial standard deviation of the annual fit Sharpe was 0.31. The Deflated Sharpe Ratio
  of E's fit Sharpe (0.66 over 2008-21, skew/kurtosis-adjusted) is 0.79 / 0.43 / 0.19 / 0.01 for 10 / 50 /
  200 / 6 531 effectively independent trials. Even a conservative 50 independent trials makes E's development
  edge indistinguishable from the best of noise. Plateau tests, cost stress, bootstrap Monte Carlo, other
  feeds and other pairs all passed – none of these corrects for how many strategies were looked at, and
  bootstrap Monte Carlo on in-sample trades inherits the in-sample edge. The validation period (2 years,
  75-130 trades) was too short and was looked at many times (N = 240 and the meta filter were chosen partly
  on it), so it did not act as an independent check.
* What would have been needed: DSR / White's reality check as a gate before freezing, a longer untouched
  validation period, and far fewer, pre-registered hypotheses.

## 11. Weaknesses and limitations of this study
* The original bot's configuration was tuned on data including the test years → its test numbers are optimistic
  and cannot be compared on equal terms; its H1 test t-stat (1.43) is not significant either.
* Only one broker feed for 2017-2026; public feed for 2008-2016 with the broker's median spread profile.
* Recorded spreads are inconsistent; the cost floor of 0.6 pip may be optimistic in news / rollover hours.
* 3 years of test, 65-185 trades per candidate → wide confidence intervals in both directions; C's positive
  result is not significant (P(loss) 37-43 %).
* Hourly bars: intrabar order of SL/TP is approximated (stop first).

## 12. How to reproduce
```
python -m pytest -q tests research/tests                          # parity, causality, live-replay tests (24)
python research/explore_families.py                               # 6.1
python research/optimize.py donchian tpe 400 1                     # 6.2 (family, method random|tpe|ga, n, seed)
python research/select.py donchian 20                              # plateau test + validation
python research/exp_meta.py; python research/exp_meta2.py          # 6.4
python research/robust.py research/candidates/E_portfolio_B_D.json # 8
python research/summary_dev.py                                     # 7
python research/run_original.py .env.example h1default_s0 MODEL_SEED=0   # original bot baseline
python research/eval_original.py h1default_s0                      # its development numbers
python research/final_oos.py run --baseline h1default_s0           # refuses: already run (use only after a new freeze)
python research/report_tables.py final                             # tables of section 9
```
Data: `data/EURJPY_{M5..H4}.csv` (broker export, hashes in `research/data_hashes.txt`) and the public files
listed in section 1 in `rawdata/`. The registry of all runs: `research/results/registry.jsonl.gz`.

## 13. Recommendation
* Do **not** trade candidates A-E with real money. `breakout_bot.py` stays with `BRK_LIVE_ORDERS=false` by
  default; it is useful as a tested template (one decision path for backtest and live).
* The test period is now spent: any further tuning on 2024-2026 makes it in-sample. New ideas need new
  untouched data (e.g. forward demo trading from 12/2026, or other pairs / periods not yet looked at).
* For the original bot: re-evaluate with the cost model of section 3 and on forward data only before
  relying on it; its 2024-26 result is encouraging but not independent of its tuning history.

## 14. Clean test of the original bot: more models and parameters (pre-registered grid, 12/2026)
Request: try different models and bot parameters, tested cleanly. Design (`research/grid/PREREG.md`, written and
committed **before** any grid result existed):
* 31 configurations of the unchanged original bot (`research/grid/grid.json`): default, 7 single models
  (logit, forest, lgbm, mlp, and new in `models.py`: `hgb` HistGradientBoosting, `rf` RandomForest, `nb`
  GaussianNB), 5 model ensembles, horizon 6/24, SIGNAL_Q 0.10/0.30, SL/TP variants, LABEL_MODE=trade, no
  volatility filter, D1 trend filter, meta filter, daily bias, 3 positions, close on opposite, 3-year training,
  24-bar exit, 3 seeds, MTF vote, no spread filter. Each run is the bot's own monthly walk-forward (every trade is
  out-of-sample for the model fit), cost model of section 3. `python research/grid_run.py 2`.
* Choice of configuration is itself walk-forward: each January 2020..2026 the config with the best Sharpe on
  trades closed 2017-01-01 .. previous year end (>= 40 trades) is traded for that year (top-1), or the best three
  with 1/3 weight (top-3). `python research/grid_select.py` -> `results/grid_select.json`.
* Pre-registered success criterion: top-1 or top-3 over 2020-2026 with PF >= 1.15, t >= 2, better than the
  equal-weight average of all configs, and not negative in 2024-2026.

Result (pips, cost model included; all 31 configs finished, none failed):

| 2020-2026 | trades | net pips | PF | Sharpe | max DD | t |
|---|---|---|---|---|---|---|
| select top-1 | 514 | +975 | 1.12 | 0.39 | 689 | 0.98 |
| select top-3 | 1383 | +877 | 1.11 | 0.41 | 570 | 1.48 |
| default g00 | 420 | +879 | 1.12 | 0.35 | 970 | 0.89 |
| all 31 equal weight | 16554 | +460 | 1.05 | 0.21 | 691 | 2.24 |

| sub-period | top-1 | top-3 | default | equal weight |
|---|---|---|---|---|
| 2020-2023 net / PF | +611 / 1.10 | +702 / 1.13 | +26 / 1.00 | +139 / 1.02 |
| 2024-2026 net / PF | +364 / 1.17 | +175 / 1.08 | +853 / 1.40 | +321 / 1.10 |

Years (net pips): top-1 2020 +332, 2021 -531, 2022 +1057, 2023 -246, 2024 +233, 2025 +6, 2026 +124;
default 2020 +47, 2021 -354, 2022 +149, 2023 +184, 2024 +206, 2025 -125, 2026 +772.
Block bootstrap P(loss) 2020-2026: top-1 14.8 %, top-3 14.2 %, default 17.3 %, equal weight 30.9 %.
Chosen top-1: g20 (no volatility filter) in 2020-21, g19 (LABEL_MODE=trade) in 2022-26.

**Verdict: the criterion is NOT met** (PF 1.12 / 1.11 < 1.15, t 0.98 / 1.48 < 2). Selecting models / parameters
by past performance gives roughly the same as simply keeping the default, with a smaller drawdown; no
configuration is demonstrably better. Per-config observations (hindsight, 2020-2026, for information only):
* The new models are the worst: nb Sharpe -0.56, hgb -0.43, rf -0.35, mlp -0.23, plain lgbm -0.10.
  Flexible models overfit the 5-year window; the default ensemble and simple logit / forest are better.
* Best in hindsight: g19 LABEL_MODE=trade (Sharpe 0.64, PF 1.23) and g24 MAX_POSITIONS=3 (0.61, but
  max DD 1677 pips). Deflated Sharpe of the best of 31: 0.55 -> not significant after the number of trials.
* g25 CLOSE_ON_OPPOSITE produced exactly the default trades; g30 without spread filter is worse (Sharpe 0.07).
* Most of the default's 2024-26 profit comes from 2026 (+772 of +853); 2020-2025 together is about +106 pips.
* Limitation: 2024-2026 had already been looked at (section 9), so the grid was designed with that knowledge;
  the selection rule itself is the safeguard, not the period.

## 15. Round 2 (12/2026): combinations, fine tuning, new models, strategies from the literature
Everything in this round was pre-registered (rules and success criteria committed before the first run on
real data): `research/grid/PREREG2.md` (A), `PREREG3.md` (B), `PREREG4.md` (C).

### 15.A Original bot: combinations, fine tuning, new models (grid 2, `PREREG2.md`)
24 new configurations (combinations of the best grid-1 settings, neighbours of the defaults, new models `lda` and
`logit_l1`), all finished. Same walk-forward selection over grid 1 + grid 2 (55 configs),
`python research/grid_select.py --grids grid.json,grid2.json --out grid_select_round2.json`:

| 2020-2026 | trades | net pips | PF | Sharpe | max DD | t |
|---|---|---|---|---|---|---|
| select top-1 | 340 | +1059 | 1.22 | 0.55 | 732 | 1.46 |
| select top-3 | 1766 | +936 | 1.10 | 0.41 | 715 | 1.63 |
| default g00 | 420 | +879 | 1.12 | 0.35 | 970 | 0.89 |
| all 55 equal weight | 30419 | +752 | 1.07 | 0.35 | 648 | 4.86 |

2020-2023 / 2024-2026 net: top-1 +618 / +441, top-3 +625 / +311, default +26 / +853. Block bootstrap P(loss):
top-1 6.9 %, default 17.3 %. **Criterion not met** (top-1 PF 1.22 but t 1.46 < 2; top-3 PF 1.10). The selection
is better than the default in Sharpe and drawdown, but not significantly. Chosen top-1: h01 (2020), h18 (2021),
h07 = LABEL_MODE=trade + SIGNAL_Q=0.10 + EXIT_BARS=24 (2022-2026). Hindsight-best h07: 185 trades, PF 1.59,
Sharpe 0.98, t 2.52, Deflated Sharpe with N = 55: 0.82 (< 0.95, not significant; and grid 2 was designed after
seeing grid 1). New models: lda Sharpe 0.21, logit_l1 0.04 → no improvement over logit / forest.
Practical reading: LABEL_MODE=trade is the one change that helps consistently across combinations (g19, h01,
h02, h04, h07 all above the default); it is a reasonable candidate for a forward demo test, not a proven edge.

### 15.D Tree models added "properly" to the original bot (grid 3, `PREREG5.md`)
New option `ENSEMBLE=soft` (average of the models' confidences instead of hard voting; default stays `vote`) and 8
configurations. Walk-forward selection over all 63 configs: top-1 2020-2026 +1277 pips, PF 1.21, t 1.50 ->
**criterion not met** (top-3 PF 1.07). Per configuration (2020-2026, hindsight, information only):

| config | trades | net pips | PF | Sharpe | max DD | t | 2020-23 net | 2024-26 net |
|---|---|---|---|---|---|---|---|---|
| k07: trade + SIGNAL_Q 0.10 + EXIT_BARS 24 + logit,forest,lgbm 2 of 3 | 276 | +2160 | 1.50 | 1.07 | 335 | 2.70 | +1506 | +654 |
| h07: same with logit,forest | 185 | +1568 | 1.59 | 0.98 | 297 | 2.52 | +1127 | +441 |
| default g00 | 420 | +879 | 1.12 | 0.35 | 970 | 0.89 | +26 | +853 |
| soft logit,forest,lgbm (k03 / k05) | 771 / 774 | +305 / +15 | 1.02 / 1.00 | 0.10 / 0.00 | | | | |

* Soft voting was **worse** in every variant (k03, k04, k05, k08): averaging lets weak signals through; the hard
  2-of-3 vote with veto works better here.
* Adding LightGBM as a third voter to h07 (k07) raised net pips and Sharpe with similar drawdown; k07 is positive in
  6 of 7 years (2025: -103). Deflated Sharpe of the best of 63: 0.86 (< 0.95) and the grid was designed after
  seeing earlier results -> a candidate for a **demo forward test** (`.env.kandidat_k07`), not a proven edge.

### 15.B Trading rules from published research (`families2.py`, `round2_families.py`)
18 rules with parameters taken from the papers' descriptions (no fitting): gotobi / Tokyo-fixing (Ito & Yamada
2017; Bessho, Sugimoto & Suzuki 2023), local-hours depreciation (Breedon & Ranaldo 2013), intraday momentum
(Gao, Han, Li & Zhou 2018; Elaut et al. 2018), month-end London 4 pm fix reversal (Evans 2018; Melvin & Prins
2015). Time exits only, one unit, cost model of section 3. Walk-forward selection every January 2012-2026 on
the past Sharpe since 2008 (only positive scores eligible, else flat).

| EURJPY | trades | net pips | PF | Sharpe | max DD | t |
|---|---|---|---|---|---|---|
| select top-1, 2012-2026 | 531 | +633 | 1.11 | 0.17 | 910 | 0.67 |
| select top-3, 2012-2026 | 1861 | +184 | 1.02 | 0.08 | 894 | 0.31 |
| all 18 equal weight, 2012-2026 | 46347 | −3343 | 0.92 | −0.98 | 3627 | −6.31 |
| select top-1, 2024-2026 | 209 | +521 | 1.20 | 0.50 | 486 | 0.88 |

Same rule on other pairs (public H1, 2012-2023): USDJPY top-1 +1407 pips, PF 1.21, t 1.56; GBPJPY top-1
+1512, PF 1.14, t 0.86. **Criterion not met on any pair** (t < 2 everywhere). Observations (hindsight):
* Session drift (Breedon & Ranaldo) and intraday momentum lose after costs on every pair: the gross effects
  are 0.5-1 pip per trade against ≈ 1.7-2.4 pips of cost.
* The gotobi rules were the only ones positive on all three pairs: b05 (short 10-15 JST after the fix) EURJPY
  PF 1.16 / USDJPY 1.21 / GBPJPY 1.14, b01 (long 07-10 JST) 1.17 / 1.11 / 1.23. Deflated Sharpe of the best
  of 18: 0.04 (EURJPY), 0.003 (USDJPY), 0.09 (GBPJPY) → not significant.

### 15.C Follow-up on an unseen pair (`round2_audjpy.py`)
Because b05 was picked in hindsight, it was tested once on AUDJPY H1 (2013-2022, another MT5 feed, never looked
at before; one-sided criterion PF ≥ 1.10 and t ≥ 1.65): **654 trades, −1118 pips, PF 0.84, t −1.36 → not
confirmed** (negative in 8 of 10 years). b01 was +189 pips, PF 1.04 (information only). The walk-forward
selection over all 18 rules on AUDJPY 2015-2022: −292 pips, PF 0.90. Conclusion: the gotobi pattern seen on
EURJPY / USDJPY / GBPJPY does not carry over; it is not a tradable edge on this evidence.

## 16. k07 on other timeframes and an attempt to adapt it to M15 (12/2026)

### 16.A Timeframes (`grid/grid4_tf.json`, `PREREG6.md`; k07 unchanged, 2020-2026)
| version | trades | net pips | PF | t |
|---|---|---|---|---|
| H1 (k07 itself) | 276 | +2160 | 1.50 | 2.70 |
| H4, same time (data from 2021) | 124 | +1742 | 1.75 | 2.40 |
| H4, same bars (data from 2021) | 125 | +1844 | 1.83 | 2.54 |
| M30, same time | 595 | −27 | 1.00 | – |
| M30, same bars | 645 | −23 | 1.00 | – |
| M15, same bars | 982 | +629 | 1.06 | 0.74 |
| M15, same time | 926 | +164 | 1.02 | 0.21 |

k07 holds on H4 (shorter sample) but its edge disappears below H1. Six extra trials after seeing k07, so H4
is not evidence of a better variant.

### 16.B M15 adaptation (`grid/grid5_m15.json`, `PREREG7.md`, hindsight-informed)
u01 = M15 bars, models on completed H1-bar indicators (`logit@H1,forest@H1,lgbm@H1`), SL/TP 4/6 M15-ATR
(≈ the H1 distance in price), horizon 12 h, exit 24 h, SIGNAL_Q 0.025. Criterion: 2020-2026 PF ≥ 1.3,
net ≥ 1512 pips (70 % of k07), both sub-periods positive.

| run | 2020-26 trades | net | PF | Sharpe | max DD | t | 2020-23 | 2024-26 |
|---|---|---|---|---|---|---|---|---|
| u01 H1 indicators (criterion) | 68 | +444 | 1.37 | 0.43 | 158 | 1.08 | +299 | +145 |
| u02 native M15 indicators | 97 | +827 | 1.65 | 0.70 | 195 | 1.87 | +293 | +534 |
| u03 H1 indicators, Q 0.10 | 342 | +818 | 1.13 | 0.36 | 527 | 0.89 | +656 | +162 |
| u04 H1 indicators, SL/TP 2/3 | 129 | −128 | 0.91 | −0.20 | 379 | −0.47 | −257 | +129 |

**u01 fails** (net +444 < 1512). Design flaw seen afterwards: H1 indicators are constant within the hour, so
the per-bar quantile 0.025 selects the top 2.5 % of hours instead of 10 % → only 68 trades; u03 (Q 0.10)
fixes the count but the edge is thin (PF 1.13). u02 has the best PF, but it is the best of 4 ablations on top
of 6 timeframe trials, t 1.87 < 2 and only 97 trades → not evidence. Conclusion: no M15 version reaches k07's
H1 result; k07 stays an H1 (possibly H4) strategy.

## 17. Is u02 chance, can it trade more, other approaches on M15 (12/2026, PREREG8 + PREREG9)

### 17.A Chance tests of u02 (`grid/PREREG8.md` A, `u02_tests.py mc`, `results/u02_tests/mc.json`)
| test | result | pass |
|---|---|---|
| seeds (MODEL_SEED 0/1/2), 2020-2026 | +827 PF 1.65 / +343 PF 1.21 / +1144 PF 1.86 | yes (barely, wide spread) |
| random times + direction, 2000 draws | p = 0.047 | yes |
| u02's times, random direction | p = 0.0075 | yes |
| USDJPY + GBPJPY M15 2018-01..2022-02 | 175 trades, −629 pips, PF 0.79 | **no** |
| Deflated Sharpe, N = 74 | 0.49 | (not significant) |

All three seeds also lose in 2017-2018 (−250..−340). Verdict: **chance cannot be excluded**. The direction of
the trades carries some information on EURJPY, but the result depends on the seed, does not transfer to other
JPY pairs and does not survive the multiple-testing correction.

### 17.B More trades with PF >= 1.3 (PREREG8 B; 96 post-training variants of v00 / w01)
Walk-forward selection (by past pips, past PF >= 1.3): 2020-2026 222 trades, +161 pips, PF 1.04, t 0.26 →
**criterion not met**. In hindsight there is a clear trade-off: 600-1100 trades give +2300..+2900 pips but
PF 1.21-1.28, and the same variants lose 2017-2019.

### 17.C Round 4: models, projections, horizons (PREREG9, grid7_m15.json x01-x13)
| run | trades | net | PF | t | 2020-23 | 2024-26 | 2017-19 |
|---|---|---|---|---|---|---|---|
| x01 4 models 3 of 4 | 49 | +316 | 1.46 | 1.10 | +52 | +264 | −119 |
| x02 trees only | 85 | +93 | 1.05 | 0.21 | −54 | +148 | −179 |
| x03 linear only | 334 | +1020 | 1.20 | 1.07 | +622 | +398 | −17 |
| x04 soft voting | 199 | +1344 | 1.46 | 2.04 | +892 | +451 | −262 |
| x05 + mlp + knn, 3 of 5 | 100 | +1189 | 1.66 | 1.67 | +1010 | +178 | −169 |
| x06 40 features | 105 | +462 | 1.27 | 1.01 | +363 | +99 | −297 |
| x07 all features | 97 | +807 | 1.69 | 2.10 | +321 | +486 | −321 |
| x08 PCA models | 115 | +626 | 1.27 | 0.88 | +932 | −306 | −233 |
| x09 + H1/H4 models | 58 | +201 | 1.21 | 0.57 | −24 | +226 | −117 |
| x10 calendar features | 88 | +453 | 1.32 | 1.07 | +141 | +313 | +28 |
| x11 shorter horizon | 134 | −24 | 0.98 | −0.07 | −117 | +92 | −287 |
| x12 hold over night | 141 | −130 | 0.97 | −0.16 | +559 | −688 | +23 |
| x13 no target | 45 | +7 | 1.01 | 0.02 | +20 | −13 | −217 |

Walk-forward selection over all 246 variants (v00, w01, x01-x13): 415 trades, **+279 pips, PF 1.04**, 2020-23
+604, 2024-26 −325 → **criterion not met**. The hindsight best (x05, Q 0.05, 2 positions: +2505, PF 1.41) was
the variant the rule chose for 2021, 2022 and 2024, and in 2024 it lost 717 pips: what looks best in the past
does not stay best. 218 of 246 variants are positive 2020-2026 (they share the same model probabilities, so
this is not independent evidence), only 9 have PF >= 1.3 with >= 194 trades, and almost all lose 2017-2019.
Conclusion: no M15 configuration is a reliable improvement; k07 on H1 remains the candidate (demo only).
