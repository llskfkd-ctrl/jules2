# EURJPY bot – quantitative research report (12/2026)

_Draft: result sections are filled in after the final out-of-sample run._

## 0. Summary
(filled after the final test)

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
