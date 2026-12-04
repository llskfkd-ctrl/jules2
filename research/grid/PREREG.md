# Pre-registered grid test of the original bot (written and committed BEFORE any grid run)

Purpose: test different models and bot parameters cleanly although 2024-2026 has already been looked at.
No configuration is chosen by a person. A fixed rule (`research/grid_select.py`) chooses, every January, the
configuration with the best past results, and only the stitched result of that rule is the test.

* Bot: the original engine (`engine.run_backtest`, monthly walk-forward, 5-year training window), base settings
  `.env.example` (H1), common cost model (`research/common.py`: spread ≥ 0.6 + commission 0.6 + slippage 0.3 pip,
  swaps). Every configuration's trades are walk-forward out-of-sample by construction.
* Grid: `research/grid/grid.json`, 31 configurations, one seed (MODEL_SEED=0). New model types added for this
  test: `hgb` (HistGradientBoosting), `rf` (RandomForest), `nb` (Gaussian naive Bayes) in `models.py`;
  defaults of the bot are unchanged.
* Selection rule (years 2020-2026): score = annualised daily Sharpe of trades closed from 2017-01-01 up to the
  start of the year; ≥ 40 trades; top-1 and equal-weight top-3 trade the next year. Benchmarks without any
  selection: the default configuration (g00) and the equal-weight average of all configurations.
* Reported: 2020-2026, 2020-2023 and 2024-2026; PF, Sharpe, max DD, t, Monte Carlo (block bootstrap); the
  Deflated Sharpe Ratio of the best configuration in hindsight (N = 31) to show how much a hindsight pick is
  inflated.
* Success criterion fixed now: the selection rule (top-1 or top-3) is called useful only if over 2020-2026 it
  has PF ≥ 1.15, t ≥ 2 and beats the equal-weight benchmark, and it is not negative in 2024-2026.
* Known limitation: the researcher has seen 2024-2026 results of the default H1 bot and of the breakout
  candidates; the grid itself was written without seeing any grid result.
