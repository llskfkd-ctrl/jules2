# Round 2, part A: combinations, fine tuning and new models of the original bot
(written and committed BEFORE any configuration of `grid2.json` was run)

Request (12/2026): try more combinations, fine-tune parameters, add models. Same protocol as `PREREG.md`.

* Grid: `research/grid/grid2.json`, 24 new configurations of the unchanged original bot, base `.env.example`
  (H1), common cost model, MODEL_SEED=0:
  * combinations of the grid-1 settings that looked best (h01-h08: LABEL_MODE=trade with no volatility
    filter / 3 positions / SIGNAL_Q 0.10 / 24-bar exit / 3 seeds, and pairs of these),
  * fine tuning of the default around its values (h09-h19: SIGNAL_Q 0.15 / 0.25, SL_ATR 1.75 / 2.5, TP_ATR
    2.5 / 4, HORIZON_BARS 9 / 16, TRAIN_YEARS 7, N_FEATURES 30, VOL_MIN_PCT 0.25),
  * two new model types in `models.py` (h20-h24): `lda` (linear discriminant analysis with shrinkage) and
    `logit_l1` (sparse L1 logistic regression), alone and in ensembles with logit / forest.
* Selection: exactly the rule of `PREREG.md` (yearly 2020-2026, best past daily Sharpe of trades closed from
  2017-01-01, >= 40 trades, top-1 and equal-weight top-3), applied to the union grid 1 + grid 2 (55 configs):
  `python research/grid_select.py --grids grid.json,grid2.json --out grid_select_round2.json`.
* Success criterion (unchanged): top-1 or top-3 over 2020-2026 with PF >= 1.15, t >= 2, better than the
  equal-weight average of all configs, not negative in 2024-2026. Deflated Sharpe of the hindsight-best config
  with N = 55.
* **Honest limitation:** grid 2 was designed AFTER seeing the grid-1 results for 2020-2026 (e.g. that
  LABEL_MODE=trade was best in hindsight). The menu is therefore informed by the evaluation period; only the
  walk-forward selection rule protects against this, and the result must be read as weaker evidence than grid 1.
  A clean confirmation needs data that nobody has looked at (other pairs from the broker, or forward trading).
