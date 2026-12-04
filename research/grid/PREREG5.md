# Round 3: tree models added "properly" to the original bot (written BEFORE running grid3)

Question (12/2026): can tree models be added to the original logit + forest ensemble so that it improves?
Already known (grid 1 / 2): the default already contains a tree model (`forest` = ExtraTrees); adding LightGBM,
HGB or RF by HARD voting (MIN_AGREE, with veto) never beat the default; LABEL_MODE=trade helped.
New in this round:
* `ENSEMBLE=soft` (engine.soft_signal, default stays `vote`): the models' confidences are averaged (each model's
  deviation from the median of its own recent predictions, divided by the median absolute deviation) and the bar
  is traded when the average is in the top SIGNAL_Q of its own recent values - one weak model no longer vetoes.
* Grid `research/grid/grid3.json`, 8 configurations: LABEL_MODE=trade with logit+forest+LightGBM (2 of 3, 3 of 3,
  soft), soft logit+forest, soft with default labels, 5-seed bagging of the default models, and the h07 settings
  (SIGNAL_Q 0.10, EXIT_BARS 24) with LightGBM added (2 of 3, soft).
* Evaluation: the walk-forward selection rule of PREREG.md over grid 1 + 2 + 3 (63 configurations),
  `python research/grid_select.py --grids grid.json,grid2.json,grid3.json --out grid_select_round3.json`,
  same success criterion (PF >= 1.15, t >= 2, beats equal weight, 2024-2026 not negative); Deflated Sharpe of
  the hindsight best with N = 63. The menu was designed knowing grid 1/2 results -> weak evidence at best; a
  forward demo test is the only clean confirmation.
