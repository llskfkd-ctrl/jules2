# Is u02 chance? Can it trade more? (written BEFORE running grid6_u02.json and research/u02_tests.py)

u02 = M15, native M15 indicators, logit+forest+lgbm 2 of 3, LABEL_MODE=trade, HORIZON 48, EXIT 96, SL/TP 4/6 ATR,
SIGNAL_Q 0.025. 2020-2026: 97 trades, +827 pips, PF 1.65, t 1.87. It was the best of 4 ablations after 6
timeframe trials (≈ 73 configurations of the original bot tried in total) -> selection bias is the main risk.

## A. Chance tests (u02 unchanged)
1. Seeds: re-run with MODEL_SEED=1 and 2 (v01, v02); v00 = seed 0 re-run that also stores the model
   probabilities (must reproduce u02's trades exactly). Pass: both seeds 2020-2026 net > 0 and PF >= 1.2.
2. Random entries (2000 draws, engine.simulate with u02's exits/filters): (a) same number of signals at random
   bars that pass the same hour / volatility filters, random direction; (b) u02's own signal times with random
   direction. Pass: u02's 2020-2026 net beats >= 95 % of draws in both (p < 0.05).
3. Other pairs (never used with this config): u02 unchanged on USDJPY M15 and GBPJPY M15 (ejtraderLabs public
   data 2012-11..2022-03, same server time; spread floor 0.6 / 1.5 pips, EURJPY swaps). Pass: the two pairs
   together over 2018-01..2022-02 net > 0 and PF >= 1.1.
4. Deflated Sharpe of u02 with N = 74 trials (information).
Verdict: "probably not chance" only if 1, 2 and 3 all pass; otherwise "chance cannot be excluded".

## B. More trades with PF >= 1.3, pips first
Probability sources: v00 (u02 models) and w01 (retrained: same as u02 but SL/TP 3/4.5 ATR, labels too).
Post-training variants (no retraining, same engine code path as run_backtest):
SIGNAL_Q {0.025, 0.05, 0.075, 0.10} x MAX_POSITIONS {1, 2, 3} x VOL_MIN_PCT {0.5, 0.0} x MAX_SPREAD_PIPS
{1.0, 2.0} x 2 sources = 96 variants.
Selection (causal): every January Y = 2020..2026 pick the variant with the highest net pips over
2018-01-01..Y-1 among variants whose past PF >= 1.3 and past trades >= 30, trade it during Y (no trade if none).
Success: the walk-forward selected stream 2020-2026 has PF >= 1.3, net > +827 pips, >= 194 trades (2 x u02)
and is positive in 2020-2023 and in 2024-2026. The full 96-variant table is reported (plateau vs spike).
