# k07 on other timeframes (written BEFORE running grid4_tf.json)

k07 (H1: LABEL_MODE=trade, SIGNAL_Q 0.10, EXIT_BARS 24, HORIZON_BARS 12, logit+forest+lgbm 2 of 3, SL 2 / TP 3 ATR)
run unchanged on H4, M30 and M15 of the same broker data (2016-12 .. 2026-12), common cost model. Two versions per
timeframe: the same holding TIME as H1 (HORIZON 12 h, exit 24 h -> bars scaled) and the same number of BARS
(12 / 24 bars). SL / TP stay 2 / 3 x the timeframe's own ATR (that is how the bot works). M5 is not run (about
4 h of computing per run). Purpose: robustness of k07, not a search for a better variant - if k07's edge is
real, the same-time versions should be at least positive; a timeframe that looks better is NOT evidence by
itself (6 more trials, all after seeing k07). Reported: 2020-2026, 2020-2023, 2024-2026, per year.
