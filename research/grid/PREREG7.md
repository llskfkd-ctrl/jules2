# k07 adapted to M15 by a fixed time mapping (written BEFORE running grid5_m15.json)

Request: adapt the indicators on M15 so that it earns like H1. Tuning M15 settings until the profit matches would
be overfitting (the target is known). Instead ONE mapping fixed from first principles, plus 3 ablations:
* indicators in H1 time: models on the completed-H1-bar indicators (`logit@H1,forest@H1,lgbm@H1`, the bot's
  existing @TF mechanism, causal alignment in mtf.align) -> the M15 bot sees the same market picture as H1 and
  only times entries 4x more finely;
* same holding time: HORIZON_BARS 48 = 12 h, EXIT_BARS 96 = 24 h;
* same stop / target in price: SL_ATR 4 / TP_ATR 6 of the M15 ATR (ATR of 4x shorter bars ~ 1/2 of H1 ATR);
* same signal frequency per hour: SIGNAL_Q 0.10 / 4 = 0.025.
Configs: u01 full mapping; u02 native M15 indicators (indicator effect); u03 SIGNAL_Q 0.10 (frequency effect);
u04 SL 2 / TP 3 ATR (stop effect). All: LABEL_MODE=trade, 2 of 3, cost model as everywhere.
Verdict fixed now: u01 counts as "M15 reaches the H1 result" if 2020-2026 PF >= 1.3 and net >= 70 % of k07 H1
(+2160 pips) with both 2020-2023 and 2024-2026 positive. The ablations are information only. All of this is
hindsight-informed (k07 itself was selected on 2020-2026) -> weak evidence; demo trading decides.
