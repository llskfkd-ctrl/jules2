# Round 4 on M15: other models, projections and horizons (written BEFORE running grid7_m15.json)

User request: "try different approaches, models, projections". Base = u02 (M15, LABEL_MODE=trade, HORIZON 48,
EXIT 96, SL/TP 4/6 ATR, SIGNAL_Q 0.025, logit+forest+lgbm 2 of 3). One change per run:

| run | change | idea |
|---|---|---|
| x01 | logit,forest,lgbm,hgb, 3 of 4 | larger committee |
| x02 | lgbm,hgb,rf, 2 of 3 | trees only |
| x03 | logit,lda,logit_l1, 2 of 3 | linear only |
| x04 | ENSEMBLE=soft | average confidence instead of votes |
| x05 | logit,forest,lgbm,mlp,knn, 3 of 5 | + neural net + nearest neighbours |
| x06 | N_FEATURES=40 | wider feature selection |
| x07 | N_FEATURES=0 | all indicators |
| x08 | pca_logit,knn,lgbm, 2 of 3 | PCA projections (new models) |
| x09 | logit,forest,lgbm,lgbm@H1,logit@H4, 3 of 5 | multi-timeframe projection |
| x10 | FEATURES_EXTRA=dow_onehot,day | calendar / daily-frame features |
| x11 | HORIZON 24, EXIT 48, SL/TP 3/4.5 | shorter projection in time |
| x12 | ROLLOVER_MODE=off | hold over night (swaps paid) |
| x13 | TP_ATR=0 | no target, stop + time exit |

Every run is a new trial (total ≈ 74 + 2 + 13 = 89 configurations of the original bot). Single runs are
reported for information only; nothing is chosen by its 2020-2026 result.

Selection (causal, the same rule as PREREG8 B): sources = v00, w01, x01..x13. Post-training variants per new
source: SIGNAL_Q {0.025, 0.05, 0.10} x MAX_POSITIONS {1, 2} x VOL_MIN_PCT {0.5, 0.0} (MAX_SPREAD 1.0) = 12;
plus PREREG8's 96 variants of v00 / w01 -> 252 variants. Every January Y = 2020..2026 trade the variant with the
highest net pips over 2018-01-01..Y-1 among those with past PF >= 1.3 and >= 30 past trades.
Success: selected stream 2020-2026 PF >= 1.3, net > +827, >= 194 trades, positive 2020-2023 and 2024-2026.
Confirmation (only if success): the variant chosen for 2026 is run unchanged on USDJPY and GBPJPY M15
(2018-01..2022-02, together net > 0 and PF >= 1.1).
