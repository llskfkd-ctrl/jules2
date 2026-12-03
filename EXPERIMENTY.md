# Experimenty (12/2026) – EURJPY M15, data RoboForex-ECN 2016-12 az 2026-12

Zaklad: `.env` pouzivatela (M15, `MODELS=lgbm,lgbm@H4`, `MTF_MODE=vote`, 7 pozicii, SL 30 pip / min 2 ATR, TP 100,
`EXIT_BARS=48`, trend filter D1). Test od 2017-10. **DEV** = obchody pred 2022 (na nich sa rozhoduje),
**OD 2022** = kontrolne obdobie. Pozor: kontrolne obdobie uz nie je ciste, `.env` sa ladilo aj podla neho.
Reprodukcia: zakladny beh dal 7653 obchodov a PF 1.233, rovnako ako report pouzivatela (7654, PF 1.233).

| variant | DEV PF | DEV t | DEV pipy | OD 2022 PF | OD 2022 t | OD 2022 pipy |
|---|---|---|---|---|---|---|
| zaklad (seed povodny) | 1.092 | 0.98 | +4119 | **1.339** | 3.67 | +20310 |
| zaklad, iny seed A | 1.072 | 0.76 | +3184 | 1.254 | 2.87 | +16448 |
| zaklad, iny seed B | 1.021 | 0.23 | +947 | 1.186 | 2.21 | +12381 |
| zaklad, `MODEL_SEED=1` | 1.067 | 0.73 | +3059 | 1.220 | 2.53 | +14247 |
| `FEATURES_EXTRA=dow_onehot` | 1.082 | 0.87 | +3694 | 1.240 | 2.70 | +14606 |
| `FEATURES_EXTRA=day` | 1.117 | 1.18 | +5143 | 1.287 | 3.12 | +17317 |
| `FEATURES_EXTRA=dow_onehot,day` | 1.119 | 1.22 | +5274 | 1.321 | 3.41 | +18779 |
| `LABEL_MIN_ATR=0.3` | 1.075 | 0.80 | +3432 | 1.202 | 2.35 | +12453 |
| `MODEL_SEEDS=3` | 1.057 | 0.61 | +2558 | 1.215 | 2.47 | +13661 |
| `MODEL_SEEDS=3`, `MODEL_SEED=1` | 1.040 | 0.44 | +1845 | 1.218 | 2.53 | +14002 |
| `MODEL_SEEDS=3` + `dow_onehot,day` | 1.052 | 0.55 | +2289 | 1.237 | 2.59 | +14511 |
| `MODEL_SEEDS=3` + `dow_onehot,day`, `MODEL_SEED=1` | 1.043 | 0.46 | +2003 | 1.260 | 2.85 | +15730 |
| `MTF_MODE=off` | 1.056 | 0.40 | +960 | 1.395 | 3.17 | +12078 |
| `MTF_MODE=off`, `MODEL_SEED=1` | 0.955 | -0.36 | -823 | 1.241 | 2.14 | +8102 |

## Zavery
1. **Seed modelu meni vysledok viac nez vacsina nastaveni.** Rovnaky `.env`: od 2022 PF 1.19 az 1.34.
   Priemer 3 seedov (`MODEL_SEEDS=3`) dava stabilne ~1.22 – to je realisticke ocakavanie, nie 1.34.
2. **Pred 2022 je vyhoda strategie slaba** (PF 1.02–1.09, t < 1, teda nie je statisticky preukazna).
   Zisk je sustredeny v rokoch 2022–2025, ked EURJPY rastol zo 131 na 184.
3. Bot ma napriek tomu realnu vyhodu oproti slepemu obchodovaniu s rovnakymi SL/TP/vystupmi
   (long: bot +2.2 pip/obchod vs. slepy -0.75 pred 2022; +7.8 vs. +1.9 od 2022). Shorty su okolo nuly
   (pri `MODEL_SEEDS=3` PF 0.96–1.03 v oboch obdobiach).
4. Pyramidovanie: obchody 4.–7. v rade maju pred 2022 PF 1.02 (priemer +0.2 pip), od 2022 PF 1.30.
   Je to stavka na pokracovanie trendu – v obdobi bez trendu nic neprinasaju, len zvysuju riziko.
5. `dow_onehot`: bez ucinku pri lgbm (stromy si cislo 0–4 rozdelia samy). `day`: s jednym seedom
   mierne lepsie, s `MODEL_SEEDS=3` pred 2022 bez rozdielu, od 2022 +0.02 az +0.04 PF – nepresvedcive.
6. `LABEL_MIN_ATR=0.3` horsie. `MTF_MODE=off` polovicny pocet obchodov a horsie pred 2022 – MTF nechat.
