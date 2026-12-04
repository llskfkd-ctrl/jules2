# Experimenty s doplnkovými modelmi (12/2026)

Skripty nemenia kód bota, iba ho volajú. Do tohto priečinka skopíruj svoj `.env` ako `base.env`
(prihlasovacie údaje k MT5 netreba), dáta musia byť v `../data`.

1. `python train_p2.py $PWD/base.env b0 MODEL_SEEDS=3 MODEL_SEED=0`
   walk-forward bota + short/long modely (cieľ: obchod podľa pravidiel bota skončí v zisku, okno 5 a 2 roky)
   + denný model. Uloží `P2_b0.pkl` (asi 40 min). Rovnako `b1` / `b2` s `MODEL_SEED=1` / `2`.
2. `python htf_models.py 0`: denné „bias“ modely z dní, týždňov, mesiacov, štvrťrokov a rokov (asi 3 min).
3. `OUT=b0 python eval2.py P2_b0.pkl`: mriežka 675 kombinácií filtrov a počtu pozícií.
4. `OUT=b0 python eval3.py P2_b0.pkl`: výstupy (SL/TP/EXIT_BARS) a filter hodín na vybranej rodine.
5. `python eval4.py b0` a `python summ4.py b0 b1`: filtre z vyšších časových rámcov.

Všetky metriky sa rátajú bez nákladu aj s nákladom navyše 0,5 pipu na obchod (`_c`).
Výsledky sú v `../EXPERIMENTY.md`.
