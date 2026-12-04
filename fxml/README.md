# Novy bot (vetva `claude/novy-pristup-ml`) - vysledok: NEPOUZIVAT na realnom ucte

Uplne novy pristup: z povodneho bota je prevzate iba pripojenie k MT5, stahovanie dat a posielanie obchodov
(`fxml/mt5io.py`). Vsetko ostatne je nove (`fxml/`). Postup bol vopred zapisany v `fxml/DEV_PLAN.md`.

## Co bot robi
* 117 vlastnosti (`fxml/features.py`): EMA / SMA / klzave mediany a ich krizenia, MACD, ADX, RSI, stochastic, CCI,
  Bollinger, z-skore, Donchian, volatilita, NR4 / NR7, denne / tyzdenne / mesacne high-low, pivoty, dnesny rozsah,
  tokijsky rozsah, okruhle urovne, support / rezistencia zo swingov (vzdialenost, dotyky, vek, prieraz), sviecove
  formacie H1 aj D1 (engulfing, pin bar, inside / outside, doji, serie), statistiky (autokorelacia, variance ratio,
  sikmost, spicatost), cas. Test bez pohladu do buducnosti: `python -m fxml.test_leak`.
* Ciel (triple barrier): ci long / short po nakladoch dosiahne TP skor ako SL v casovom limite.
* 5 modelov (logit, LightGBM, ExtraTrees, kNN, MLP), long a short zvlast, pretrenovanie kazdy januar len na
  minulych datach (purging), hlasovanie: soft (priemer poradi) alebo hard (>= 3 z 5).

## Vysledky (pipy po nakladoch, `fxml/logs/`)
* Vyvoj (32 variantov, vyber na 2012-2021, kontrola 2022-2023): vybrany G2 (SL 2 / TP 3 ATR / 48 h), modely
  trenovane aj na USDJPY + GBPJPY, hard 3 z 5: 2012-2021 PF 1.13, t 2.40; 2022-2023 PF 1.01 (takmer nula).
  Deflated Sharpe (N = 32) = 0.15 -> statisticky slabe uz pred testom.
* **Zaverecny test (raz, po zmrazeni `fxml/frozen.json`)**: EURJPY 2024-2026: 725 obchodov, **-1258 pipov,
  PF 0.94**, Sharpe -0.43 (2024 +450, 2025 -2318, 2026 +609). USDJPY 2012-2023 +5724 (PF 1.13, t 2.54),
  GBPJPY +5709 (PF 1.07), AUDJPY 2015-2022 -666 (PF 0.98). Kriterium uspechu **nesplnene**.
* Zaver: ani siroka sada formacii / urovni / statistik s hlasovanim 5 ML modelov nema na EURJPY preukazatelnu
  vyhodu po nakladoch. `fxml/bot.py` je funkcny (backtest / signal / live), ale predvolene neposiela obchody
  (`FX_LIVE_ORDERS=false`) a na realnom ucte nebezi bez `FX_ALLOW_REAL=true`. Pouzitie najviac na demo ucte.
* Poznamka: `fxml/bot.py` a `fxml/mt5io.py` boli po zmrazeni upravene (iba live prepojenie na dalsie pary pre
  pooled trening); rozhodovaci kod (`features`, `labels`, `models`, `wf`, `evaluate`) je zmrazeny.

## Prikazy
```
python -m fxml.test_leak
python -m fxml.wf G2 2011 2023 EURJPY _pool USDJPY,GBPJPY     # walk-forward trening (vyvoj)
python -m fxml.evaluate dev                                     # vyvojove menu a vyber
python -m fxml.final_test                                       # zaverecny test (po treningoch v jeho docstringu)
python -m fxml.bot backtest | signal | live
```
