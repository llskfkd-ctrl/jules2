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

---

# Kolo 3: samostatné short/long modely, denný model a vyššie časové rámce (12/2026)

Skripty: `experimenty/`. Všetko s `MODEL_SEEDS=3`. Výber prebehol iba podľa obdobia pred 2022 na seedoch 0 a 1;
**seed 2 sa výberu nezúčastnil a slúžil na overenie**. Všetky čísla zahŕňajú náklad navyše **0,5 pipu na obchod**
(pravdepodobná provízia ECN účtu, ktorú backtest bota nemodeluje).

## Nové modely (všetky ako filter nad signálom bota)
- **short model `sw5`**: `lgbm` naučený na tom, či short obchod podľa pravidiel bota (SL/TP, ask, 48 sviečok,
  22:00) skončí v zisku; okno 5 rokov. Short sa otvorí, iba ak je model v hornom 30 % svojich nedávnych hodnôt (`top30`).
- **long model `lw5`**: to isté pre long; long sa otvorí, iba ak je model nad svojím nedávnym mediánom.
- **denné „bias“ modely**: predpovedajú smer dnešného dňa (03:00–21:59 servera) iba z uzavretých dní (`d1`),
  týždňov (`w`), mesiacov (`m`), štvrťrokov (`q`) a rokov (`y`). Učia sa na denných riadkoch (~1300 v 5-ročnom okne),
  pretože model na ročných sviečkach by mal iba 5 riadkov. Presnosť smeru dňa je 51–52,7 %.
  Filter: long iba keď je model nad svojím nedávnym mediánom, short iba keď je pod ním.
  **`priemer 5`** = priemer predpovedí d1, w, m, q, y.

## Hlavné efekty (mriežka 675 kombinácií, priemer cez ostatné faktory, PF pred 2022)
| faktor | variant | PF | kontrola: náhodný filter |
|---|---|---|---|
| short | `sw5 top30` | 1.110 | 1.058 |
| long | `lw5>med` | 1.129 | 1.054 |
| denný | `d1 súhlas` | 1.185* | – |
| žiadny filter | – | 1.065 / 1.081 | – |

\* počítané ešte s chybou, keď chýbajúca predpoveď blokovala obchody (pozri nižšie).
Short a long model sú jasne lepšie než náhodný filter s rovnakým podielom vyradených obchodov,
takže vyberajú lepšie obchody, nie iba menej obchodov.

## Výstupy a hodiny (fáza 2, 486 kombinácií)
- Tvoje výstupy (SL 30 / min 2 ATR, TP 100, 48 sviečok) sú takmer optimálne; zlepšenie úpravou je v pásme šumu.
- `EXIT_BARS=16` je zlé (v priemere 3 stratové roky), 32–48 je dobré.
- Filter hodín 13–17 pred 2022 výsledok zhoršil → zamietnutý.

## Oprava
Denné modely majú predpovede až od 2018-07 (potrebujú 300 dní histórie). V prvej mriežke chýbajúca predpoveď
filtrom neprešla, takže pri denných filtroch sa v prvej polovici 2018 neobchodovalo. Výsledok `d1` pred 2022 tým
bol nadhodnotený (1,227 → po oprave 1,132–1,135). Všetky čísla nižšie sú po oprave (chýbajúca predpoveď = prejde).

## Vyššie časové rámce (seedy 0 a 1, meta modely `sw5 top30 + lw5>med`, 5 pozícií)
| denný filter | PF pred 2022 (min / priemer) | PF od 2022 | max. prepad | stratové roky (max) |
|---|---|---|---|---|
| **priemer 5** | **1.142 / 1.171** | 1.280 | 1599 | 1 (−51 pip, 2026 do 2.12.) |
| väčšina 4/5 | 1.138 / 1.157 | 1.329 | 1550 | 2 |
| d1 | 1.132 / 1.138 | 1.349 | 1489 | 1 |
| w | 1.120 / 1.131 | 1.316 | 1881 | 1 |
| d1 & q & y | 1.112 / 1.151 | 1.377 | 1397 | 1 |
| m | 1.071 / 1.083 | 1.380 | 1824 | 2 |
| bez denného filtra | 1.064 / 1.083 | 1.312 | 1888 | 1 |
| q | 1.025 / 1.043 | 1.304 | 1888 | 1 |
| y | 1.039 / 1.101 | 1.271 | 1700 | 1 |
Samostatné týždenné, mesačné, štvrťročné a ročné modely sú pred 2022 slabšie než denný; mesačný a štvrťročný
pomáhajú iba od 2022 (zachytávajú trend). Ich **priemer** je najlepší.

## Overenie na seede 2 (nezúčastnil sa výberu), náklad 0,5 pip
| variant | PF pred 2022 | PF od 2022 | pipy pred / od 2022 | max. prepad | stratové roky | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| súčasný stav (7 poz.) | 1.024 | 1.169 | 1080 / 11057 | 3308 | 2 | −379 | −207 | +409 | +647 | +1205 | +4754 | +699 | +1317 | +3083 |
| meta + d1, 5 poz. | 1.135 | 1.364 | 2993 / 9636 | 1497 | 0 | +154 | +870 | +1184 | +1036 | +3311 | +3161 | +473 | +1364 | +1327 |
| **meta + priemer 5, 5 poz.** | **1.203** | 1.307 | **4446** / 8915 | 1676 | **0** | +1775 | +890 | +842 | +1190 | +2954 | +2312 | +647 | +1669 | +1332 |
| meta + priemer 5, 7 poz. | 1.201 | 1.319 | 5083 / 10651 | 2038 | 0 | +2255 | +1264 | +707 | +1408 | +3588 | +2863 | +508 | +2061 | +1630 |
| meta + d1&q&y, 5 poz. | 1.182 | 1.502 | 2668 / 8521 | 1170 | 0 | +1337 | +386 | +484 | +711 | +3420 | +2424 | +236 | +532 | +1910 |
| meta + d1&q&y, 7 poz. | 1.182 | 1.483 | 3091 / 9631 | 1665 | 1 | +1731 | +676 | +462 | +773 | +4012 | +3050 | −68 | +645 | +1991 |

## Záver kola 3
- **Odporúčaná kombinácia: short model `top30` + long model `>medián` + denný filter `priemer 5` (d1, w, m, q, y), 5 pozícií,
  súčasné výstupy.** Na 3 seedoch: PF pred 2022 1,14–1,20 (súčasný stav 1,00–1,02), od 2022 1,27–1,31,
  prepad ~1600–1700 pip (súčasný stav ~3300–3400). Roky 2018–2025 sú v zisku pri všetkých 3 seedoch;
  jediný stratový rok je 2026 pri seede 0 (−51 pip, rok ešte neskončil).
- Konzervatívnejšia alternatíva: `d1 & q & y`, 5 pozícií. Má najmenší prepad (1170) a najvyšší PF od 2022 (1,50),
  ale slabé roky sú bližšie k nule (2019: −36 až +459).
- Pipov od 2022 je menej než pri súčasnom stave (menej obchodov), no pomer zisku k prepadu je ~2× lepší:
  pri rovnakom prepade by sa dal obchodovať približne dvojnásobný lot.
- Slabý rok pre všetky varianty je **2024** (+10 až +845 pip).
- Riziká: testovalo sa veľa variantov (výber je optimistický, hoci ho overil nezávislý seed); náklad 0,5 pip
  je odhad; zisk od 2022 stále závisí hlavne od longov v rastovom trende.

---

# Kolo 4: výstupy, veľkosť pozície, kalendár (12/2026)

Všetko nad odporúčanou kombináciou **V1** (SIGNAL_Q 0,6, MTF_Q 0,3, tvoj rozvrh pyramídovania, short model top30 +
long model > medián + denný filter `priemer 5`, 7 pozícií), seedy 0–2, náklad navyše 0,5 pipu/obchod.
„min“ = najhorší seed. Simulátor `experimenty/sim_exit.py` je kópia `engine.simulate` s háčikmi na predčasný výstup;
bez háčikov dáva presne rovnaké obchody (overené).

## Predčasný výstup (pred SL/TP/22:00) – všetko horšie než držať obchod
| variant | pipy min (3 seedy) | max. prepad | stratové roky (max) |
|---|---|---|---|
| **držať (súčasný stav)** | **22 734** | 2 902 | 0 |
| SL na vstup po +1 / 1,5 / 2 / 2,5 ATR | 11 374 / 14 029 / 14 547 / 16 700 | 2 500–2 970 | 1–2 |
| trailing stop 1,5 / 2 / 3 / 4 ATR | 9 027 / 12 583 / 17 155 / 19 867 | 2 510–3 010 | 1–3 |
| zatvoriť po 8–32 sviečkach, ak nie je v zisku | 18 658 – 21 904 | 2 880–3 120 | 0–1 |
| zatvoriť pri opačnom (nefiltrovanom) signále | 22 404 – 23 505 | ~2 900 | 0 |
| **ML model výstupu** (predpovedá zostávajúci zisk obchodu, walk-forward po štvrťrokoch) | 10 440 – 22 363 | 2 410–3 260 | 0–3 |
| ML model, miesto ostáva obsadené (iba účinok výstupu) | 12 750 – 22 896 | 2 370–2 870 | 0–2 |
Dôvod: zisk bota tvorí pravý chvost (TP 100 vs. SL 30, dlhé držanie v trende). Každý predčasný výstup ho skracuje.
Čím menej obchodov ML model zavrie, tým bližšie je k „držať“ – nikdy ho neprekonal. Čas zatvárania 22:00 /
posledný vstup 20:00 je tiež najlepší z testovaných (21/19, 20/18, 23/21, 22/21, 22/19, 22/17).

## Veľkosť pozície (lot) – rovnaké vstupy, rovnaká priemerná veľkosť
| variant | pipy min | max. prepad | pomer zisk/prepad (min) | stratové roky |
|---|---|---|---|---|
| rovnaká veľkosť | 22 734 | 2 902 | 7,8 | 0 |
| **súčet istoty modelov: dolná tretina 0,5×** | **25 783** | 3 043 | **8,9** | 0 |
| súčet istoty lineárne (0,5–1,5×) | 23 877 | 2 937 | 8,2 | 0 |
| volatility targeting (denná vol. 20/250 dní) | 21 003 | 2 935 | 7,7 | 1 |
| volatility targeting (ATR M15) | 22 844 | 3 252 | 7,1 | 2 |
| equity curve filter (pod MA100/MA300 → 0,5×) | 19 351 / 20 582 | 2 513 / 2 495 | 7,8 / 8,3 | 2 |
Súčet istoty = percentil (voči minulosti) long/short modelu + lgbm + lgbm@H4 + MTF + denného modelu v smere obchodu.
Volatility targeting a equity curve filter nepomohli (zhoda s literatúrou: pri FX menší prínos, filter krivky
skôr znižuje zisk).

## Koniec mesiaca
Obchody vstúpené v **posledných 5 pracovných dňoch mesiaca** boli stratové v 9 z 10 rokov (výnimka 2022), pri
všetkých 3 seedoch, pred aj od 2022. Najhoršie sú 2.–4. deň pred koncom; posledný deň je kladný. Zlé sú longy aj
shorty, takže nejde o jednoduchý smer – bot má v tomto období jednoducho menšiu výhodu (pravdepodobne presuny
kapitálu na konci mesiaca, „month-end rebalancing“).
| posledných N prac. dní bez vstupov | pipy min | prepad | stratové roky |
|---|---|---|---|
| 0 (súčasný stav) | 22 734 | 2 902 | 0 |
| 4 | 27 012 | 3 066 | 0 |
| **5** | **27 688** | **2 333** | 0 |
| 6 | 26 646 | 2 000 | 0 |
| 7 | 22 042 | 2 000 | 0 |
Pri pôvodnom nastavení (bez filtrov) 5 dní: 11 988 → 14 498 pipov, prepad 4 023 → 2 916.
V bote je to voliteľné `SKIP_MONTH_END_DAYS` (predvolene 0). Lepšia cesta (skúša sa): dať meta modelom kalendárne
indikátory, aby sa obchody na konci mesiaca naučili filtrovať samy.

## Dá sa koniec mesiaca naučiť modelom? (namiesto pevného pravidla)
| prístup | pipy min | prepad | stratové roky |
|---|---|---|---|
| V1 | 22 734 | 2 902 | 0 |
| meta modely (sw5/lw5) + kalendárne indikátory (prac. dni do konca, deň, pohyb od začiatku mesiaca/týždňa/štvrťroka, minulý mesiac) | ~16 900 (seed 0) | 4 931 | 2 |
| meta-labeling na signáloch bota (ciel = zisk obchodu), bez kalendára, vyradiť spodných 20–50 % | 17 483 – 20 178 | 2 600–3 030 | 1 |
| meta-labeling na signáloch bota s kalendárom | 18 180 – 21 718 | 2 360–2 740 | 0–1 |
| **walk-forward kalendárny model**: pre rok Y z obchodov rokov < Y spočíta priemer podľa počtu prac. dní do konca mesiaca, stratové dni v roku Y vynechá | **24 163** | **2 269** | 0 |
| to isté pre deň v týždni | 24 098 | 2 840 | 0 |
| to isté pre hodinu vstupu (kontrola) | 20 691 | 2 565 | 0 |
- ML modely koniec mesiaca nerozpoznajú (indikátory kalendára ich skôr zmätú – preučenie). Walk-forward kalendárny
  model, ktorý vidí iba minulé roky, sa naučí vynechávať posledné ~3–5 pracovných dní mesiaca a funguje aj bez
  pohľadu do budúcnosti. Rovnaký postup pre hodinu nepomáha → efekt konca mesiaca nie je náhoda z výberu.
- Preto ostáva v bote jednoduché `SKIP_MONTH_END_DAYS=5` (to, čo sa walk-forward model naučí).

## Model „zober zisk“ (výstup iba keď je obchod v zisku ≥ 0,5 ATR a model čaká návrat ceny)
| prah P | pipy min (seedy 0,1) | výstupov | priemer výstupu |
|---|---|---|---|
| držať | 22 734 | 0 | – |
| 0,55 / 0,6 / 0,65 / 0,7 | 13 936 / 17 608 / 20 589 / 22 255 | 3 750 – 1 140 | +14 až +16 pip |
| 0,75 / **0,8** / 0,85 / 0,9 | 23 677 / **24 031** / 23 736 / 22 712 | 690 / 405 / 220 / 66 | +17 až +25 pip |
Pri veľmi vysokej istote (0,75–0,85) mierne zlepšenie (+4 až +6 %), pri nižšej horšie. Malý efekt, do bota zatiaľ nie.

## Veľkosť podľa istoty – kauzálny prah (ako v live)
Prah = tretinový kvantil súčtu istoty na sviečkach so signálom za posledné okno signálov (1500 h); istota modelu =
percentil jeho odchýlky od mediánu za rovnaké okno. Dolná tretina 0,5× lot: pipy (pri rovnakej priemernej veľkosti)
22 734 → 24 486, pomer zisk/prepad 7,8 → 8,9, bez stratového roka. V bote: `CONF_LOW_LOT=0.5`.

## Kombinácia cez kód bota (engine.simulate + bias.confidence_low), seedy 0–2, náklad 0,5 pip
| variant | pipy min | priemer | prepad max | pomer | najslabší rok (min) |
|---|---|---|---|---|---|
| V1 | 22 734 | 24 338 | 2 902 | 7,8 | +283 (2026) |
| V1 + istota 0,5× | 24 836 | 26 342 | 2 955 | 8,4 | +405 |
| V1 + koniec mesiaca 5 | 27 657 | 29 000 | 2 333 | 11,9 | +700 |
| **V1 + koniec mesiaca 5 + istota 0,5×** | **30 310** | **31 395** | **2 206** | **13,7** | **+788** |
Pipy pri istote sú vážené lotom a normalizované na rovnakú priemernú veľkosť pozície.

## Patterny ako indikátory (M15): horšie
Patterny: engulfing, pin bar, inside bar, prieraz 20/96 sviečok, poloha v rozpätí 20/96, séria sviečok rovnakej farby,
vzdialenosť od okrúhlej ceny, stlačenie rozpätia (squeeze); navyše `dow_onehot,day`. Pridané k indikátorom M15 pre
lgbm aj meta modely, rovnaké vyhodnotenie:
| kombinácia | seed 0 bez / s patternami | seed 1 bez / s patternami |
|---|---|---|
| V1 | 23 956 / 22 912 | 22 734 / 19 804 (1 stratový rok) |
| V1 + koniec mes. 5 + istota 0,5× | 31 168 / 29 390 | 30 310 / 26 236 (1 stratový rok) |
Stromové modely si podobné informácie poskladajú z existujúcich indikátorov (sviečka, RSI, stochastic, vzdialenosti
od EMA/SMA); patterny pridávajú hlavne šum.

## Overenie na seede 3 (nezúčastnil sa žiadneho výberu), náklad 0,5 pip
| variant | pipy | prepad | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tvoj pôvodný .env | 13 032 | 3 753 | −835 | +24 | +416 | +549 | +1 727 | +4 995 | +1 268 | +2 477 | +2 326 |
| V1 | 27 146 | 3 072 | +1 100 | +1 940 | +3 634 | +1 325 | +5 456 | +6 192 | +2 985 | +3 645 | +951 |
| **V1 + koniec mes. 5 + istota 0,5×** | **33 703** | **2 221** | +2 601 | +1 686 | +5 146 | +1 528 | +6 023 | +8 243 | +2 425 | +3 586 | +1 633 |
Pri istote sú pipy vážené lotom a normalizované na rovnakú priemernú veľkosť. Rok 2026 je do 2. 12.

## Overenie implementácie v bote (plný `engine.run_backtest`, seed 0)
`MODEL_SEEDS=3 SIGNAL_Q=0.6 META_FILTER=true DAILY_BIAS=d1,w,m,q,y` (ostatné z tvojho .env):
7 711 obchodov, 24 153 pip, prepad 2 769, žiadny stratový rok (experiment: 7 738 obchodov, 23 956 pip, prepad 2 765).
S `SKIP_MONTH_END_DAYS=5`: 28 018 pip, prepad 2 178. S `CONF_LOW_LOT=0.5` navyše: 31 258 pip (vážené lotom,
normalizované), prepad 2 022. Roky 2018–2026: +3 530, +1 282, +4 788, +1 324, +5 567, +8 175, +1 533, +3 307, +751.

## Patterny aj na ostatných timeframoch (lgbm@H4 a MTF regresie M5–H4), seed 0: ešte horšie
| kombinácia | bez patternov | patterny M15 | patterny všetky TF |
|---|---|---|---|
| V1 | 23 956 | 22 912 | 18 850 (1 stratový rok) |
| V1 + koniec mes. 5 + istota 0,5× | 31 168 | 29 390 | 25 519 (1 stratový rok) |

Poznámka: prvý beh na H1 bol chybný (`main.load_data` čítal globálny config s M15, takže model H1 dostal M15 dáta a
indikátory vyšších TF sa pozerali do budúcnosti; výsledok 86 886 pip pri prepade 395 bol nereálny). Opravené
v skriptoch experimentov, H1 sa prepočítava. Behy M15 sa to netýka (TIMEFRAME sa nemenil).

## Timeframe H1 namiesto M15 (opravený beh, seed 0; HORIZON_BARS=4, EXIT_BARS=12 = rovnaký čas ako M15)
| kombinácia | M15 | H1 | H1 + patterny na všetkých TF |
|---|---|---|---|
| V1 | 23 956 (prepad 2 765, 0 strat. rokov) | 9 132 (4 792, 2) | 6 977 (5 451, 3) |
| V1 + koniec mes. 5 + istota 0,5× | 31 168 (2 028, 0) | 10 445 (3 752, 4) | 8 198 (5 010, 3) |
M15 ostáva výrazne najlepší. Ďalšie seedy H1 sa už nepočítali (rozdiel je príliš veľký).

## Kontrola SIGNAL_Q a počtu pozícií v plnej kombinácii (seedy 0–3, najhorší seed)
| SIGNAL_Q | 5 pozícií | 7 pozícií |
|---|---|---|
| 0,4 | 16 259 | 21 363 |
| 0,5 | 20 919 | 26 783 |
| **0,6** | 23 230 | **30 310** (prepad 2 221) |
| 0,7 | 22 272 | 29 519 (prepad 2 633) |
Žiadny variant nemá stratový rok. 0,6 a 7 pozícií ostáva.

## Plný backtest bota so všetkými novými nastaveniami (seedy 0–2)
`MODEL_SEEDS=3 SIGNAL_Q=0.6 META_FILTER=true DAILY_BIAS=d1,w,m,q,y SKIP_MONTH_END_DAYS=5 CONF_LOW_LOT=0.5`
(ostatné z tvojho .env), náklad navyše 0,5 pip/obchod, pipy vážené lotom a normalizované na rovnakú priemernú veľkosť:
| seed | obchody | pipy | PF pred 2022 / od 2022 (nevážené) | prepad | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 6 036 | 31 258 | – | 2 022 | +3 530 | +1 282 | +4 788 | +1 324 | +5 567 | +8 175 | +1 533 | +3 307 | +751 |
| 1 | 6 127 | 30 732 | 1,36 / 1,37 | 1 929 | +2 122 | +1 718 | +4 858 | +1 398 | +5 988 | +6 820 | +972 | +4 086 | +1 627 |
| 2 | 6 118 | 32 301 | 1,42 / 1,36 | 2 169 | +3 915 | +1 805 | +4 909 | +1 805 | +5 343 | +6 507 | +1 785 | +3 383 | +1 586 |
Pôvodný .env na rovnakých dátach: 12 000–13 000 pip, prepad 3 750–4 000, 1–2 stratové roky.
(Seed 0 je dopočítaný z behu bez dvoch posledných nastavení cez rovnaký kód; seedy 1 a 2 sú priame behy.)

## Model „zober zisk“ nad plnou kombináciou (seedy 0–3)
Najhorší seed 30 310 → 30 834–31 001 (P > 0,75–0,85); seed 2 a 3 mierne horšie. Šum → do bota sa nedáva.

## Kontrola live cesty (`engine.latest_signal`) so všetkými novými nastaveniami
Pri kontrole sa našla chyba v mojej úprave `walk_forward`: predikcie MTF prepisovali dáta filtrov, takže od druhého
obdobia meta a denné modely nemali predpoveď (v live aj v `python main.py backtest` by `META_FILTER` zablokoval
všetko). Opravené + test. Experimenty to neovplyvnilo (bežali cez vlastný walk-forward s ukladaním na disk).
Po oprave: studený štart ~3,5 min (10 mesačných modelov, MODEL_SEEDS=3), potom ~8 s na sviečku; signály všetkých 7
úrovní pyramídovania aj zmenšenie lotu sa na 6 z 6 porovnaných sviečok zhodujú s backtestom (2 sviečky v pondelok
o 00:00/00:45 live správne odloží – posledná H4 sviečka je z piatka, pôvodné správanie bota).

## Kolo 5: hladanie nastaveni (max pipy, min. stratovych mesiacov) + samostatne patternove modely

Metrika: naklad 0.5 pip/obchod, pipy od 2018 vazene lotom (normalizovane na priemerny lot 1), 107 mesiacov (2018-01 az 2026-11).
Vyber na seedoch 0-3 (najhorsi seed), overenie bez dalsieho ladenia na seedoch 4, 5, 6.

- Kolo 1 (`experimenty/gs.py s 1`): 648 kombinacii SQ x MQ x rozvrh pyramidy x pozicie x meta short x meta long x denny model.
  Denny model je vo vsetkych najlepsich, 7 pozicii > 5, meta short 0.3 najlepsie.
- Kolo 2 (`gs.py s 2`): koniec mesiaca 0/3/4/5/6, lot pri nizkej istote 1/0.5/0.25, patternovy filter.
  Najvacsi prinos: CONF_LOW_LOT 0.25. Koniec mesiaca 5 ostava najlepsi. Patternovy filter (jeden spolocny model) nepomaha.
- Samostatne patternove modely (`patmodel.py s fib|engulf|candle|trend`, `gs3.py`): 4 lgbm modely (Fibonacci urovne M15/H1/H4/D1,
  engulfing/harami/outside, pin/doji/hviezdy, trend/prierazy), kazdy s vahou; vazene skore ako dalsi hlas k MIN_AGREE alebo filter.
  Ziadna kombinacia nezvysila pipy (najlepsie: -7 % pipov). Filter "iba trend" znizil stratove mesiace 39 -> 34 (priemer),
  ale za -20 % pipov -> nepouzite.

| Nastavenie | seedy 0-3 najhorsi pips | max strat. mes. | max DD | seedy 4-6 najhorsi pips | max strat. mes. | max DD | stratovy rok |
|---|---|---|---|---|---|---|---|
| V1 (SQ0.6, tvoj rozvrh, istota 0.5) | 29 231 | 41 | 2 221 | 28 199 | 42 | 2 097 | 0 |
| A: V1 + istota 0.25 | 30 879 | 41 | 2 270 | 29 474 | 42 | 2 250 | 0 |
| B: SQ0.7, rovnomerny rozvrh, istota 0.25 | 33 757 | 39 | 3 065 | 32 063 | 44 | 2 758 | 1 (seed 4-6) |
| **C: B + long bez meta (META_LONG_Q=1)** | **33 724** | **38** | 3 966 | **33 640** | **41** | 3 615 | **0** |
| D: B + koniec mesiaca 6 | 33 163 | 39 | 3 635 | 31 460 | 45 | 2 543 | 0 |
| E: SQ0.6 MQ0.4 rovnomerny, istota 0.25 | 32 888 | 41 | 2 850 | 31 551 | 39 | 2 566 | 0 |

Plny backtest bota (seed 0, kod v repozitari): V1 30 258 pips / DD 2 022 / 42 strat. mesiacov; **C 34 730 / 3 373 / 37**; E 32 647 / 2 580 / 42.
Vybrane C (`.env.odporucane`). E je opatrnejsia alternativa s nizsim DD.

---

# Kolo 6: vahy hlasov, patternove modely (engulfing, Fibonacci, sviecky) – 12/2026

Data: RoboForex-ECN M5/M15/M30/H1/H4 2016-12 az 2026-12 (nova kopia od pouzivatela, rovnake obdobie ako kola 1-5).
Metrika ako v kole 5: naklad navyse 0,5 pip/obchod, pipy od 2018 vazene lotom (normalizovane na priemerny lot 1),
stratove mesiace 2018-01 az 2026-11 (107), PF z tychto pipov. Ciel: co najmenej stratovych mesiacov, co najviac pipov,
PF aspon 1,2 na kazdom seede. Vyber na seedoch 0-3, overenie bez dalsieho ladenia na seedoch 4-6.
Reprodukcia: nastavenie C (doterajsie `.env.odporucane`) seed 0: 32 086 pip, 38 stratovych mesiacov (kolo 5: 33 724 / 38).

## Vazene hlasovanie (`experimenty/gs6.py`)
Kazdy hlasujuci da -1/0/+1 (ak je v hornom q podiele svojich nedavnych hodnot), obchod ked vazeny sucet >= prah,
volitelne veto (hlasujuci nesmie byt proti). Hlasujuci: lgbm M15, lgbm@H4, MTF regresia, denny model (doteraz iba filter),
meta model long/short, 7 patternovych modelov.
1. Nahodne hladanie 400 kombinacii (seedy 0-3) -> 117 s PF >= 1,2 na vsetkych seedoch.
2. Lokalna mriezka 300 kombinacii okolo najlepsich.
Spolocny vzor najlepsich: **denny model ako hlas s vahou 1,5** (hlasuje iba v hornej polovici svojich odchylok),
**MTF regresia 1-1,5** (q 0,4), lgbm a lgbm@H4 iba 0,25-0,75. Stratove mesiace sa vahami tlacia tazko (~35 zo 107).

## Patternove modely (`patfeat2.py`, `patmodel2.py`)
Kazdy = dva lgbm (long/short), ciel = obchod podla pravidiel bota skonci v zisku, iba z patternovych indikatorov, walk-forward.
Nove: `eng` (engulfing v kontexte: velkost voci ATR, obrat po pohybe, pri extreme, objem, vek; M15/H1/H4/D1),
`fibx` (retracement + extenzie 1,272/1,618, zlata zona, odraz od urovne, zhoda urovni zo vsetkych TF),
`cand2` (hammer/shooting star v trende, marubozu, tweezer, piercing/dark cloud, kicker, three soldiers/crows,
morning/evening star, belt hold, 3 inside). Povodne z kola 5: `fib`, `engulf`, `candle`, `trend`.
AUC (seed 0, 2018-2026): Fibonacci 0,50-0,55 (jediny s miernym signalom), engulfing/sviecky ~0,48-0,53 (nahoda).
Ako hlas alebo filter (428 variantov nad 2 najlepsimi vahami, seed 0) **v priemere -4 000 az -10 000 pipov**;
Fibonacci ako filter najhorsie. Pri malej vahe (0,25-0,5) niektore pomohli – overene na vsetkych 7 seedoch:

| nastavenie | pipy min (7 seedov) | priemer | PF min | strat. mesiace priem. / max | DD max | najhorsi mesiac | strat. roky |
|---|---|---|---|---|---|---|---|
| C (doterajsie) | 32 086 | 35 196 | 1,198 | 37,4 / 41 | 3 492 | -2 420 | 1 |
| loc202 (iba vahy) | 35 444 | 38 986 | 1,250 | 38,7 / 41 | 3 519 | -2 556 | 0 |
| loc202 + engulf (vaha 0,5) | 35 332 | 38 803 | 1,256 | 35,4 / 39 | 3 421 | -2 485 | 0 |
| loc286 (iba vahy) | 33 939 | 35 909 | 1,259 | 35,0 / 39 | 3 263 | -2 339 | 0 |
| **loc286 + cand2 (vaha 0,25)** | **34 086** | 35 462 | **1,310** | **34,1 / 36** | **2 819** | **-1 877** | **0** |

Seedy 4-6 (nezucastnili sa vyberu): C 33 287 pip / 38,3 strat. mesiaca / PF 1,202; loc286 + cand2 34 086 / 33,3 / 1,310.
Casove rozdelenie: PF pred 2022 min 1,286, od 2022 min 1,288 (C: 1,174 / 1,198). Ak by sa vyberalo iba podla 2018-2021,
loc286 je 20. z 701 kombinacii; 10 najlepsich podla 2018-2021 ma od 2022 PF 1,29 (C 1,20), ale menej pipov.

loc286 + cand2: `VOTE_WEIGHTS=lgbm:0.75,lgbm@H4:0.75,mtf:1.5,daily:1.5,cand2:0.25`,
`VOTE_Q=lgbm:0.7,lgbm@H4:0.7,mtf:0.4,daily:0.5,cand2:0.5`, `VOTE_THRESHOLD=3`, `VOTE_VETO=mtf`, `PATTERN_MODELS=cand2`,
denny filter, meta short 0,3, koniec mesiaca 5, lot 0,25 pri nizkej istote, 7 pozicii (ako C).
Obchod: MTF + denny model suhlasia (1,5 + 1,5), alebo MTF + oba lgbm (1,5 + 0,75 + 0,75); patternovy model iba dorovnava
alebo pribrzdi hranicne pripady. Vaha cand2 0,25 a 0,5 dava rovnake obchody.

## Pocet pozicii, lot, koniec mesiaca (`siz1.json`, seedy 0-3)
7 pozicii > 5 > 3 aj v pocte stratovych mesiacov (menej pozicii = menej pipov, nie menej strat. mesiacov).
Bez vynechania konca mesiaca +7 az +10 stratovych mesiacov. CONF_LOW_LOT 0,25 ostava najlepsie (pri loc286 0,5 o 0,5 mesiaca
menej strat, ale -3 600 pipov).

## Riziko preucenia
Spolu ~1 700 kombinacii na 4 seedoch. Overenie na 3 dalsich seedoch overuje iba nahodnost modelov, nie nove obdobie –
vsetky seedy pouzivaju rovnake roky 2018-2026. Zlepsenie loc286 + cand2 oproti C: pipy v priemere rovnake (+0,8 %),
najhorsi seed +2 000; menej stratovych mesiacov (priemer -3,3), PF +0,11, prepad -20 %, najhorsi mesiac -1 877 namiesto
-2 420, o 31 % menej obchodov. Viac pipov dava loc202 + engulf (priemer +10 %), ale stratove mesiace ~ako dnes (35,4).

## Overenie implementacie v bote (plny `engine.run_backtest` s `.env.odporucane`, `experimenty/botrun6.py`)
| seed | obchody | pipy | PF | prepad | strat. mesiace | experiment (gs6) | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 8 309 | 35 582 | 1,329 | 2 641 | 34 | 35 190 / 1,325 / 35 | +3 597 | +2 134 | +7 365 | +1 452 | +5 153 | +8 288 | +3 181 | +1 201 | +3 211 |
| 4 | 8 372 | 34 217 | 1,312 | 2 819 | 34 | 34 086 / 1,310 / 34 | +3 195 | +1 710 | +6 358 | +845 | +6 167 | +7 780 | +3 227 | +779 | +4 156 |
(naklad navyse 0,5 pip, pipy vazene lotom; mala odchylka = iny seed meta modelov v bote, ako v kole 5)
Live cesta (`engine.latest_signal`, `experimenty/livecmp6.py`): signal aj zmensenie lotu sa zhoduju s backtestom na 7 zo 7
sviecok; studeny start ~6 min, potom ~14 s na sviecku (predtym ~8 s).

---

# Kolo 6b: veto, dalsie modely ako hlas, test mimo obdobia ladenia – 12/2026

## Veto (`veto1.json`, seedy 0-3)
Vsetky kombinacie veta (lgbm, lgbm@H4, mtf, daily, meta, patterny) a vypnuty denny filter nad A a B.
A: sucasne veto `mtf` 34,75 strat. mesiaca / 35 406 pip (priemer); najlepsia ina kombinacia (veto lgbm) 34,5 / 35 235 – v sume.
B: sucasne veto `lgbm,lgbm@H4,mtf` najlepsie; dalsie veta beru 15-20 % pipov. Bez denneho filtra vzdy horsie (+1-2 strat. mesiace,
PF ~1,21, stratovy rok). **Veto sa nemeni.**

## Dalsie modely ako hlas (`xmodels.py`, `new1.json` 525 variantov na seedoch 0-3, `val2.json` overenie na 0-6)
Nove hlasujuce: lgbm@H1, logisticka regresia (`logit`), nahodny les (`forest`, models.py), samostatne denne modely
`dly_d1/w/m/q/y` (doteraz iba ich priemer). Vyber na seedoch 0-3, seedy 4-6 bez dalsieho ladenia.
Stlpce 2014-16 a 2011-16: test mimo obdobia ladenia (nizsie), priemer seedov 0-1.

| nastavenie | strat. mes. 0-3 | 4-6 priem. / max | pipy min (0-6) | priemer | PF min | DD max | 2014-16 pipy / PF | 2011-16 pipy / PF | 2013 | 2014 | 2015 | 2016 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| doterajsie (pred kolom 6) | 36,8 | 38,3 / 41 | 32 041 | 34 901 | 1,198 | 3 492 | -2 631 / 0,95 | -3 303 / 0,98 | -5 267 | -5 036 | -429 | +2 834 |
| C | 35,8 | 34,0 / 34 | 33 402 | 35 529 | 1,256 | 3 263 | -2 949 / 0,92 | -1 563 / 0,98 | -1 992 | -5 077 | +19 | +2 110 |
| A | 34,8 | 33,3 / 34 | 33 876 | 35 309 | 1,309 | 2 819 | -2 523 / 0,92 | -1 146 / 0,98 | -1 963 | -5 199 | +115 | +2 561 |
| **A + forest (0,25, q 0,7)** | **32,8** | **32,7 / 34** | **34 777** | **36 035** | **1,338** | **2 522** | -2 032 / 0,93 | **+852 / 1,01** | -1 597 | -5 004 | +484 | +2 489 |
| A + forest s vetom | 32,2 | 33,7 / 35 | 34 651 | 36 019 | 1,339 | 2 527 | -1 682 / 0,94 | +1 153 / 1,02 | -1 643 | -4 789 | +461 | +2 646 |
| A + lgbm@H1 (0,25) | 34,2 | 33,7 / 34 | 33 100 | 35 911 | 1,272 | 3 049 | -2 044 / 0,94 | -84 / 1,00 | -2 050 | -5 047 | +429 | +2 575 |
| A + logit (0,25) | 34,0 | 33,0 / 34 | 33 345 | 35 788 | 1,274 | 3 225 | -2 576 / 0,92 | -820 / 0,99 | -1 728 | -4 977 | +162 | +2 239 |
| B | 34,5 | 36,7 / 39 | 34 999 | 38 646 | 1,254 | 3 421 | -4 379 / 0,90 | -3 870 / 0,94 | -1 477 | -7 049 | -880 | +3 550 |
| B + dly_y (0,5) | 33,0 | 33,7 / 34 | 36 871 | 39 779 | 1,278 | 3 341 | -3 574 / 0,91 | -3 382 / 0,93 | +192 | -7 014 | -223 | +3 663 |

A + forest = A + `forest` s vahou 0,25 (hlasuje v hornych 30 % svojich odchylok), prah 3,125 (pri vahach po 0,25 = 3,25).
Viac novych modelov naraz (forest + lgbm@H1, forest s vahou 0,5) bolo horsie. Forest **nesmie** vstupovat do velkosti lotu
(CONF_LOW_LOT): s nim 34,6 strat. mesiaca, DD 3 146, pipy -1 300 (`conf1.json`) -> novy kluc `CONF_MODELS=lgbm,lgbm@H4`.

## Test mimo obdobia ladenia (2011-2016; data RoboForex od 1996, M5 az od 2016-12 -> MTF iba M15-H4)
Spread v starych datach = body/10, nulove hodnoty doplnene hodinovym profilom (median 0,4-0,5 pip), naklad navyse 0,5 pip.
1. Data od 2012-07, test 2014-01 az 2016-11: vsetko v strate (PF 0,83-0,95) – ale modely mali iba 1,5-3 roky historie.
2. **Data od 2009-01, plne 5-rocne okna** (ako live), test 2014-01 az 2016-11: stale strata, PF 0,87-0,96.
   Prva polovica (2014-01 az 2015-05) PF 0,67-0,84, druha (2015-06 az 2016-11) PF 1,01-1,12.
3. Siroke okno 2011-01 az 2016-11: zhruba nula (PF 0,93-1,02). Rok 2014 je stratovy vo vsetkych variantoch (-4 800 az -7 000 pip),
   2013 vacsinou tiez, 2016 vsade zisk.
Zaver: vysledky 2018-2026 nie su nahoda seedu (7 seedov, PF min 1,34), ale vyhoda bota zavisi od obdobia – v 2013-2015
by nezarabal. Prerobene nastavenia (A, A + forest) stratia v zlom obdobi menej nez doterajsie; A + forest je najlepsie
aj mimo obdobia ladenia (2011-2016 +852 pip, doterajsie -3 303).

## Ochranny vypinac (`ks6.py`): nevstupovat, ked virtualne obchody za poslednych N dni stratili
Na 2011-2016 pomoze (60 dni, -1 000 pip: +852 -> +5 107 pip, PF 1,01 -> 1,11), ale na 2018-2026 (7 seedov) berie
~4 800 pip a pridava 1,6 strat. mesiaca (aj so zmensenim lotu na 0,5 -2 400 pip). Vybrany by bol podla obdobia, ktore malo
byt nezavisle -> **nezavedeny**.

## Overenie v bote: `.env.odporucane` = A + forest (plny `engine.run_backtest`, `botrun6.py`)
| seed | obchody | pipy | PF | prepad | strat. mesiace | experiment (gs6) | A v bote (pipy / PF / DD / strat. m.) |
|---|---|---|---|---|---|---|---|
| 0 | 7 961 | 35 596 | 1,346 | 2 478 | 35 | 34 777 / 1,338 / 2 396 / 32 | 35 582 / 1,329 / 2 641 / 34 |
| 4 | 8 004 | 36 096 | 1,348 | 2 550 | 34 | 35 846 / 1,346 / 2 511 / 34 | 34 217 / 1,312 / 2 819 / 34 |
Roky seed 0: 2018 +3 209, 2019 +1 985, 2020 +7 143, 2021 +1 677, 2022 +5 081, 2023 +8 962, 2024 +3 298, 2025 +1 189, 2026 +3 053.
Rozdiel v strat. mesiacoch na seede 0 su mesiace okolo nuly (2019-12 -1 pip, 2021-09 -6 pip). Live cesta (`livecmp6.py`):
zhoda 7 zo 7 sviecok (signal aj lot). Predchadzajuce odporucanie ostava ako `.env.odporucane_A`.
