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
