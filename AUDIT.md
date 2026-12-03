# Audit trading bota (EURJPY M15) – 12/2026

Kód bota pri audite nebol menený. Čísla pochádzajú z backtestov na dátach RoboForex-ECN (2016-12 až 2026-12)
s `.env` používateľa (M15, `lgbm,lgbm@H4` + MTF regresia, 7 pozícií, SL 30 pip / min 2 ATR, TP 100,
`EXIT_BARS=48`, zatváranie o 22:00, trend filter D1). „Pred 2022“ = obdobie, podľa ktorého sa rozhoduje;
„od 2022“ = kontrola. Odkazy `súbor:riadok` sú na vetvu `claude/clever-dijkstra-b9c1ac`.

---

## A. Shorty samostatne + indikátory dňa (experiment)

Spôsob: predpovede modelov z walk-forwardu sa uložili a varianty pre shorty sa nasimulovali nad nimi
(`engine.simulate`, rovnaké pravidlá ako bot). Každý riadok je priemer 2 behov (`MODEL_SEED` 0 a 1),
každý beh priemeruje 3 modely (`MODEL_SEEDS=3`). Longy sú vo všetkých variantoch nezmenené.

„Short model“ = samostatný `lgbm` naučený priamo na to, či **short obchod podľa pravidiel bota**
(SL/TP, short zatvára na ask, 48 sviečok, 22:00) skončí v zisku. V tréningových dátach to bolo 41,8 %
shortov. Short sa otvorí iba vtedy, keď pôvodný signál dá short **a zároveň** short model je nad svojím
nedávnym mediánom (resp. v hornom 30 % podiele).

**Pôvodné indikátory**

| variant | PF pred 2022 (rozpätie) | pipy pred 2022 | PF od 2022 | pipy od 2022 | shorty PF pred / od 2022 | max. prepad (pip) |
|---|---|---|---|---|---|---|
| oba smery (súčasný stav) | 1.049 (1.040–1.057) | +2201 | 1.216 | +13831 | 0.99 / 0.97 | 3053 |
| iba longy | 1.090 (1.066–1.114) | +1788 | 1.384 | +14613 | – | 2044 |
| short prah ×0.5 | 1.075 (1.047–1.102) | +2130 | 1.326 | +14770 | 1.01 / 1.03 | 2164 |
| short prah ×0.33 | 1.032 (1.017–1.046) | +787 | 1.383 | +15574 | 0.80 / 1.36 | 2789 |
| short iba v D1 downtrende | 1.042 (1.034–1.051) | +1428 | 1.278 | +13561 | 0.95 / 0.92 | 2738 |
| **short + short model > medián** | **1.074 (1.071–1.076)** | **+3076** | 1.248 | +14051 | 1.04 / 0.97 | 2615 |
| short + short model top 30 % | 1.093 (1.090–1.096) | +3479 | 1.305 | +15631 | 1.08 / 1.07 | 2377 |
| downtrend + short model > medián | 1.064 (1.048–1.080) | +2030 | 1.320 | +14150 | 1.01 / 0.94 | 2199 |

**S indikátormi dňa (`FEATURES_EXTRA=dow_onehot,day`)**

| variant | PF pred 2022 (rozpätie) | pipy pred 2022 | PF od 2022 | pipy od 2022 | shorty PF pred / od 2022 | max. prepad (pip) |
|---|---|---|---|---|---|---|
| oba smery | 1.048 (1.043–1.052) | +2146 | 1.248 | +15121 | 1.04 / 1.01 | 3719 |
| iba longy | 1.042 (0.965–1.119) | +738 | 1.420 | +15101 | – | 2226 |
| short prah ×0.5 | 1.060 (1.020–1.100) | +1671 | 1.364 | +15486 | 1.07 / 1.06 | 2390 |
| short prah ×0.33 | 1.047 (1.000–1.094) | +1083 | 1.423 | +16244 | 1.06 / 1.52 | 1908 |
| short iba v D1 downtrende | 1.057 (1.037–1.076) | +1874 | 1.316 | +14516 | 1.06 / 0.97 | 2741 |
| **short + short model > medián** | **1.073 (1.063–1.083)** | **+3013** | 1.271 | +14522 | 1.09 / 0.97 | 2901 |
| short + short model top 30 % | 1.048 (1.027–1.068) | +1805 | 1.305 | +14991 | 1.05 / 0.99 | 2993 |
| downtrend + short model > medián | 1.066 (1.031–1.101) | +2027 | 1.325 | +13604 | 1.10 / 0.79 | 2129 |

**Závery**
1. Shorty súčasného modelu sú v oboch obdobiach okolo nuly (PF 0.97–1.04).
2. **Short model > medián** je jediný variant, ktorý zlepšil obdobie pred 2022 **v oboch sadách indikátorov
   a pri všetkých 4 behoch**: najhorší beh (1.063) je lepší než najlepší beh súčasného stavu (1.057).
   Pred 2022 dáva aj najviac pipov (+3000 vs. +2200). Shorty od 2022 však zostávajú pod 1 (0.97).
3. „Top 30 %“ vyzerá najlepšie s pôvodnými indikátormi, ale s indikátormi dňa sa nezopakoval, preto ho
   považujem za šum.
4. „Iba longy“ má najlepší PF a najnižší prepad od 2022, ale pred 2022 je nestabilný (0.965–1.119)
   a zisk od 2022 je daný rastom EURJPY zo 131 na 184. Je to stávka na pokračovanie trendu, nie zlepšenie modelu.
5. Filter D1 downtrendu shortom nepomohol.
6. **Indikátory dňa: bez preukázateľného prínosu.** Pred 2022 sú rovnaké (1.048 vs. 1.049), od 2022
   je PF trochu vyšší (1.248 vs. 1.216), ale prepad je väčší (3719 vs. 3053 pip).
7. Upozornenie: bolo testovaných 8 variantov × 2 sady indikátorov. Najlepší z mnohých pokusov je vždy
   optimistický odhad. Short model by sa mal pred nasadením overiť na ďalších seedoch a na inom páre.

---

## B. Audit

Závažnosť: **[K]** kritické – rieš pred reálnym účtom, **[V]** vysoké, **[S]** stredné, **[N]** nízke.

### 1. Slabé miesta architektúry

**1.1 [V] Pravidlá obchodovania sú naprogramované dvakrát: backtest a live.**
`engine.simulate` (`engine.py:312–412`) a `live.Trader` (`live.py:63–229`) implementujú tie isté pravidlá
nezávisle: zatváranie pred rolloverom, `CLOSE_ON_OPPOSITE`, pyramídovanie, spread limit a trend filter.
Rozdiely už existujú:
- `MAX_DAILY_LOSS` je iba v live (`live.py:210`), backtest ho nepozná;
- provízia sa počíta iba v live kontrole dennej straty (`mt5_connector.py:201`), backtest ju nepozná.

Neexistuje test, ktorý by live logiku prehral na historických dátach a porovnal so `simulate`.
Každá nová voľba sa musí dopísať na dve miesta.

**1.2 [S] Konfigurácia je globálny objekt načítaný pri importe a `.env` prepisuje prostredie.**
`config.py:11` volá `load_dotenv(..., override=True)` a na konci súboru vytvára `cfg = Config()`.
Premenná prostredia teda nemôže prepísať hodnotu z `.env`. Pri tomto audite to reálne spôsobilo neplatný
beh: `MTF_MODE=off` zadané zvonka sa ignorovalo a výsledok bol identický so základom.
Dávkové testovanie viacerých nastavení je preto ťažkopádne a náchylné na chyby.

**1.3 [S] Veľký počet parametrov a režimov.**
`config.py` číta 76 kľúčov z `.env`. Režimy sa násobia: `MTF_MODE` 4 možnosti × `ROLLOVER_MODE` 3 ×
`SPREAD_MODE` 3 × `CLOSE/REVERSE_ON_OPPOSITE` × `DAILY_TRADE` × pyramídovanie. `simulate` má vetvu pre
každý z nich. Väčšina kombinácií nemá test a každý parameter je ďalšia možnosť prispôsobiť sa histórii
(pozri 6.3).

**1.4 [V] Bez monitoringu a upozornení.**
`live.py:260` zachytí každú výnimku, zapíše ju do logu a za 10 s skúša znova, nikoho neupozorní.
V `step()` (`live.py:233–235`) beží `update_data()` **pred** `manage_exits()`. Ak sťahovanie dát opakovane
padá, časový výstup ani zatváranie o 22:00 sa nevykonajú a pozície zostanú otvorené cez rollover a noc
(pozri 3.3).

**1.5 [N] Výsledok závisí od náhodného seedu, architektúra s tým nepočítala.**
`models.py` mal pevný `random_state` a report vznikal z jedného behu. Opravené voliteľne cez
`MODEL_SEEDS` / `MODEL_SEED` a `robustness.py`. Štandardom to zatiaľ nie je.

Pozitívne, overené:
- výpočet v live je rýchly: studený štart 32 s, ďalšia sviečka 4 s, limit `MAX_ENTRY_DELAY_SEC` je 180 s;
- stav sa číta z MT5 (pozície, história obchodov), takže reštart nespôsobí duplicitný obchod
  (`live.py:179`, `mt5_connector.py:216`);
- indikátory sú kauzálne a cieľ `trade` sa zhoduje so simuláciou (testy v `tests/`).

### 2. Potenciálne chyby v trading logike

**2.1 [V] Model sa učí niečo iné, než podľa čoho bot obchoduje.**
Cieľ v režime `move` je smer ceny o `HORIZON_BARS` sviečok (`engine.py:88`; predvolba M15 = 16 sviečok,
teda 4 h, `config.py:23`). Cieľ ignoruje cestu ceny. Obchod sa pritom riadi SL 30 pip / 2 ATR, TP 100 pip,
výstupom po 48 sviečkach a zatvorením o 22:00. V behu s 3 seedmi skončilo **2913 zo 7654 obchodov na SL**
(priemer −32,8 pip) a 2592 zatvorením o 22:00. Model teda môže správne odhadnúť smer o 4 h,
a obchod napriek tomu skončí na SL cestou.

**2.2 [V] Short je iba „nízke P(rast)“.**
Jeden model predpovedá P(rast) a short vzniká, keď je P nízke (`engine.py:195–216`). Pravidlá obchodu však
nie sú symetrické: short zatvára na ask (`engine.py:403`), swap je −1,45 pip vs. +0,1 a EURJPY mal
dlhodobý rastový trend. Výsledok: shorty majú PF 0,97–1,04 v oboch obdobiach (časť A).

**2.3 [S] Prahy hlasovania miešajú predpovede rôznych mesačných modelov.**
`votes()` (`engine.py:195–201`) porovnáva predpoveď s kĺzavým mediánom a kvantilom za `signal_window`
= 1500 h ≈ 6000 sviečok M15 ≈ 3 mesiace, teda predpovede 3–4 rôznych mesačných modelov. Ak nový model
po pretrénovaní posunie úroveň P, je niekoľko týždňov systematicky „nad mediánom“ a hlasuje jedným smerom.
Toto je hypotéza z kódu, empiricky som ju neoveroval.

**2.4 [S] Spúšťanie SL/TP shortu používa surový spread sviečky, ktorý je často 0.**
`ask_add = spr * pip` (`engine.py:321`) nepoužíva dolnú hranicu `SPREAD_PIPS`. V dátach M15 má
**34 % sviečok spread 0,0** a medián spreadu v rokoch 2020–2025 je 0,0. MT5 ukladá jednu hodnotu spreadu
na sviečku, nie maximum počas nej. Short SL sa preto v backteste spúšťa neskôr, než by sa reálne spustil
pri rozšírenom spreade (správy, 22:00–02:00, kde je medián 0,5 pip).

**2.5 [N] `CLOSE_ON_OPPOSITE` zatvorí naraz všetkých až 7 pozícií** na jeden opačný signál
(`engine.py:337–341`, `live.py:158–164`). Nie je to chyba, ale veľká korelovaná udalosť (pozri 4.3).

Overené ako správne: vstup na open ďalšej sviečky; pri zásahu SL aj TP v jednej sviečke sa ráta SL;
gap cez SL sa ráta za open; medzera medzi tréningom a testom (`engine.py`, `train_fold`); trend filter
používa iba predošlý deň.

### 3. Riziká v exekúcii obchodov

**3.1 [K] Provízia sa v backteste nemodeluje.**
Čistý výsledok je `gross - spread - SLIPPAGE_PIPS + swap` (`engine.py:410`), provízia nikde.
Spread 0,0 v tretine sviečok je typický pre ECN účet, kde broker berie províziu za lot.
Citlivosť (priemer 3 seedov):

| odpočet na obchod | PF pred 2022 | pipy pred 2022 | PF od 2022 |
|---|---|---|---|
| 0 pip | 1.057 | +2558 | 1.215 |
| 0,3 pip | 1.034 | +1516 | 1.193 |
| 0,6 pip | **1.010** | **+475** | 1.172 |
| 1,0 pip | **0.980** | **−913** | 1.144 |

Ak tvoj účet platí províziu okolo 0,6 pipu za obchod tam a späť, výhoda pred 2022 zmizne.

**3.2 [V] Sklz je nulový (`SLIPPAGE_PIPS=0`).**
SL je stop príkaz, teda pri spustení trhový príkaz. Backtest ho plní presne na SL; výnimkou je iba gap na
open (`engine.py:373`). `DEVIATION_POINTS=20` (`config.py:192`) povoľuje 2 pipy odchýlky pri vstupe.

**3.3 [K] Časový výstup a zatvorenie o 22:00 robí iba bežiaci bot.**
U brokera je iba SL/TP (`mt5_connector.py:266–285`); výstupy po 48 sviečkach a o 22:00 vykonáva klient
(`live.py:63–73`). Ak počítač, MT5 alebo internet vypadne (prípadne nastane 1.4), pozície zostanú cez
rollover, noc (short swap −1,45 pip) aj **víkend**: piatkové zatvorenie o 22:00 sa nevykoná a pondelkový
gap SL neochráni. Pri 7 pozíciách naraz je to násobné riziko.

**3.4 [S] Neúspešný príkaz sa už neopakuje** (`live.py:227–229`, `done_bar` sa nastaví pred `open`).
Je to zámerné (radšej vynechať než otvoriť dvakrát), ale backtest predpokladá, že sa vyplní každý vstup.

**3.5 [N] SL/TP sa počítajú od bidu v čase odoslania** (`mt5_connector.py:271`), nie od skutočnej ceny
plnenia. Pri sklze sa vzdialenosť SL/TP mierne posunie.

### 4. Nedostatky risk managementu

**4.1 [K] Denný limit straty je v tvojom `.env` vypnutý.**
`MAX_DAILY_LOSS=1` znamená 100 % zostatku. Podmienka v `live.py:210` sa teda prakticky nikdy nesplní.
`config._check` rozsah nekontroluje (`config.py:185`). Aj pri rozumnej hodnote limit iba zastaví nové
vstupy a otvorené pozície nezatvára. Backtest ho nesimuluje.

**4.2 [V] Pevné loty pri premenlivom SL.**
Pri zadanom `LOT` / `LOT_SCHEDULE` sa `RISK_PER_TRADE` ignoruje (`live.py:216–219`). SL je však
max(30 pip, 2×ATR), takže riziko obchodu v peniazoch kolíše podľa volatility, a v najvolatilnejších chvíľach
je najväčšie.

**4.3 [V] Pyramídovanie 7 pozícií = sústredená stávka na trend.**
Obchody 4.–7. v poradí majú pred 2022 PF 1,02 (priemer +0,2 pip), od 2022 PF 1,30 (časť A, `EXPERIMENTY.md`).
Mimo silného trendu teda pridávajú riziko bez výnosu. Max. prepad pri obchodovaní oboma smermi je
3053 pip, pri samotných longoch 2044 pip (súčet cez pozície).

**4.4 [V] Chýba limit celkovej expozície, týždenný či mesačný drawdown stop a vypínač pri odchýlke od backtestu.**
Bot nesleduje, či sa live výsledky nezačali odlišovať od očakávaní.

**4.5 [V] Brána pre reálny účet prejde alebo neprejde podľa náhody.**
Brána (`report.py:127`) hodnotí jeden beh na tých istých dátach, na ktorých sa ladilo. S priemerom
3 seedov vyšiel PF celkom **1,150** (seed 0) a **1,144** (seed 1), pričom hranica je 1,15. Tvoj report
prešiel s PF 1,233 iba vďaka šťastnému seedu.

**4.6 [S] Celý výnos závisí od jedného makro faktora.**
V rokoch 2022–2025 zarobili prakticky všetko longy počas oslabovania jenu. Otočenie (napríklad zvyšovanie
sadzieb v Japonsku) by stratégiu vrátilo k výsledkom pred 2022, teda okolo nuly.

### 5. Možnosti zlepšenia profitability (podložené testom)

| zmena | dôkaz | očakávaný efekt | istota |
|---|---|---|---|
| short model ako filter shortov | časť A: 4/4 behy lepšie pred 2022 | +0,025 PF, +40 % pipov pred 2022 | stredná |
| prísnejší prah shortov (×0,5) | časť A | nižší prepad, PF +0,01–0,03 | nízka–stredná |
| menej pozícií (bez 7., zvážiť 3–5) | 7. pozícia najhoršia v 5 zo 6 behov | nižší prepad, výnos podobný | stredná |
| vynechať vstupy 13:00–17:59 servera | PF 0,85 pred 2022 (bag3), celkovo 0,99 | menej strát | **nízka – výsledok hľadania v dátach, overiť** |
| cieľ zosúladený s obchodom (meta-labeling aj pre longy) | 2.1; short model je jeho prvá verzia | lepší výber obchodov | stredná |
| indikátory dňa | časť A: bez rozdielu pred 2022 | ~0 | – |
| indikátory z USDJPY / EURUSD | EURJPY = euro × jen, model nevidí, ktorá zložka sa hýbe | neznámy | neoverené |
| `LABEL_MIN_ATR`, `MTF_MODE=off` | `EXPERIMENTY.md`: horšie | – | zamietnuté |

Profitabilitu najviac určujú náklady (3.1): nižšia provízia alebo menej obchodov s malým priemerom
by priniesli viac než ktorýkoľvek nový indikátor.

### 6. Overfitting

**6.1 [K] Šum medzi seedmi je väčší než efekt väčšiny nastavení.**
Ten istý `.env` dal od 2022 PF 1,19 až 1,34; pred 2022 1,02 až 1,09 (`EXPERIMENTY.md`).
Každé ladenie podľa jedného behu z veľkej časti vyberá šťastný seed.

**6.2 [V] `LOT_SCHEDULE=0.01,0.01,0.01,0.03,0.02,0.03,0.01` a `PYRAMID_Q_SCHEDULE=1,0.5,1,0.5,1,0.5,1`
sú nastavené na šum.**
Najväčšie loty sú na 4. a 6. pozícii, ktoré mali v tvojom reporte najvyšší PF (1,46 a 1,33). Poradie
pozícií podľa PF sa medzi seedmi mení:

| pozícia | tvoj beh | seed A | seed B | MTF off seed 1 | bag3 | bag3 s1 |
|---|---|---|---|---|---|---|
| 4. | 1. najlepšia | 2. | 1. | 2. | 1. | 1. |
| 6. | **2.** | 4. | 4. | **6.** | 4. | 3. |
| 7. | 5. | 7. | 6. | 7. | 7. | 7. |

4. pozícia je konzistentne dobrá. 6. pozícia je náhoda. 7. pozícia je konzistentne najhoršia.

**6.3 [V] Kontrolné obdobie od 2022 už nie je nezávislé.**
`config.py` (`REPORT_SINCE`) ho opisuje ako obdobie mimo výberu stratégie. Tvoj `.env` sa však od testovanej
predvoľby M15 (`lgbm,mlp`, SL 4 ATR, bez TP; `config.py:23`) líši takmer vo všetkom: modely, MTF, SL/TP,
výstup, 7 pozícií, rozvrhy lotov. Tieto voľby vznikli pri pohľade na celé obdobie vrátane 2022+.

**6.4 [V] Pred 2022 nie je výhoda štatisticky preukázaná** (t = 0,2–1,0 vo všetkých behoch).
Celkové t > 2 vytvára hlavne obdobie 2022+, ktoré je zároveň obdobím ladenia (6.3).

**6.5 [S] MTF regresia má takmer nulovú predikčnú silu.**
V tvojom reporte je AUC 0,50–0,52 a 27 % regresií je stlmených (`mtf.py:101`). Jej vypnutie výsledok
zhoršilo, takže pomáha skôr ako tretí hlasujúci, ktorý umožní zhodu 2 z 3, než ako predpoveď.

**6.6 [S] Aj tento audit testoval veľa variantov** (16 v časti A, 14 v `EXPERIMENTY.md`).
Odporúčania so „strednou“ istotou treba pred nasadením overiť novými seedmi a na inom páre.

---

## C. Prioritizovaný plán zlepšení

**P0 – pred akýmkoľvek reálnym účtom (bezpečnosť a pravdivý backtest)**
1. `MAX_DAILY_LOSS` nastaviť na 0,02–0,03, pridať kontrolu rozsahu do `config._check`, pri dosiahnutí
   zvážiť aj zatvorenie pozícií, a simulovať ho v backteste (4.1).
2. Zistiť skutočnú províziu účtu a doplniť `COMMISSION_PIPS` do `simulate` a `trade_outcomes`;
   `SLIPPAGE_PIPS` aspoň 0,2. Potom znova vyhodnotiť, či stratégia pred 2022 zarába (3.1, 3.2).
3. `MODEL_SEEDS=3` ako štandard a bránu vyhodnocovať z viacerých seedov (minimum, nie najlepší) (4.5, 6.1).
4. Upozornenia (Telegram/e-mail) pri výnimke v cykle, výpadku MT5 a neúspešnom zatváraní. Pred víkendom
   overiť, že nič nie je otvorené; pri výpadku dát spustiť `manage_exits` aj tak (1.4, 3.3).

**P1 – zníženie rizika a odstránenie preučenia**
5. Rovnomerný `LOT_SCHEDULE` a `PYRAMID_Q_SCHEDULE` alebo `RISK_PER_TRADE` namiesto pevných lotov;
   `MAX_POSITIONS` 3–5 overiť cez `robustness.py` (4.2, 4.3, 6.2).
6. Short model ako voliteľný filter (`SHORT_MODEL=true`) v `engine` aj `live`. Pred zapnutím overiť
   na nových seedoch (časť A).
7. Paritný test: prehrať rozhodovanie `live.Trader` na histórii a porovnať so `simulate` (1.1).

**P2 – architektúra**
8. Jedna implementácia pravidiel obchodu (stavový automat), ktorú volá backtest aj live (1.1).
9. Konfigurácia bez globálneho singletonu a bez `override=True` (1.2). Zredukovať nepoužívané režimy (1.3).
10. Cieľ zosúladený s obchodom (meta-labeling) aj pre longy (2.1); preveriť posun prahov po pretrénovaní (2.3).

**P3 – výskum (každý krok overiť pred 2022, viac seedov, potom iný pár)**
11. Indikátory z USDJPY a EURUSD.
12. Hypotéza o hodinách 13:00–17:59.
13. Rovnaké nastavenie na GBPJPY / USDJPY bez úprav (test, či nejde o prispôsobenie EURJPY).
