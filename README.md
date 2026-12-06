# fxbot: EURJPY ML bot pre MetaTrader 5

## Instalacia (Windows, spusteny MT5 terminal)
    pip install -r requirements.txt
    copy .env.example .env        (a dopln udaje)
Pouzi novy priecinok a novy .env. Zo stareho prenes iba MT5_*, SYMBOL a TIMEFRAME
(niektore stare kluce ako SL_ATR by prepisali predvolby).
V MT5: Nastroje > Moznosti > Grafy > Max. sviecok v grafe = Unlimited, restart MT5.
Pre posielanie prikazov zapni v terminali Algo Trading.

## Prikazy
    python main.py all        stiahne data a spravi walk-forward test (H1 na 2 jadrach cca 15 min, M15 cca 20 min)
    python main.py backtest   iba test na uz stiahnutych datach
    python main.py signal     aktualny signal, nic neobchoduje
    python main.py live       live
Vysledky: reports/monthly_*.csv (mesacne pipy a PF), trades_*.csv, report_*.json

## Ako funguje test
Kazdy mesiac sa model natrenuje na predoslych 5 rokoch a otestuje na nasledujucom mesiaci, ktory nevidel.
Vyber indikatorov (20 z 53) prebieha vzdy iba z treningovych dat. Live pouziva tie iste funkcie.

## Filter volatility
Obchod iba ked je percentil ATR(14) za poslednych 1500 obchodnych hodin v rozsahu VOL_MIN_PCT az VOL_MAX_PCT.
Casovy filter bol odstraneny. Hranica 0.5 bola vybrana na verejnych H1 datach 2015-2021.
Filter volatility NEODSTRANUJE obchody okolo rolloveru. Preto:
 - MAX_SPREAD_PIPS blokuje vstup pri sirokom spreade (v backteste iba podla spreadu ulozeneho vo sviecke,
   co byva minimum sviecky, takze test je optimistickejsi nez live)
 - report ukazuje vysledok aj BEZ rollover obchodov (iba diagnostika, nic nefiltruje)
 - ROLLOVER_HOURS=23,0,1,2 plati pre cas servera = New York + 7 h. Over si cas svojho brokera.
Spread chrani iba vstup. SL/TP a casovy vystup mozu prebehnut aj pri sirokom spreade.

## Odporucana zostava M15 (test 12/2026, data RoboForex 2011-2026, test 2016-2026)
    MODELS=lgbm,lgbm@H4  N_FEATURES=0  MTF_MODE=vote  MTF_TIMEFRAMES=M5,M15,M30,H1,H4  MIN_AGREE=2
    SIGNAL_Q=0.3  MTF_Q=0.3  VOL_MIN_PCT=0.0  CLOSE_ON_OPPOSITE=true
    MAX_POSITIONS=5  PYRAMID_Q_SCHEDULE=1,0.6,0.36,1,0.6
    EXIT_BARS=48  SL_PIPS=30  TP_PIPS=100  ROLLOVER_MODE=close  ROLLOVER_CLOSE_HOUR=22  LAST_ENTRY_HOUR=20
Tri hlasy (lgbm na M15, lgbm na H4, MTF regresia); obchod, ked suhlasia aspon 2 a ziadny nie je proti.
Ten isty opacny signal obchod zavrie (a ak sa da, otvori opacny).
Prisnost dalsich obchodov rovnakym smerom: 1., 2., 3. ako doteraz (x0.6), 4. opat ako 1., 5. ako 2.
Vysledok: 8174 obchodov, +28453 pip, PF 1.27, t 5.0, max. prepad 1503 pip, zisk v 11 z 11 rokov.
  bez rozvrhu (PYRAMID_Q_FACTOR=0.6): +21717 pip, PF 1.24, prepad 1255
  6 pozicii, PYRAMID_Q_SCHEDULE=1,0.6,0.36,1,0.6,0.36: +31758 pip, PF 1.29, prepad 1608
Testovane a horsie: LABEL_MODE=trade (ciel podla vysledku obchodu: +25982 pip, PF 1.21, prepad 3879), MTF s M1 a D1, MTF rozdelena na hlasy podla TF, lgbm na M1/M5/M30/H1/D1,
spolocny lgbm na viacerych TF, Fibonacci, formacie, pivoty, ML vystup, trailing stop.

## Filter trendu a SL podla volatility (12/2026)
SL_MIN_ATR=2: SL = vacsie z SL_PIPS a 2 x ATR(M15). TREND_FILTER_EMA_D1=100, TREND_FILTER_Z=1.5: obchod sa
neotvori proti dennemu trendu, ked je silny (z = (uzaver - EMA100 dni) / (vol * sqrt(25)), vcerajsi uzaver).
Opacny signal (CLOSE_ON_OPPOSITE) zatvara obchody aj vtedy, ked filter novy vstup zablokuje.
Test 2016-2026: +34071 pip, PF 1.34, prepad 1627 (bez nich +31786, PF 1.29, prepad 1608); 2022 +2699 (+2429),
2024 +2192 (+1505). Testovane a nepomohlo: menej pozicii pri vysokej volatilite, prestavka po seriach SL,
meta-model (lgbm) ako filter vstupov.

## Filtre a velkost podla istoty (12/2026, EXPERIMENTY.md kolo 3 a 4)
Vsetko je volitelne a predvolene vypnute. Zapnutie meni odtlacok -> treba novy `backtest` pred realnym uctom.
```
MODEL_SEEDS=3
SIGNAL_Q=0.6
META_FILTER=true          # long/short modely ucene na vysledku obchodu podla pravidiel bota
META_LONG_Q=0.5           # long iba ak je long model nad svojim nedavnym medianom
META_SHORT_Q=0.3          # short iba ak je short model v hornych 30 % svojich hodnot
DAILY_BIAS=d1,w,m,q,y     # denne modely smeru dna z predoslych dni/tyzdnov/mesiacov/stvrtrokov/rokov (priemer)
SKIP_MONTH_END_DAYS=5     # bez novych vstupov v poslednych 5 pracovnych dnoch mesiaca
CONF_LOW_LOT=0.5          # obchod s najnizsou istotou modelov (dolna tretina) ma polovicny lot
```
Test na 3 seedoch (naklad navyse 0,5 pip/obchod): najhorsi seed 22 734 pip (iba META_FILTER + DAILY_BIAS +
SIGNAL_Q 0.6) -> 30 310 pip so vsetkym, prepad 2 900 -> 2 200, kazdy rok 2018-2026 v zisku.
`CONF_LOW_LOT=0.5` pri LOT_SCHEDULE s 0.01 nefunguje (0.005 sa zaokruhli na 0 a obchod sa neotvori) - lot zdvojnasob.
Predcasne vystupy (breakeven, trailing stop, ML model vystupu) a patterny ako indikatory boli v teste horsie.

## Vazene hlasovanie a patternovy model (12/2026, EXPERIMENTY.md kolo 6)
```
MODELS=lgbm,lgbm@H4,forest         # forest = nahodny les, iba dalsi hlas
CONF_MODELS=lgbm,lgbm@H4           # modely, z ktorych sa pocita istota pre CONF_LOW_LOT (forest nie)
VOTE_MODE=weighted                 # count = povodne (MIN_AGREE hlasov, ziadny proti)
VOTE_WEIGHTS=lgbm:0.75,lgbm@H4:0.75,mtf:1.5,daily:1.5,cand2:0.25,forest:0.25
VOTE_Q=lgbm:0.7,lgbm@H4:0.7,mtf:0.4,daily:0.5,cand2:0.5,forest:0.7
VOTE_THRESHOLD=3.25                # obchod, ked vazeny sucet hlasov (hlas proti sa odpocita) >= 3.25
VOTE_VETO=mtf                      # MTF regresia nesmie hlasovat proti
PATTERN_MODELS=cand2               # patternovy model zo sviecok (hammer, marubozu, tweezer, kicker, morning star, ...)
```
Hlasujuci: modely z MODELS, `mtf` (MTF_MODE=vote), `daily` (DAILY_BIAS), `meta` (META_FILTER), patternove modely
(`eng` = engulfing v kontexte, `fibx` = Fibonacci, `cand2` = sviecky). VOTE_Q = podiel najsilnejsich nedavnych hodnot,
pri ktorych hlasujuci hlasuje. Denny a meta filter (DAILY_BIAS, META_SHORT_Q) platia aj pri vazenom hlasovani.
Test na 7 seedoch (naklad navyse 0,5 pip): PF min 1,20 -> 1,31, stratove mesiace v priemere 37,4 -> 34,1 zo 107,
prepad 3 490 -> 2 820, pipy v priemere rovnake, ziadny stratovy rok. Patternove modely (engulfing, Fibonacci, sviecky)
ako samostatne hlasy alebo filtre vacsinou pipy znizili; pomaha iba cand2 s malou vahou.
Po zmene treba novy `python main.py backtest` (iny odtlacok). Patternovy model predlzi trenovanie asi o 20 %.
Forest (kolo 6b, 7 seedov): stratove mesiace v priemere 34,1 -> 32,7, PF min 1,31 -> 1,34, prepad 2 820 -> 2 520, pipy +2 %;
plny backtest bota seed 0 / 4: PF 1,329 -> 1,346 / 1,312 -> 1,348, prepad -6 % / -10 %. Trenovanie o ~11 % dlhsie.
Bez forestu: `.env.odporucane_A`. Pozor: test na rokoch 2011-2016 (mimo obdobia ladenia) vysiel okolo nuly (PF ~1,0,
rok 2014 vo vsetkych variantoch -5 000 pip) – vyhoda bota zavisi od obdobia, zacni s malym lotom.

## Manualne prevzatie obchodu (napr. z mobilnej aplikacie MT5)
- V aplikacii: dlho podrz obchod -> Upravit -> zmaz Take Profit (prazdne / 0) -> uloz.
- Alebo na PC: zapis ticket obchodu do manual_tickets.txt v priecinku bota (jeden na riadok, # = komentar).
Bot taky obchod uz neriadi: nezatvori ho casovo, o 22:00 ani opacnym signalom, nepocita ho do MAX_POSITIONS
ani do dennej straty. SL ostava u brokera. Obchod zatvoris sam. Vypnutie: MANUAL_IF_NO_TP=false.

## Lot podla poradia obchodu (LOT_SCHEDULE)
LOT_SCHEDULE=0.01,0.01,0.02,0.02,0.02,0.01 = 3., 4. a 5. obchod rovnakym smerom sa otvori s lotom 0.02.
Backtest pri pevnom lote alebo LOT_SCHEDULE vypise aj odhad v EUR (pre symboly EURxxx) a mesacny stlpec eur
v reports/monthly_*.csv. Test 2016-2026 (6 pozicii): LOT=0.01 -> +2302 EUR, prepad 116 EUR;
LOT_SCHEDULE vyssie -> +3408 EUR, prepad 207 EUR, PF 1.35.

## Dlzka obchodu (EXIT_BARS)
HORIZON_BARS urcuje, na aky pohyb sa modely ucia. EXIT_BARS (0 = rovnako) urcuje, kedy sa obchod zatvori.
Na M15: modely na 16 sviecok (4 h) a vystup po 32 (8 h) dali v teste lepsi vysledok nez oboje 16 aj oboje 32.
S ROLLOVER_BLOCK su pri EXIT_BARS=32 vstupy mozne cca 03:00 az 14:45 servera.

## Pevny SL/TP (SL_PIPS, TP_PIPS)
Ak je SL_PIPS alebo TP_PIPS > 0, pouzije sa pevna vzdialenost v pipoch namiesto nasobku ATR (backtest aj live).
S pevnym lotom (LOT) sa riziko na obchod nemeni podla SL - pri 0.05 lote EURJPY je 1 pip cca 0.29 EUR.

## Rollover a spread (ROLLOVER_MODE, SPREAD_MODE=side)
Sviecky z MT5 su BID. Okolo polnoci servera sa spread rozsiri (EURJPY RoboForex: median 4-5 pip o 00:00) a bid
klesne (23:45 -> 00:00 v priemere o 5 pip), do 01:00 sa vrati. Na bid grafe to vyzera ako pohyb, ale nie je.
 - ROLLOVER_MODE=close (predvolene): vstup iba od 03:00 do LAST_ENTRY_HOUR:59, kazdy otvoreny obchod sa zatvori
   na open prvej sviecky od ROLLOVER_CLOSE_HOUR:00 (22:00). Nic nie je otvorene cez polnoc -> ani swap.
 - ROLLOVER_MODE=block: obchod sa vobec neotvori, ak by vstup, drzanie alebo casovy vystup padol do ROLLOVER_HOURS.
 - Test (M15, 2016-2026, EXIT_BARS=32): close = cca 20 obchodov mesacne, block = cca 13, PF podobne.
 - SPREAD_MODE=side: long plati spread vstupnej sviecky, short spread vystupnej sviecky; SL/TP shortu
   sa spustaju na ask (bid + spread sviecky). Spread vo sviecke byva jej minimum, realita je o nieco horsia.
 - Zatvorenie o 22:00 v live funguje iba ked bot bezi (rovnako ako casovy vystup).

## Povinny denny obchod (DAILY_TRADE=true)
Ak v dany den este nebol vstup, od DAILY_ENTRY_HOUR do 21:59 (cas servera) bot vstupi v smere priemeru modelov,
aj bez ich zhody a bez filtra volatility. Rovnaky horizont, SL/TP, 1 pozicia a limit spreadu.
Obchod nie je zaruceny: vypnuty bot, sviatok, siroky spread, stale otvorena pozicia, denny limit straty, chyba prikazu.
Vysledok silno zavisi od hodiny. Neladit ju podla najlepsieho backtestu.

## MTF regresia (MTF_MODE)
Pre kazdy timeframe, horizont (max. 24 h) a typ regresie je samostatny model. Pouziva iba uz uzavrete sviecky.
Vystup sa prevedie na P(rast) kalibraciou na poslednych 20 % treningoveho okna; model bez kladneho vztahu ma P=0.5.
Vysledna P je priemer. Dlzka obchodu ostava HORIZON_BARS (neurcuju ju horizonty regresie).
 - vote: regresia je treti hlas (pri MIN_AGREE=2 stacia 2 z 3, nikto nesmie byt proti)
 - confirm: obchod klasifikatorov iba ked ma regresia rovnaky smer
 - only: iba regresia
Povinny denny obchod pouziva smer klasifikatorov, v rezime only smer regresie.
M1: broker casto nema dlhu historiu. TF sa zapoji az ked ma MTF_MIN_TRAIN_ROWS treningovych riadkov, takze
v roznych obdobiach backtestu moze hlasovat ina sada TF. Skontroluj "pokrytie" v reporte.
MTF_MAX_BARS obmedzuje pocet sviecok na TF (1 500 000 M1 je asi 4 roky) kvoli pamati.

### Co ukazal test MTF (verejne data, H1, TF M5+M15+M30+H1, ridge, spread 0.3; M5 iba od 2022; M1 netestovany)
2015-2021: off +2812 pip, PF 1.25 | vote +3386, PF 1.19 | confirm +2404, PF 1.24 | only +1232, PF 1.04
2022-2026: off +2064 pip, PF 1.24 | vote +4256, PF 1.27 | confirm +1818, PF 1.22 | only +2404, PF 1.07
AUC regresie: 1 h okolo 0.53, 4 az 12 h okolo 0.51, 24 h 0.48-0.50 (nahoda). lgbm_reg vykonnostne netestovany.

## Viac obchodov naraz (MAX_POSITIONS)
Pri k otvorenych obchodoch rovnakym smerom treba pre dalsi signal s SIGNAL_Q (a MTF_Q) x PYRAMID_Q_FACTOR^k.
Opacny smer sa neotvara (pozri REVERSE_ON_OPPOSITE). Max. 1 novy obchod na sviecku. Kazdy ma vlastne SL/TP a casovy vystup.
Rozhoduje relativna sila signalu v danej sviecke, nie porovnanie s predoslym vstupom.
Vyzaduje hedging ucet (na netting ucte plati limit 1). Povinny denny obchod sa nepridava k otvorenym.
RISK_PER_TRADE plati PRE KAZDY obchod. MAX_DAILY_LOSS pred novym vstupom rata uzavrete obchody dna a
otvorenu stratu bota; nezatvara pozicie a nezarucuje maximalnu stratu. Backtest tento limit nesimuluje.
V rezime LIVE_ORDERS=false sa pozicie neotvaraju, preto sa pridavanie obchodov neprejavi.

Namerane na verejnych H1 datach (spread 0.3, faktor 0.6 zvoleny vopred). Pipy su SUCET vsetkych pozicii,
prepad zahrna aj otvorene pozicie. Format: obchody / pipy / PF / max. prepad v pipoch.

| MTF | obdobie | limit 1 | limit 5 |
|---|---|---|---|
| off | 2015-2021 | 706 / 2812 / 1.25 / 733 | 1216 / 5124 / 1.26 / 1305 |
| off | 2022-2026 | 366 / 2064 / 1.24 / 1048 | 723 / 7403 / 1.49 / 1265 |
| vote | 2015-2021 | 1079 / 3386 / 1.19 / 723 | 1883 / 5577 / 1.17 / 1819 |
| vote | 2022-2026 | 688 / 4256 / 1.27 / 1136 | 1262 / 8956 / 1.31 / 1636 |

Obdobie 2022-2026 bolo pri vyvoji pozerane opakovane, preto nie je nezavislym testom.

## Otocenie smeru (REVERSE_ON_OPPOSITE=true)
Opacny signal (sila ako pre 1. obchod) otvori novy obchod a na zaciatku DALSEJ sviecky sa zavru vsetky
povodne. Jednu sviecku su otvorene oba smery, pri plnom limite teda MAX_POSITIONS + 1 pozicii.
Plati aj ked novy obchod medzitym skonci na SL/TP. Ak sa novy obchod neotvori (spread, filter volatility,
denny limit straty, nulovy objem, zlyhany prikaz), povodne ostavaju. Povinny denny obchod neotaca.
Iba hedging ucet. V rezime LIVE_ORDERS=false sa neprejavi.

## Brana pre realny ucet
Min. 150 obchodov, PF 1.15, t 2.0, 55 % ziskovych mesiacov (z mesiacov s obchodom),
PF 1.05 za 12 mesiacov, PF 1.10 bez rollover obchodov.
Realny ucet vyzaduje: LIVE_ORDERS=true, ALLOW_REAL_ACCOUNT=true, presiel report z MT5 dat s rovnakym
nastavenim, nie starsi ako 40 dni (spusti 'python main.py all' kazdy mesiac).
Demo ucet branu nevyzaduje.
Brana zahrna cele testovacie obdobie, teda aj roky, na ktorych bola strategia vyberana.
Pozeraj aj blok "IBA OD 2022-01-01". Ladenie nastaveni, kym brana prejde, jej vyznam rusi.

## Live
- vstup na zaciatku novej sviecky (max. MAX_ENTRY_DELAY_SEC po otvoreni), pocet pozicii podla MAX_POSITIONS
- SL/TP su ulozene u brokera; casovy vystup po HORIZON_BARS svieckach funguje iba ked bot bezi
- po starte sa trenuju modely (rychlost zavisi od PC), preto moze prvu sviecku preskocit
- SL/TP sa meraju od bid ceny ako v backteste
- denny limit straty rata uzavrete obchody dna tohto bota a otvorenu stratu jeho pozicii

## Timeframy
Odskusane su iba H1 a M15. Ine pouzivaju predvolbu H1 bez akehokolvek overenia.
D1 pri predvolenych nastaveniach nema dost treningovych dat (treba MIN_TRAIN_ROWS a TRAIN_YEARS upravit).

## Co je overene
Logika bola testovana na falosnom (simulovanom) MT5, NIE na skutocnom terminali.
Prilozene vysledky (example_results) su z verejnych dat, nie od tvojho brokera.
