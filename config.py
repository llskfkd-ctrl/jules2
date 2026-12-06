"""Konfiguracia. Vsetko sa da nastavit v subore .env v priecinku projektu."""
import hashlib, json, os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = Path(os.getenv("ENV_FILE", BASE_DIR / ".env"))

try:
    from dotenv import load_dotenv
    if ENV_FILE.exists():
        load_dotenv(ENV_FILE, override=True)   # .env ma prednost pred premennymi vo Windows
    else:
        print(f"[UPOZORNENIE] Subor {ENV_FILE} neexistuje - pouzivaju sa predvolene hodnoty.")
except ImportError:
    print("[UPOZORNENIE] Chyba balik python-dotenv (pip install python-dotenv) - .env sa nenacita.")

DAILY_LAST_HOUR = 21     # povinny obchod sa nevynucuje tesne pred rolloverom
TF_SECONDS = {"M1": 60, "M5": 300, "M15": 900, "M30": 1800, "H1": 3600, "H4": 14400, "D1": 86400}

# Predvolby strategie podla timeframe. TESTOVANE boli iba H1 a M15 (na verejnych datach, nie od tvojho brokera).
PRESETS = {
    "H1":  dict(HORIZON_BARS=12, MODELS="logit,forest", MIN_AGREE=2, SIGNAL_Q=0.20, SL_ATR=2.0, TP_ATR=3.0),
    "M15": dict(HORIZON_BARS=16, MODELS="lgbm,mlp",     MIN_AGREE=2, SIGNAL_Q=0.10, SL_ATR=4.0, TP_ATR=0.0),
}


def _s(name, default):
    v = os.getenv(name, "")
    return v.strip() if v and v.strip() else str(default)


def _f(name, default): return float(_s(name, default))
def _i(name, default): return int(float(_s(name, default)))
def _b(name, default): return _s(name, default).lower() in ("1", "true", "yes", "ano")


def _kv(name):
    """'lgbm:0.75,mtf:1.5' -> {'lgbm': 0.75, 'mtf': 1.5}"""
    out = {}
    for part in _s(name, "").split(","):
        if part.strip():
            k, v = part.rsplit(":", 1)
            out[k.strip()] = float(v)
    return out


def model_base(name):
    """'lgbm@H4' -> 'lgbm'"""
    return name.split("@")[0]


def model_tf(name):
    """'lgbm@H4' -> 'H4'; 'lgbm' -> None (zakladny TF)"""
    return name.split("@")[1].upper() if "@" in name else None


class Config:
    def __init__(self):
        # --- MT5 pripojenie ---
        self.MT5_LOGIN = _i("MT5_LOGIN", 0)
        self.MT5_PASSWORD = os.getenv("MT5_PASSWORD", "")
        self.MT5_SERVER = os.getenv("MT5_SERVER", "")
        self.MT5_TERMINAL_PATH = os.getenv("MT5_TERMINAL_PATH") or None
        # --- trh ---
        self.SYMBOL = _s("SYMBOL", "EURJPY")
        self.TIMEFRAME = _s("TIMEFRAME", "H1").upper()
        if self.TIMEFRAME not in TF_SECONDS:
            raise ValueError(f"Neznamy TIMEFRAME={self.TIMEFRAME}; povolene: {list(TF_SECONDS)}")
        self.HISTORY_YEARS = _i("HISTORY_YEARS", 0) or 20
        # --- strategia ---
        p = PRESETS.get(self.TIMEFRAME)
        self.TESTED_PRESET = p is not None
        p = p or PRESETS["H1"]
        self.HORIZON_BARS = _i("HORIZON_BARS", p["HORIZON_BARS"])   # na aky pohyb sa modely ucia
        # po kolkych svieckach sa obchod zatvori casovym vystupom (0 = HORIZON_BARS)
        self.EXIT_BARS = _i("EXIT_BARS", 0)
        # co sa modely ucia: move  = smer ceny o HORIZON_BARS sviecok
        #                    trade = ktory obchod (long/short) by dopadol lepsie podla pravidiel bota
        #                            (SL/TP, EXIT_BARS, rollover, spread) - tzv. triple-barrier
        self.LABEL_MODE = _s("LABEL_MODE", "move").lower()
        self.MODELS = [m.strip() for m in _s("MODELS", p["MODELS"]).split(",") if m.strip()]
        self.MIN_AGREE = _i("MIN_AGREE", p["MIN_AGREE"])
        self.SIGNAL_Q = _f("SIGNAL_Q", p["SIGNAL_Q"])
        self.SL_ATR = _f("SL_ATR", p["SL_ATR"])
        self.TP_ATR = _f("TP_ATR", p["TP_ATR"])          # 0 = bez TP
        # pevny SL/TP v pipoch; ak je > 0, ma prednost pred SL_ATR / TP_ATR (0 = pouzi ATR)
        self.SL_PIPS = _f("SL_PIPS", 0.0)
        # SL aspon SL_MIN_ATR x ATR (pri vysokej volatilite sa SL_PIPS rozsiri), 0 = vypnute
        self.SL_MIN_ATR = _f("SL_MIN_ATR", 0.0)
        # filter dlhodobeho trendu: neotvarat obchod proti dennemu trendu (EMA z dennych uzaverov),
        # ked je silny (|z| > TREND_FILTER_Z). TREND_FILTER_EMA_D1=0 = vypnute
        self.TREND_FILTER_EMA_D1 = _i("TREND_FILTER_EMA_D1", 0)
        self.TREND_FILTER_Z = _f("TREND_FILTER_Z", 1.5)
        self.TP_PIPS = _f("TP_PIPS", 0.0)
        # --- walk-forward ---
        self.TRAIN_YEARS = _i("TRAIN_YEARS", 5)
        self.RETRAIN_MONTHS = _i("RETRAIN_MONTHS", 1)
        self.SIGNAL_WINDOW_HOURS = _f("SIGNAL_WINDOW_HOURS", 1500)
        self.N_FEATURES = _i("N_FEATURES", 20)
        self.MAX_TRAIN_ROWS = _i("MAX_TRAIN_ROWS", 45000)
        self.MIN_TRAIN_ROWS = _i("MIN_TRAIN_ROWS", 5000)
        # --- dalsie skupiny indikatorov zakladneho TF (prazdne = povodnych 53): dow_onehot, day
        self.FEATURES_EXTRA = [x.strip().lower() for x in _s("FEATURES_EXTRA", "").split(",") if x.strip()]
        # MODEL_SEEDS: kolko modelov s roznym seedom sa priemeruje (lgbm/forest/mlp); 1 = povodne, 3-5 = stabilnejsie
        # MODEL_SEED: posun seedov (0 = povodne). Kontrola robustnosti: rovnake nastavenie s MODEL_SEED=1,2,3
        #   by malo dat podobny vysledok - ak nie, rozdiel medzi nastaveniami .env je iba nahoda
        self.MODEL_SEEDS = _i("MODEL_SEEDS", 1)
        self.MODEL_SEED = _i("MODEL_SEED", 0)
        # --- filtre nad signalom (bias.py), predvolene vypnute ---
        # META_FILTER: long/short modely ucene na vysledku obchodu podla pravidiel bota (SL/TP/vystupy)
        self.META_FILTER = _b("META_FILTER", False)
        self.META_LONG_Q = _f("META_LONG_Q", 0.5)       # long iba ak je long model v hornom podiele (0.5 = nad medianom)
        self.META_SHORT_Q = _f("META_SHORT_Q", 0.3)     # short iba ak je short model v hornych 30 %
        self.META_TRAIN_YEARS = _i("META_TRAIN_YEARS", 5)
        # DAILY_BIAS: denne modely smeru dna z predoslych dni/tyzdnov/mesiacov/stvrtrokov/rokov, napr. d1,w,m,q,y
        self.DAILY_BIAS = [x.strip().lower() for x in _s("DAILY_BIAS", "").split(",") if x.strip()]
        self.DAILY_BIAS_TRAIN_YEARS = _i("DAILY_BIAS_TRAIN_YEARS", 5)
        # PATTERN_MODELS: patternove modely (patterns.py), kazda skupina = dva lgbm (long/short) ucene na tom, ci obchod
        #   podla pravidiel bota skonci v zisku; iba z patternovych indikatorov. Skupiny: eng, fibx, cand2, engulf. Hlasuju iba
        #   pri VOTE_MODE=weighted (vaha vo VOTE_WEIGHTS), napr. PATTERN_MODELS=cand2
        self.PATTERN_MODELS = [x.strip().lower() for x in _s("PATTERN_MODELS", "").split(",") if x.strip()]
        # --- vazene hlasovanie (kolo 6) ---
        #   count    = povodne: aspon MIN_AGREE hlasov rovnakym smerom a ziadny proti
        #   weighted = sucet vah hlasujucich v smere obchodu >= VOTE_THRESHOLD (hlas proti odpocita svoju vahu);
        #              hlasujuci z VOTE_VETO nesmu hlasovat proti
        # Hlasujuci: modely z MODELS, mtf (regresia), daily (denny model z DAILY_BIAS), meta (META long/short modely),
        #   patternove modely z PATTERN_MODELS. VOTE_Q = podiel najsilnejsich nedavnych hodnot, pri ktorych hlasuje
        #   (predvolene SIGNAL_Q pre modely, MTF_Q pre mtf, 1 pre daily = vzdy podla znamienka, 0.5 pre meta/patterny)
        self.VOTE_MODE = _s("VOTE_MODE", "count").lower()
        self.VOTE_WEIGHTS = _kv("VOTE_WEIGHTS")
        self.VOTE_Q = _kv("VOTE_Q")
        self.VOTE_THRESHOLD = _f("VOTE_THRESHOLD", 2.0)
        self.VOTE_VETO = [x.strip() for x in _s("VOTE_VETO", "").split(",") if x.strip()]
        # --- volitelny filter trenovacich riadkov (0 = vypnute, ziadna zmena oproti povodnemu spravaniu) ---
        # LABEL_MIN_ATR: neucit sa z pohybov mensich nez k x ATR (sum okolo nuly), napr. 0.3
        self.LABEL_MIN_ATR = _f("LABEL_MIN_ATR", 0.0)
        # TRAIN_VOL_MIN_PCT: ucit sa iba na svieckach s percentilom ATR aspon tolko (napr. = VOL_MIN_PCT)
        self.TRAIN_VOL_MIN_PCT = _f("TRAIN_VOL_MIN_PCT", 0.0)
        # --- filter volatility (percentil ATR14 voci vlastnej nedavnej historii, 0..1) ---
        self.VOL_MIN_PCT = _f("VOL_MIN_PCT", 0.5)
        self.VOL_MAX_PCT = _f("VOL_MAX_PCT", 1.0)
        self.VOL_WINDOW_HOURS = _f("VOL_WINDOW_HOURS", 1500)
        # --- povinny denny obchod: ak dnes este nebol vstup, od DAILY_ENTRY_HOUR (cas servera) do 21:59
        #     sa vstupi v smere priemeru modelov (aj bez zhody a bez filtra volatility). Spread limit plati.
        self.DAILY_TRADE = _b("DAILY_TRADE", False)
        self.DAILY_ENTRY_HOUR = _i("DAILY_ENTRY_HOUR", 10)
        # --- regresne modely na viacerych timeframoch (mtf.py) ---
        #   off     = vypnute
        #   vote    = regresny subor je dalsi hlasujuci k MIN_AGREE klasifikatorom
        #   confirm = obchod klasifikatorov len ak regresia ukazuje rovnaky smer
        #   only    = obchoduje sa iba podla regresie
        self.MTF_MODE = _s("MTF_MODE", "off").lower()
        self.MTF_TIMEFRAMES = [t.strip().upper() for t in _s("MTF_TIMEFRAMES", "M1,M5,M15,M30,H1").split(",") if t.strip()]
        self.REG_MODELS = [m.strip() for m in _s("REG_MODELS", "ridge").split(",") if m.strip()]
        self.REG_HORIZONS_HOURS = [float(x) for x in _s("REG_HORIZONS_HOURS", "1,4,12,24").split(",")]
        self.RIDGE_ALPHA = _f("RIDGE_ALPHA", 100)
        self.LGBM_REG_TREES = _i("LGBM_REG_TREES", 150)
        self.MTF_Q = _f("MTF_Q", 0.3)                    # podiel najsilnejsich odhadov, pri ktorych regresia hlasuje
        self.MTF_MIN_EDGE = _f("MTF_MIN_EDGE", 0.0)      # navyse min. |P - 0.5|, napr. 0.01
        self.MTF_MIN_TRAIN_ROWS = _i("MTF_MIN_TRAIN_ROWS", 5000)
        self.MTF_MAX_BARS = _i("MTF_MAX_BARS", 1500000)  # strop sviecok na jeden TF (pamat); 0 = bez stropu
        # --- viac obchodov naraz ---
        # Dalsi obchod ROVNAKYM smerom potrebuje silnejsi signal: pri k uz otvorenych obchodoch sa
        # SIGNAL_Q (aj MTF_Q) vynasobi PYRAMID_Q_FACTOR^k. Opacny smer sa pri otvorenej pozicii neotvara.
        self.MAX_POSITIONS = _i("MAX_POSITIONS", 1)
        self.PYRAMID_Q_FACTOR = _f("PYRAMID_Q_FACTOR", 0.6)
        # vlastny rozvrh prisnosti pre 1., 2., ... obchod rovnakym smerom (nasobi SIGNAL_Q aj MTF_Q), napr.
        # "1,0.6,0.36,1,0.6" = 4. obchod ma opat prisnost prveho; prazdne = PYRAMID_Q_FACTOR**k (vnorene urovne)
        sched = _s("PYRAMID_Q_SCHEDULE", "").strip()
        self.PYRAMID_Q_SCHEDULE = [float(x) for x in sched.split(",") if x.strip()] if sched else []
        # true: opacny signal otvori obchod a na dalsej sviecke zavrie povodne (iba hedging ucet)
        self.REVERSE_ON_OPPOSITE = _b("REVERSE_ON_OPPOSITE", False)
        # opacny signal (rovnake pravidla ako vstup) zavrie otvorene obchody na open dalsej sviecky;
        # ak su splnene podmienky vstupu, hned sa otvori obchod novym smerom (netreba hedging ucet)
        self.CLOSE_ON_OPPOSITE = _b("CLOSE_ON_OPPOSITE", False)
        # --- naklady (v pipoch) ---
        self.SPREAD_PIPS = _f("SPREAD_PIPS", 0.3)
        # side  = spread zo sviecky tam, kde ho naozaj platis: long pri vstupe, short pri vystupe;
        #         SL/TP shortu sa spustaju na ASK (bid + spread sviecky), ako u brokera
        # mt5   = vacsie z SPREAD_PIPS a spreadu vstupnej sviecky (stary rezim)
        # fixed = vzdy SPREAD_PIPS (stary rezim, pri M15/H1 cez polnoc vyrazne optimisticky)
        self.SPREAD_MODE = _s("SPREAD_MODE", "side").lower()
        self.SLIPPAGE_PIPS = _f("SLIPPAGE_PIPS", 0.0)
        self.SWAP_LONG_PIPS = _f("SWAP_LONG_PIPS", 0.0)         # za noc, zaporne = platis
        self.SWAP_SHORT_PIPS = _f("SWAP_SHORT_PIPS", 0.0)
        self.MAX_SPREAD_PIPS = _f("MAX_SPREAD_PIPS", 1.0)       # live: nevstupit pri sirsom spreade; 0 = vypnute
        # --- iba DIAGNOSTIKA (nefiltruje): hodiny SERVERA okolo rolloveru; plati pre server = New York + 7 h
        self.ROLLOVER_HOURS = tuple(int(x) for x in _s("ROLLOVER_HOURS", "23,0,1,2").split(","))
        # true = neotvarat obchod, ktory by bol otvoreny v niektorej z ROLLOVER_HOURS (vstup, drzanie aj
        # casovy vystup). Okolo polnoci servera je bid cena skreslena sirokym spreadom (EURJPY: bid o 00:00
        # v priemere o ~5 pip nizsie, do 01:00 sa vrati) - backtest by z toho mal falosny zisk.
        self.ROLLOVER_BLOCK = _b("ROLLOVER_BLOCK", True)      # stary kluc: false = ROLLOVER_MODE off
        # Ochrana pred rolloverom:
        #   close = obchody sa zatvoria na open prvej sviecky od ROLLOVER_CLOSE_HOUR (alebo v ROLLOVER_HOURS);
        #           vstup iba do LAST_ENTRY_HOUR:59 a nie v tychto hodinach (odporucane, viac obchodov)
        #   block = obchod sa neotvori, ak by bol otvoreny v niektorej z ROLLOVER_HOURS
        #   off   = bez ochrany (backtest bude mat falosny zisk okolo polnoci)
        self.ROLLOVER_MODE = _s("ROLLOVER_MODE", "close" if self.ROLLOVER_BLOCK else "off").lower()
        self.ROLLOVER_CLOSE_HOUR = _i("ROLLOVER_CLOSE_HOUR", 22)
        self.LAST_ENTRY_HOUR = _i("LAST_ENTRY_HOUR", 20)
        # neotvarat nove obchody v poslednych N pracovnych dnoch (Po-Pi) mesiaca podla casu servera; 0 = vypnute.
        # Obchody bota vstupene v poslednych 5 dnoch mesiaca boli stratove v 9 z 10 rokov (presuny kapitalu
        # na konci mesiaca, "month-end rebalancing"). Otvorene obchody sa riadia beznymi pravidlami.
        self.SKIP_MONTH_END_DAYS = _i("SKIP_MONTH_END_DAYS", 0)
        # --- brana pred realnym uctom ---
        self.GATE_MIN_TRADES = _i("GATE_MIN_TRADES", 150)
        self.GATE_MIN_PF = _f("GATE_MIN_PF", 1.15)
        self.GATE_MIN_T = _f("GATE_MIN_T", 2.0)
        self.GATE_MIN_POSITIVE_MONTHS = _f("GATE_MIN_POSITIVE_MONTHS", 0.55)
        self.GATE_MIN_PF_LAST12 = _f("GATE_MIN_PF_LAST12", 1.05)
        self.GATE_MIN_PF_NO_ROLLOVER = _f("GATE_MIN_PF_NO_ROLLOVER", 1.10)
        self.GATE_MAX_REPORT_AGE_DAYS = _i("GATE_MAX_REPORT_AGE_DAYS", 40)
        # obdobie, ktore NEBOLO pouzite pri vybere modelov H1/M15 (report ho vypise samostatne)
        self.REPORT_SINCE = _s("REPORT_SINCE", "2022-01-01")
        # --- live ---
        self.LIVE_ORDERS = _b("LIVE_ORDERS", False)             # false = iba vypisuje signaly
        self.ALLOW_REAL_ACCOUNT = _b("ALLOW_REAL_ACCOUNT", False)
        self.LOT = _f("LOT", 0.0)                                # 0 = pocitat z RISK_PER_TRADE
        # lot pre 1., 2., ... obchod rovnakym smerom (pocet = MAX_POSITIONS), napr. 0.01,0.01,0.02,0.02,0.02,0.01;
        # ak je zadane, ma prednost pred LOT
        ls = _s("LOT_SCHEDULE", "").strip()
        self.LOT_SCHEDULE = [float(x) for x in ls.split(",") if x.strip()] if ls else []
        # velkost podla istoty modelov: obchod, ktoreho sucet istoty (percentily modelov v smere obchodu) je v
        # dolnom CONF_LOW_Q podiele nedavnych signalov, ma lot x CONF_LOW_LOT. 1 = vypnute (napr. 0.5)
        # Pozor: lot sa zaokruhli nadol na krok brokera; 0.01 x 0.5 = 0 -> obchod sa neotvori (zvys LOT_SCHEDULE)
        self.CONF_LOW_LOT = _f("CONF_LOW_LOT", 1.0)
        self.CONF_LOW_Q = _f("CONF_LOW_Q", 1 / 3)
        # modely, ktorych istota sa scituje vo velkosti lotu (prazdne = vsetky MODELS). Napr. forest ma iba hlasovat:
        # MODELS=lgbm,lgbm@H4,forest a CONF_MODELS=lgbm,lgbm@H4
        self.CONF_MODELS = [m.strip() for m in _s("CONF_MODELS", "").split(",") if m.strip()]
        self.RISK_PER_TRADE = _f("RISK_PER_TRADE", 0.005)
        self.MAX_DAILY_LOSS = _f("MAX_DAILY_LOSS", 0.02)
        self.MAGIC_NUMBER = _i("MAGIC_NUMBER", 28112026)
        # manualne prevzatie obchodu (bot ho prestane riadit: casovy vystup, 22:00, opacny signal, pocitanie pozicii):
        #  - MANUAL_IF_NO_TP=true: obchod, ktoremu v aplikacii zmazes TP (TP = 0)
        #  - ticket obchodu zapisany v subore MANUAL_TICKETS_FILE (jeden na riadok)
        self.MANUAL_IF_NO_TP = _b("MANUAL_IF_NO_TP", True)
        self.MANUAL_TICKETS_FILE = BASE_DIR / _s("MANUAL_TICKETS_FILE", "manual_tickets.txt")
        self.DEVIATION_POINTS = _i("DEVIATION_POINTS", 20)
        self.MAX_ENTRY_DELAY_SEC = _i("MAX_ENTRY_DELAY_SEC", min(180, TF_SECONDS[self.TIMEFRAME] // 5))
        self.POLL_SEC = _i("POLL_SEC", 5)
        # --- cesty ---
        self.DATA_DIR, self.REPORT_DIR = BASE_DIR / "data", BASE_DIR / "reports"
        self.LOG_FILE = BASE_DIR / "trader.log"
        for d in (self.DATA_DIR, self.REPORT_DIR):
            d.mkdir(parents=True, exist_ok=True)
        self._check()

    def _check(self):
        bad = [m for m in self.MODELS if model_base(m) not in ("logit", "lgbm", "forest", "mlp")
               or (model_tf(m) is not None and model_tf(m) not in TF_SECONDS)]
        if bad or not self.MODELS:
            raise ValueError(f"MODELS: povolene su logit,lgbm,forest,mlp, volitelne s @TF, napr. lgbm@H4 "
                             f"(dostal som {self.MODELS})")
        if len(set(self.MODELS)) != len(self.MODELS):
            raise ValueError("MODELS: kazdy model moze byt uvedeny iba raz")
        voters = len(self.MODELS) + (1 if self.MTF_MODE == "vote" else 0)   # v rezime vote hlasuje aj regresia
        if self.VOTE_MODE != "weighted" and not 1 <= self.MIN_AGREE <= voters:
            raise ValueError(f"MIN_AGREE musi byt od 1 po pocet hlasujucich ({voters})")
        if not (0 <= self.VOL_MIN_PCT < self.VOL_MAX_PCT <= 1):
            raise ValueError("Musi platit 0 <= VOL_MIN_PCT < VOL_MAX_PCT <= 1")
        if self.DAILY_TRADE and (self.TIMEFRAME == "D1" or not 0 <= self.DAILY_ENTRY_HOUR <= DAILY_LAST_HOUR):
            raise ValueError("DAILY_TRADE: iba pre intradenne TIMEFRAME a DAILY_ENTRY_HOUR 0 az 21")
        if self.MTF_MODE not in ("off", "vote", "confirm", "only"):
            raise ValueError("MTF_MODE je off, vote, confirm alebo only")
        if self.MTF_MODE != "off":
            if not self.MTF_TIMEFRAMES or any(t not in TF_SECONDS for t in self.MTF_TIMEFRAMES):
                raise ValueError(f"MTF_TIMEFRAMES: povolene su {list(TF_SECONDS)}")
            if not self.REG_MODELS or any(m not in ("ridge", "lgbm_reg") for m in self.REG_MODELS):
                raise ValueError("REG_MODELS: povolene su ridge, lgbm_reg")
            if not self.REG_HORIZONS_HOURS or any(not 0 < h <= 24 for h in self.REG_HORIZONS_HOURS):
                raise ValueError("REG_HORIZONS_HOURS: hodnoty od 0 do 24 hodin")
            if any(h * 3600 < self.tf_seconds for h in self.REG_HORIZONS_HOURS):
                raise ValueError("REG_HORIZONS_HOURS: horizont nesmie byt kratsi ako jedna sviecka TIMEFRAME")
            if not 0 < self.MTF_Q <= 1:
                raise ValueError("MTF_Q musi byt v (0, 1]")
        if not 1 <= self.MAX_POSITIONS <= 10:
            raise ValueError("MAX_POSITIONS musi byt 1 az 10")
        if self.LOT_SCHEDULE and (len(self.LOT_SCHEDULE) != self.MAX_POSITIONS
                                  or not all(x > 0 for x in self.LOT_SCHEDULE)):
            raise ValueError("LOT_SCHEDULE: presne MAX_POSITIONS kladnych cisel (lot pre 1., 2., ... obchod)")
        if self.PYRAMID_Q_SCHEDULE and (len(self.PYRAMID_Q_SCHEDULE) != self.MAX_POSITIONS
                                        or not all(0 < x <= 1 for x in self.PYRAMID_Q_SCHEDULE)):
            raise ValueError("PYRAMID_Q_SCHEDULE: presne MAX_POSITIONS cisel v rozsahu (0, 1]")
        if not 0 < self.PYRAMID_Q_FACTOR <= 1 or (self.MAX_POSITIONS > 1 and self.PYRAMID_Q_FACTOR == 1):
            raise ValueError("PYRAMID_Q_FACTOR musi byt viac ako 0 a menej ako 1 (dalsi obchod = prisnejsi signal)")
        if self.SPREAD_MODE not in ("side", "fixed", "mt5"):
            raise ValueError("SPREAD_MODE je side, fixed alebo mt5")
        if self.LABEL_MODE not in ("move", "trade"):
            raise ValueError("LABEL_MODE je move alebo trade")
        if self.EXIT_BARS < 0:
            raise ValueError("EXIT_BARS musi byt 0 (= HORIZON_BARS) alebo kladne")
        if self.ROLLOVER_MODE not in ("close", "block", "off"):
            raise ValueError("ROLLOVER_MODE je close, block alebo off")
        if self.ROLLOVER_MODE == "close" and not 0 <= self.LAST_ENTRY_HOUR < self.ROLLOVER_CLOSE_HOUR <= 23:
            raise ValueError("ROLLOVER_MODE=close: musi platit 0 <= LAST_ENTRY_HOUR < ROLLOVER_CLOSE_HOUR <= 23")
        if self.ROLLOVER_MODE == "block" and self.exit_bars * self.tf_seconds > (24 - len(self.ROLLOVER_HOURS)) * 3600:
            raise ValueError("ROLLOVER_MODE=block: obchod s dlzkou EXIT_BARS/HORIZON_BARS sa nezmesti medzi rollovery")
        if any(x not in ("eng", "fibx", "cand2", "engulf") for x in self.PATTERN_MODELS):
            raise ValueError("PATTERN_MODELS: povolene su eng, fibx, cand2, engulf")
        if self.VOTE_MODE not in ("count", "weighted"):
            raise ValueError("VOTE_MODE je count alebo weighted")
        if self.VOTE_MODE == "weighted":
            known = set(self.voters_available)
            bad = [k for k in list(self.VOTE_WEIGHTS) + list(self.VOTE_Q) + self.VOTE_VETO if k not in known]
            if bad:
                raise ValueError(f"VOTE_WEIGHTS/VOTE_Q/VOTE_VETO: neznamy hlasujuci {bad}; dostupni su {sorted(known)}")
            if not self.VOTE_WEIGHTS or any(w < 0 for w in self.VOTE_WEIGHTS.values()) or self.VOTE_THRESHOLD <= 0:
                raise ValueError("VOTE_WEIGHTS: aspon jeden hlasujuci s kladnou vahou; VOTE_THRESHOLD > 0")
            if any(not 0 < q <= 1 for q in self.VOTE_Q.values()):
                raise ValueError("VOTE_Q: hodnoty v (0, 1]")
            if self.MTF_MODE not in ("off", "vote"):
                raise ValueError("VOTE_MODE=weighted: MTF_MODE musi byt off alebo vote")
            if self.VOTE_THRESHOLD > sum(self.VOTE_WEIGHTS.values()) + 1e-9:
                raise ValueError("VOTE_THRESHOLD je vacsi nez sucet vah - ziadny obchod by sa neotvoril")
        if any(x not in ("d1", "w", "m", "q", "y") for x in self.DAILY_BIAS):
            raise ValueError("DAILY_BIAS: povolene su d1, w, m, q, y")
        if not (0 < self.META_LONG_Q <= 1 and 0 < self.META_SHORT_Q <= 1):
            raise ValueError("META_LONG_Q / META_SHORT_Q musia byt v (0, 1]")
        if not (0 <= self.CONF_LOW_LOT <= 1 and 0 < self.CONF_LOW_Q < 1):
            raise ValueError("CONF_LOW_LOT musi byt 0..1 a CONF_LOW_Q v (0, 1)")
        if not set(self.CONF_MODELS) <= set(self.MODELS):
            raise ValueError(f"CONF_MODELS musia byt z MODELS: {self.CONF_MODELS}")
        if not 0 <= self.SKIP_MONTH_END_DAYS <= 15:
            raise ValueError("SKIP_MONTH_END_DAYS: 0 az 15")
        if any(x not in ("dow_onehot", "day") for x in self.FEATURES_EXTRA):
            raise ValueError("FEATURES_EXTRA: povolene su dow_onehot, day")
        if not 1 <= self.MODEL_SEEDS <= 20 or self.MODEL_SEED < 0:
            raise ValueError("MODEL_SEEDS musi byt 1 az 20 a MODEL_SEED >= 0")
        if self.LABEL_MIN_ATR < 0 or not 0 <= self.TRAIN_VOL_MIN_PCT < 1:
            raise ValueError("LABEL_MIN_ATR musi byt >= 0 a TRAIN_VOL_MIN_PCT v [0, 1)")
        if min(self.SL_ATR, self.TP_ATR, self.SL_PIPS, self.TP_PIPS, self.SL_MIN_ATR) < 0:
            raise ValueError("SL_ATR, TP_ATR, SL_PIPS, TP_PIPS a SL_MIN_ATR nesmu byt zaporne")
        if self.TREND_FILTER_EMA_D1 < 0 or self.TREND_FILTER_Z <= 0:
            raise ValueError("TREND_FILTER_EMA_D1 musi byt >= 0 a TREND_FILTER_Z > 0")
        if self.N_FEATURES < 0:
            raise ValueError("N_FEATURES musi byt 0 (vsetky indikatory) alebo kladne")
        if self.HORIZON_BARS < 1 or self.RETRAIN_MONTHS < 1 or not 0 < self.SIGNAL_Q < 1:
            raise ValueError("Skontroluj HORIZON_BARS, RETRAIN_MONTHS, SIGNAL_Q")

    def sl_dist(self, atr, pip):
        """Vzdialenost SL v cene (0 = bez SL). SL_PIPS ma prednost pred SL_ATR."""
        d = self.SL_PIPS * pip if self.SL_PIPS else self.SL_ATR * atr
        if d and self.SL_MIN_ATR and atr == atr:
            d = max(d, self.SL_MIN_ATR * atr)
        return d

    def tp_dist(self, atr, pip):
        """Vzdialenost TP v cene (0 = bez TP). TP_PIPS ma prednost pred TP_ATR."""
        return self.TP_PIPS * pip if self.TP_PIPS else self.TP_ATR * atr

    def sltp_text(self):
        sl = f"{self.SL_PIPS:g} pip" if self.SL_PIPS else f"{self.SL_ATR:g} ATR"
        if self.SL_MIN_ATR:
            sl += f" (min {self.SL_MIN_ATR:g} ATR)"
        tp = f"{self.TP_PIPS:g} pip" if self.TP_PIPS else (f"{self.TP_ATR:g} ATR" if self.TP_ATR else "-")
        return f"SL {sl}, TP {tp}"

    @property
    def voters_available(self):
        """Mena hlasujucich pre VOTE_MODE=weighted (podla zapnutych modelov)."""
        v = list(self.MODELS)
        if self.MTF_MODE != "off":
            v.append("mtf")
        if self.DAILY_BIAS:
            v.append("daily")
        if self.META_FILTER:
            v.append("meta")
        return v + list(self.PATTERN_MODELS)

    @property
    def model_timeframes(self):
        """Timeframy, na ktorych indikatoroch sa ucia klasifikatory typu lgbm@H4 (okrem zakladneho TF)."""
        return sorted({model_tf(m) for m in self.MODELS if model_tf(m) and model_tf(m) != self.TIMEFRAME})

    @property
    def data_timeframes(self):
        """Vsetky dalsie timeframy, ktore treba stiahnut (MTF regresia + klasifikatory na inom TF)."""
        tfs = [t for t in self.MTF_TIMEFRAMES if t != self.TIMEFRAME] if self.MTF_MODE != "off" else []
        return tfs + [t for t in self.model_timeframes if t not in tfs]

    @property
    def flat_hours(self):
        """Hodiny servera, v ktorych nesmie byt otvoreny ziadny obchod."""
        if self.ROLLOVER_MODE == "close":
            return tuple(sorted(set(range(self.ROLLOVER_CLOSE_HOUR, 24)) | set(self.ROLLOVER_HOURS)))
        return tuple(self.ROLLOVER_HOURS) if self.ROLLOVER_MODE == "block" else ()

    def lot_for(self, k):
        """Lot pre k-ty obchod rovnakym smerom (k od 1). 0 = pocitat z RISK_PER_TRADE."""
        if self.LOT_SCHEDULE:
            return self.LOT_SCHEDULE[min(k, len(self.LOT_SCHEDULE)) - 1]
        return self.LOT

    @property
    def label_bars(self):
        """Kolko sviecok dopredu siaha ciel ucenia (medzera medzi treningom a testom proti uniku)."""
        return max(self.HORIZON_BARS, self.exit_bars) if self.LABEL_MODE == "trade" else self.HORIZON_BARS

    @property
    def exit_bars(self):
        return self.EXIT_BARS or self.HORIZON_BARS

    @property
    def tf_seconds(self): return TF_SECONDS[self.TIMEFRAME]

    def bars(self, hours): return max(200, round(hours * 3600 / self.tf_seconds))

    @property
    def signal_window(self): return self.bars(self.SIGNAL_WINDOW_HOURS)

    @property
    def vol_window(self): return self.bars(self.VOL_WINDOW_HOURS)

    @property
    def data_file(self): return self.DATA_DIR / f"{self.SYMBOL}_{self.TIMEFRAME}.csv"

    @property
    def report_file(self): return self.REPORT_DIR / f"report_{self.SYMBOL}_{self.TIMEFRAME}.json"

    def tf_file(self, tf):
        return self.DATA_DIR / f"{self.SYMBOL}_{tf}.csv"

    def fingerprint(self):
        """Odtlacok vsetkeho, co meni vysledok backtestu. Live na realnom ucte vyzaduje zhodu."""
        keys = ["SYMBOL", "TIMEFRAME", "HORIZON_BARS", "EXIT_BARS", "LABEL_MODE", "MODELS", "MIN_AGREE", "SIGNAL_Q", "SL_ATR", "TP_ATR", "SL_PIPS", "TP_PIPS", "SL_MIN_ATR", "TREND_FILTER_EMA_D1", "TREND_FILTER_Z",
                "TRAIN_YEARS", "RETRAIN_MONTHS", "SIGNAL_WINDOW_HOURS", "N_FEATURES", "MAX_TRAIN_ROWS",
                "MIN_TRAIN_ROWS", "VOL_MIN_PCT", "VOL_MAX_PCT", "VOL_WINDOW_HOURS", "SPREAD_PIPS", "SPREAD_MODE",
                "SLIPPAGE_PIPS", "SWAP_LONG_PIPS", "SWAP_SHORT_PIPS", "MAX_SPREAD_PIPS", "MT5_SERVER", "DAILY_TRADE", "DAILY_ENTRY_HOUR", "MTF_MODE", "MTF_TIMEFRAMES", "REG_MODELS",
                "REG_HORIZONS_HOURS", "RIDGE_ALPHA", "LGBM_REG_TREES", "MTF_Q", "MTF_MIN_EDGE", "MTF_MIN_TRAIN_ROWS",
                "MTF_MAX_BARS", "MAX_POSITIONS", "PYRAMID_Q_FACTOR", "PYRAMID_Q_SCHEDULE",
                "REVERSE_ON_OPPOSITE", "CLOSE_ON_OPPOSITE", "ROLLOVER_MODE", "ROLLOVER_HOURS", "ROLLOVER_CLOSE_HOUR", "LAST_ENTRY_HOUR"]
        d = {k: getattr(self, k) for k in keys}
        # nove kluce sa pridaju iba ked su zapnute -> odtlacok starych reportov ostava platny
        d.update({k: getattr(self, k) for k in ("LABEL_MIN_ATR", "TRAIN_VOL_MIN_PCT", "FEATURES_EXTRA",
                                                        "MODEL_SEED", "SKIP_MONTH_END_DAYS")
                  if getattr(self, k)})
        if self.MODEL_SEEDS > 1:
            d["MODEL_SEEDS"] = self.MODEL_SEEDS
        if self.META_FILTER:
            d.update(META_FILTER=True, META_LONG_Q=self.META_LONG_Q, META_SHORT_Q=self.META_SHORT_Q,
                     META_TRAIN_YEARS=self.META_TRAIN_YEARS)
        if self.CONF_LOW_LOT != 1:
            d.update(CONF_LOW_LOT=self.CONF_LOW_LOT, CONF_LOW_Q=self.CONF_LOW_Q)
            if self.CONF_MODELS:
                d["CONF_MODELS"] = self.CONF_MODELS
        if self.DAILY_BIAS:
            d.update(DAILY_BIAS=self.DAILY_BIAS, DAILY_BIAS_TRAIN_YEARS=self.DAILY_BIAS_TRAIN_YEARS)
        if self.PATTERN_MODELS:
            d["PATTERN_MODELS"] = self.PATTERN_MODELS
        if self.VOTE_MODE != "count":
            d.update(VOTE_MODE=self.VOTE_MODE, VOTE_WEIGHTS=self.VOTE_WEIGHTS, VOTE_Q=self.VOTE_Q,
                     VOTE_THRESHOLD=self.VOTE_THRESHOLD, VOTE_VETO=self.VOTE_VETO)
        return hashlib.sha256(json.dumps(d).encode()).hexdigest()[:16]


cfg = Config()
