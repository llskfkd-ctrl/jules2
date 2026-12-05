"""Jadro pouzivane ROVNAKO v backteste aj v live: walk-forward, signaly, filter volatility, simulacia."""
import copy, logging, math
import numpy as np, pandas as pd
from config import DAILY_LAST_HOUR, model_base, model_tf
from features import make_features, atr
from models import select_features, build
import mtf, bias

log = logging.getLogger("engine")


def sl_tp_arrays(cfg, a, pip):
    """Vektorova verzia cfg.sl_dist / cfg.tp_dist (rovnake pravidla vratane SL_MIN_ATR); 0 = bez SL/TP."""
    a = np.asarray(a, dtype=float)
    sd = np.full(len(a), cfg.SL_PIPS * pip) if cfg.SL_PIPS else cfg.SL_ATR * a
    if cfg.SL_MIN_ATR:
        sd = np.where((sd != 0) & ~np.isnan(a), np.fmax(sd, cfg.SL_MIN_ATR * a), sd)
    td = np.full(len(a), cfg.TP_PIPS * pip) if cfg.TP_PIPS else cfg.TP_ATR * a
    return sd, td


def trade_outcome(cfg, df, A, pip):
    """> 0: long obchod otvoreny na open[i+1] by dopadol lepsie nez short (pozri trade_outcomes)."""
    lo, sh = trade_outcomes(cfg, df, A, pip)
    return pd.Series(lo - sh, index=df.index)


def trade_outcomes(cfg, df, A, pip):
    """Pre kazdu sviecku i: vysledok (pip) long a short obchodu otvoreneho na open[i+1] podla pravidiel bota:
    SL/TP (short na ask), casovy vystup po exit_bars, pri ROLLOVER_MODE=close zatvorenie na open prvej
    'flat' sviecky, spread ako v simulacii (long pri vstupe, short pri vystupe). Na konci dat NaN.
    Bez swapu, sklzu a vstupnych filtrov (spread, hodina, trend) - tie su iba v simulate."""
    o, h, l = df.open.values, df.high.values, df.low.values
    spr = df.spread_pips.values if "spread_pips" in df else np.zeros(len(df))
    n, HX = len(df), cfg.exit_bars
    flat = np.isin(df.index.hour.values, cfg.flat_hours) if cfg.ROLLOVER_MODE == "close" else np.zeros(n, bool)
    E = np.arange(n) + 1
    ok = E + HX < n
    Ec = np.minimum(E, n - 1)
    sd, td = sl_tp_arrays(cfg, A.values, pip)
    out = {}
    for s in (1, -1):
        entry = o[Ec]
        SL = np.where(sd > 0, entry - s * sd, np.nan)
        TP = np.where(td > 0, entry + s * td, np.nan)
        x = np.full(n, np.nan); jx = np.full(n, n - 1); done = ~ok
        for k in range(HX):
            idx = np.minimum(E + k, n - 1)
            q = spr[idx] * pip
            if k > 0:
                m = ~done & flat[idx]
                x[m], jx[m], done = o[idx][m], idx[m], done | m
            if s > 0:
                hit_sl = ~done & (l[idx] <= SL); px_sl = np.minimum(SL, o[idx])
                hit_tp = ~done & ~hit_sl & (h[idx] >= TP); px_tp = TP
            else:
                hit_sl = ~done & (h[idx] + q >= SL); px_sl = np.maximum(SL, o[idx] + q) - q
                hit_tp = ~done & ~hit_sl & (l[idx] + q <= TP); px_tp = TP - q
            x[hit_sl], jx[hit_sl] = px_sl[hit_sl], idx[hit_sl]
            x[hit_tp], jx[hit_tp] = px_tp[hit_tp], idx[hit_tp]
            done = done | hit_sl | hit_tp
        last = np.minimum(E + HX, n - 1)
        m = ~done
        x[m], jx[m] = o[last][m], last[m]
        cost = np.maximum(cfg.SPREAD_PIPS, spr[Ec] if s > 0 else spr[jx])
        pnl = s * (x - entry) / pip - cost
        pnl[~ok] = np.nan
        out[s] = pnl
    return out[1], out[-1]


def prepare(cfg, df, tf_data=None, pip=None):
    """X = indikatory zakladneho TF; pre klasifikatory typu lgbm@H4 navyse stlpce 'H4|...' (posledna uzavreta
    sviecka H4 v case rozhodnutia, rovnake zarovnanie ako MTF regresia)."""
    X, A = make_features(df, cfg.FEATURES_EXTRA)
    for tf in cfg.model_timeframes:
        if not tf_data or tf not in tf_data:
            raise RuntimeError(f"Chybaju data pre {tf} (MODELS obsahuje @{tf}) - spusti: python main.py fetch")
        F = mtf.align(df.index, cfg.tf_seconds, tf_data[tf], tf)
        F.columns = [f"{tf}|{c}" for c in F.columns]
        X = pd.concat([X, F], axis=1)
    H = cfg.HORIZON_BARS
    if cfg.LABEL_MODE == "trade":
        if pip is None:
            raise RuntimeError("LABEL_MODE=trade potrebuje velkost pipu")
        fwd = trade_outcome(cfg, df, A, pip)
    else:
        fwd = df.open.shift(-(H + 1)) - df.open.shift(-1)  # vstup na dalsom open, vystup o H sviecok
    return X, A, filter_labels(cfg, fwd, A, pip)


def filter_labels(cfg, fwd, A, pip):
    """Volitelne vyradenie trenovacich riadkov (fwd = NaN sa pri treningu preskoci, na predikciu nema vplyv):
    LABEL_MIN_ATR     - pohyb/rozdiel mensi nez k x ATR je sum, nie smer (ciel 'move' je v cene, 'trade' v pipoch)
    TRAIN_VOL_MIN_PCT - ucit sa iba na svieckach s volatilitou, pri akej sa aj obchoduje (percentil ATR, kauzalny)"""
    keep = pd.Series(True, index=fwd.index)
    if cfg.LABEL_MIN_ATR:
        size = fwd.abs() * (pip if cfg.LABEL_MODE == "trade" else 1.0)
        keep &= size >= cfg.LABEL_MIN_ATR * A
    if cfg.TRAIN_VOL_MIN_PCT:
        keep &= volatility_rank(cfg, A) >= cfg.TRAIN_VOL_MIN_PCT
    return fwd.where(keep)


def base_valid(X):
    """Riadky s kompletnymi indikatormi zakladneho TF (stlpce dalsich TF obsahuju '|')."""
    return X[[c for c in X.columns if "|" not in c]].notna().all(axis=1)


def model_cols(cfg, name, X, base_cols):
    tf = model_tf(name)
    if tf is None or tf == cfg.TIMEFRAME:
        return base_cols
    return [c for c in X.columns if c.startswith(tf + "|")]


def period_start(ts, months):
    m = (ts.year * 12 + ts.month - 1) // months * months
    return pd.Timestamp(year=m // 12, month=m % 12 + 1, day=1)


def train_fold(cfg, df, X, fwd, start, extra=None):
    """Model pre obdobie od 'start'. Uci sa iba zo sviecok pred 'start' (s medzerou H+2 proti uniku)."""
    valid = base_valid(X).values
    before = df.index < start
    in_win = before & (df.index >= start - pd.DateOffset(years=cfg.TRAIN_YEARS))
    cutoff = int(before.sum()) - (cfg.label_bars + 2)      # ciel riadku i konci najneskor na open[i+L+1] < start
    pos = np.where(valid & in_win & fwd.notna().values & (fwd.values != 0))[0]
    pos = pos[pos < cutoff]
    if len(pos) < cfg.MIN_TRAIN_ROWS:
        return None
    pos = pos[::max(1, math.ceil(len(pos) / cfg.MAX_TRAIN_ROWS))]
    Xtr = X.iloc[pos]; y = (fwd.iloc[pos] > 0).astype(int).values
    base = [c for c in X.columns if "|" not in c]
    # N_FEATURES=0: vsetky indikatory bez vyberu (v teste M15 lepsie pre samotny lgbm)
    cols = select_features(Xtr[base], y, cfg.N_FEATURES) if cfg.N_FEATURES else base
    models, ref, mcols = {}, {}, {}
    for name in cfg.MODELS:
        mc = model_cols(cfg, name, X, cols)
        ok = Xtr[mc].notna().all(axis=1).values          # iny TF moze mat kratsiu historiu
        if ok.sum() < cfg.MIN_TRAIN_ROWS:
            continue
        m = build(model_base(name), int(ok.sum()), cfg.MODEL_SEEDS, cfg.MODEL_SEED); m.fit(Xtr[mc].values[ok], y[ok])
        models[name] = m; mcols[name] = mc
        ref[name] = float(np.quantile(m.predict_proba(Xtr[mc].values[ok][-6000:])[:, 1], 0.5))
    extra = extra or {}
    meta = bias.train_meta(cfg, df, X, extra.get("meta_y"), start, build) if cfg.META_FILTER else None
    daily = bias.train_daily(cfg, extra.get("daily"), start) if cfg.DAILY_BIAS else None
    pat = bias.train_patterns(cfg, df, extra.get("pat"), extra.get("meta_y"), start, build) if cfg.PATTERN_MODELS else None
    return dict(start=start, cols=cols, mcols=mcols, models=models, ref=ref, rows=len(pos), meta=meta, daily=daily,
                pat=pat)


def predict_fold(cfg, fold, X, extra=None):
    P = pd.DataFrame(index=X.index)
    for name in cfg.MODELS:
        p = np.full(len(X), np.nan)                       # model bez dat/treningu = nehlasuje
        if name in fold["models"] and len(X):
            mc = fold["mcols"][name]
            ok = X[mc].notna().all(axis=1).values
            if ok.any():
                p[ok] = fold["models"][name].predict_proba(X[mc].values[ok])[:, 1]
        P[name] = p
        P[name + "_ref"] = fold["ref"].get(name, 0.5)
    if cfg.META_FILTER:
        for k, v in bias.predict_meta(fold.get("meta"), X).items():
            P[k] = v
    if cfg.DAILY_BIAS:
        P["daily_bias"] = bias.predict_daily((extra or {}).get("daily"), fold.get("daily"), X.index)
    if cfg.PATTERN_MODELS:
        for k, v in bias.predict_patterns(cfg, fold.get("pat"), (extra or {})["pat"], X.index).items():
            P[k] = v
    return P


def prepare_extra(cfg, df, A, pip):
    """Data pre volitelne filtre (bias.py): vysledky obchodov pre meta modely a denna tabulka."""
    extra = {}
    if cfg.META_FILTER or cfg.PATTERN_MODELS:
        extra["meta_y"] = trade_outcomes(cfg, df, A, pip)
    if cfg.DAILY_BIAS:
        extra["daily"] = bias.prepare_daily(cfg, df)
    if cfg.PATTERN_MODELS:
        extra["pat"] = bias.prepare_patterns(cfg, df, A)
    return extra


def prepare_mtf(cfg, df, A, tf_data):
    return None if cfg.MTF_MODE == "off" else mtf.prepare(cfg, df, A, tf_data or {})


def walk_forward(cfg, df, X, fwd, starts, cache=None, progress=False, M=None, extra=None):
    """Pre kazde obdobie: natrenuj na minulosti, predikuj dane obdobie."""
    valid = base_valid(X)
    cache = {} if cache is None else cache
    out, folds = [], []
    for i, s in enumerate(starts):
        if s not in cache:
            cache[s] = train_fold(cfg, df, X, fwd, s, extra)
            if cache[s] is not None and M is not None:
                cache[s]["mtf"] = mtf.train_fold(cfg, df, M, s)
        fold = cache[s]
        if fold is None:
            continue
        end = s + pd.DateOffset(months=cfg.RETRAIN_MONTHS)
        mask = valid & (df.index >= s) & (df.index < end)
        if mask.any():
            part = predict_fold(cfg, fold, X[mask], extra)
            if M is not None:
                mtf_part = mtf.predict_fold(cfg, fold["mtf"], M, mask.values)
                part = pd.concat([part, pd.DataFrame(mtf_part, index=part.index)], axis=1)
            out.append(part); folds.append(fold)
        if progress:
            print(f"\r  trenujem a testujem: {i + 1}/{len(starts)}  ({s:%Y-%m})   ", end="", flush=True)
    if progress:
        print()
    return (pd.concat(out) if out else pd.DataFrame()), folds


def votes(cfg, P, name):
    """Model hlasuje, len ak je jeho istota v hornom SIGNAL_Q podiele jeho VLASTNYCH nedavnych predikcii."""
    w = cfg.signal_window
    s = P[name] - P[name].rolling(w, min_periods=w // 4).median().shift(1)
    s = s.fillna(P[name] - P[name + "_ref"])
    thr = s.abs().rolling(w, min_periods=w // 4).quantile(1 - cfg.SIGNAL_Q).shift(1)
    return np.where(s.abs() > thr, np.sign(s), 0)


def voter_votes(cfg, P):
    """{meno: hlas -1/0/+1} pre VOTE_MODE=weighted. Prahy modelov a regresie sa pri dalsich urovniach
    pyramidovania sprisnuju (VOTE_FACTOR) rovnako ako SIGNAL_Q / MTF_Q pri VOTE_MODE=count."""
    f = getattr(cfg, "VOTE_FACTOR", 1.0)
    out = {}
    for name in cfg.voters_available:
        if not cfg.VOTE_WEIGHTS.get(name, 0):
            continue
        q = cfg.VOTE_Q.get(name)
        if name in cfg.MODELS or name == "mtf":
            c = copy.copy(cfg)
            if q is not None:
                c.SIGNAL_Q = c.MTF_Q = q * f
            v = mtf.votes(c, P) if name == "mtf" else votes(c, P, name)
        elif name == "daily":
            v = bias.daily_vote(cfg, P, 1.0 if q is None else q)
        elif name == "meta":
            v = bias.pair_vote(cfg, P, "meta_l", "meta_s", 0.5 if q is None else q)
        else:
            v = bias.pair_vote(cfg, P, f"pl_{name}", f"ps_{name}", 0.5 if q is None else q)
        out[name] = np.nan_to_num(np.asarray(v, dtype=float))
    return out


def weighted_signals(cfg, P):
    """+1/-1 ak vazeny sucet hlasov (hlas proti sa odpocita) dosiahne VOTE_THRESHOLD a ziadny z VOTE_VETO
    nehlasuje proti."""
    V = voter_votes(cfg, P)
    S = sum(cfg.VOTE_WEIGHTS[n] * v for n, v in V.items())
    S = np.zeros(len(P)) if np.isscalar(S) else S
    eps = 1e-9
    sig = np.where(S >= cfg.VOTE_THRESHOLD - eps, 1, np.where(S <= -cfg.VOTE_THRESHOLD + eps, -1, 0))
    for n in cfg.VOTE_VETO:
        if n in V:
            sig = np.where(sig * V[n] < 0, 0, sig)
    return pd.Series(sig, index=P.index).astype(int)


def signals(cfg, P):
    """+1/-1 ak sa zhodne aspon MIN_AGREE hlasov a ziadny nehlasuje opacne. Regresia (MTF) podla MTF_MODE.
    Pri VOTE_MODE=weighted vazene hlasovanie (weighted_signals)."""
    if cfg.VOTE_MODE == "weighted":
        return weighted_signals(cfg, P)
    if cfg.MTF_MODE == "only":
        return pd.Series(mtf.votes(cfg, P), index=P.index).astype(int)
    V = [votes(cfg, P, n) for n in cfg.MODELS]
    if cfg.MTF_MODE == "vote":
        V.append(mtf.votes(cfg, P))
    V = np.vstack(V)
    buy, sell = (V > 0).sum(0), (V < 0).sum(0)
    sig = np.where((buy >= cfg.MIN_AGREE) & (sell == 0), 1, np.where((sell >= cfg.MIN_AGREE) & (buy == 0), -1, 0))
    if cfg.MTF_MODE == "confirm":
        side = np.sign((mtf.combine(cfg, P) - 0.5).fillna(0.0)).values
        sig = np.where(sig == side, sig, 0)
    return pd.Series(sig, index=P.index)


def level_signals(cfg, P):
    """levels[k] = signal potrebny na otvorenie obchodu, ked uz je k obchodov rovnakym smerom.
    Kazda dalsia uroven je prisnejsia a je podmnozinou predoslej."""
    if cfg.PYRAMID_Q_SCHEDULE:                  # vlastny rozvrh: kazda uroven len musi suhlasit so zakladnym smerom
        out = []
        for f in cfg.PYRAMID_Q_SCHEDULE:
            c = copy.copy(cfg)
            c.SIGNAL_Q, c.MTF_Q, c.VOTE_FACTOR = cfg.SIGNAL_Q * f, cfg.MTF_Q * f, f
            s = signals(c, P)
            out.append(s if not out else s.where(s == out[0], 0).astype(int))
        return out
    levels = [signals(cfg, P)]
    for k in range(1, cfg.MAX_POSITIONS):
        c = copy.copy(cfg)
        c.SIGNAL_Q = cfg.SIGNAL_Q * cfg.PYRAMID_Q_FACTOR ** k
        c.MTF_Q = cfg.MTF_Q * cfg.PYRAMID_Q_FACTOR ** k
        c.VOTE_FACTOR = cfg.PYRAMID_Q_FACTOR ** k
        s = signals(c, P)
        levels.append(s.where(s == levels[-1], 0).astype(int))
    return levels


def volatility_rank(cfg, A):
    """Percentil aktualneho ATR medzi poslednymi VOL_WINDOW sviecami (iba minulost)."""
    return A.rolling(cfg.vol_window, min_periods=cfg.vol_window // 3).rank(pct=True)


def apply_vol_filter(cfg, sig, rank):
    r = rank.reindex(sig.index)
    ok = (r >= cfg.VOL_MIN_PCT) & (r <= cfg.VOL_MAX_PCT)
    return sig.where(ok, 0).astype(int)


def daily_direction(cfg, P):
    """Smer povinneho obchodu: kam sa v priemere priklanaju modely oproti svojej nedavnej norme."""
    if cfg.MTF_MODE == "only":
        return np.sign(mtf.combine(cfg, P) - 0.5).fillna(0).astype(int)
    w = cfg.signal_window
    score = sum((P[n] - P[n].rolling(w, min_periods=w // 4).median().shift(1)).fillna(P[n] - P[n + "_ref"])
                for n in cfg.MODELS)
    return np.sign(score).fillna(0).astype(int)


def daily_hour_ok(cfg, entry_time):
    return cfg.DAILY_ENTRY_HOUR <= entry_time.hour <= DAILY_LAST_HOUR


def d1_trend_z(cfg, df):
    """Sila denneho trendu: (uzaver - EMA_N) / (vol * sqrt(N/4)) z dennych uzaverov zakladneho TF.
    Hodnota pre den D pouziva iba uzaver predosleho dna (plati cely den D). NaN = nedostatok historie."""
    N = cfg.TREND_FILTER_EMA_D1
    D = df.close.resample("D").last().dropna()
    z = ((D - D.ewm(span=N, adjust=False).mean()) / (D.diff().rolling(60).std() * np.sqrt(N / 4))).shift(1)
    return pd.Series(z.reindex(df.index.normalize()).values, index=df.index)


def trend_blocks(cfg, z, direction):
    """True, ak by obchod isiel proti silnemu dennemu trendu."""
    return bool(cfg.TREND_FILTER_EMA_D1) and z == z and direction * z < -cfg.TREND_FILTER_Z


def crosses_rollover(cfg, times):
    """True, ak niektora sviecka obchodu (od vstupnej po sviecku casoveho vystupu) padne do ROLLOVER_HOURS."""
    return cfg.ROLLOVER_MODE == "block" and bool(np.isin(pd.DatetimeIndex(times).hour, cfg.ROLLOVER_HOURS).any())


def business_days_left(times):
    """Pocet pracovnych dni (Po-Pi) PO dni casu az do konca jeho mesiaca (bez sviatkov - rovnako v live)."""
    d = pd.DatetimeIndex(times).normalize()
    me = d + pd.offsets.MonthEnd(0)
    one = pd.Timedelta(days=1)
    return np.busday_count((d + one).values.astype("datetime64[D]"), (me + one).values.astype("datetime64[D]"))


def month_end_blocked(cfg, times):
    """True pre casy v poslednych SKIP_MONTH_END_DAYS pracovnych dnoch mesiaca."""
    if not cfg.SKIP_MONTH_END_DAYS:
        return np.zeros(len(times), dtype=bool)
    return business_days_left(times) < cfg.SKIP_MONTH_END_DAYS


def entry_blocked(cfg, entry_bar):
    """Dovod, preco sa na sviecke entry_bar nesmie vstupit (rollover, koniec mesiaca; None = vstup povoleny).
    Live aj signal."""
    if month_end_blocked(cfg, [entry_bar])[0]:
        return f"posledne {cfg.SKIP_MONTH_END_DAYS} pracovne dni mesiaca (SKIP_MONTH_END_DAYS)"
    if cfg.ROLLOVER_MODE == "close":
        if entry_bar.hour in cfg.flat_hours or entry_bar.hour > cfg.LAST_ENTRY_HOUR:
            return (f"mimo casu vstupu (vstup do {cfg.LAST_ENTRY_HOUR}:59, obchody sa zatvaraju od "
                    f"{cfg.ROLLOVER_CLOSE_HOUR}:00 servera)")
    elif crosses_rollover(cfg, live_trade_bars(cfg, entry_bar)):
        return f"obchod by bol otvoreny cez rollover (hodiny servera {list(cfg.ROLLOVER_HOURS)})"
    return None


def live_trade_bars(cfg, entry_bar):
    """Casy sviecok, ktore obchod otvoreny na entry_bar zaberie (vratane sviecky casoveho vystupu)."""
    return pd.date_range(entry_bar, periods=cfg.exit_bars + 1, freq=pd.Timedelta(seconds=cfg.tf_seconds))


def swap_nights(t0, t1):
    """Pocet noci (polnoc servera) medzi vstupom a vystupom; noc zo stredy na stvrtok sa pocita 3x."""
    n, day = 0, t0.normalize() + pd.Timedelta(days=1)
    while day <= t1:
        wd = (day - pd.Timedelta(days=1)).dayofweek
        if wd < 5:
            n += 3 if wd == 2 else 1
        day += pd.Timedelta(days=1)
    return n


def simulate(cfg, df, A, sig, pip, fallback=None, levels=None, low_conf=None):
    """Vstup na open dalsej sviecky, max MAX_POSITIONS naraz. Ak sviecka zasiahne SL aj TP, rata sa SL.
    levels: zoznam signalov z level_signals (bez filtra na sig sa pouzije iba pre 2. a dalsi obchod).
    low_conf: True = obchod s nizkou istotou modelov -> stlpec lot_mult = CONF_LOW_LOT (pipy sa nemenia)."""
    if cfg.MAX_POSITIONS > 1 and levels is None:
        raise ValueError("Pre MAX_POSITIONS > 1 su potrebne signaly pre jednotlive urovne.")
    o, h, l = df.open.values, df.high.values, df.low.values
    spr = df.spread_pips.values if "spread_pips" in df else np.zeros(len(df))
    a, H, n = A.values, cfg.exit_bars, len(df)   # dlzka obchodu
    side = cfg.SPREAD_MODE == "side"
    ask_add = spr * pip if side else np.zeros(n)      # sviecky su bid; ask = bid + spread sviecky
    hours = df.index.hour.values
    tz = d1_trend_z(cfg, df).values if cfg.TREND_FILTER_EMA_D1 else None
    flat = np.isin(hours, cfg.flat_hours)            # v tychto svieckach nesmie byt nic otvorene
    month_end = month_end_blocked(cfg, df.index)     # bez novych vstupov na konci mesiaca
    close_mode = cfg.ROLLOVER_MODE == "close"
    pos = df.index.get_indexer(sig.index)
    lv = [x.reindex(sig.index).fillna(0).values for x in (levels or [])]
    fb = fallback.reindex(sig.index).fillna(0).values if fallback is not None else np.zeros(len(sig))
    lowc = low_conf.reindex(sig.index).fillna(False).values if low_conf is not None else np.zeros(len(sig), bool)
    trades, book, last_day = [], [], None          # book: otvorene obchody
    for t in np.where((sig.values != 0) | (fb != 0))[0]:
        i, s, f = pos[t], sig.values[t], fb[t]
        e = i + 1
        if e >= n:
            continue
        # casovy vystup prebehne na open pred novym vstupom; SL/TP uvolni miesto az od dalsej sviecky
        book = [p for p in book if (p["j"] > e if p["reason"] in ("cas", "otoc", "roll", "opak") else p["j"] >= e)]
        if cfg.CLOSE_ON_OPPOSITE and s != 0:     # opacny signal: zavri na open e (pred SL/TP pocas sviecky e)
            for p in book:
                if p["dir"] != s and (p["j"] > e or (p["j"] == e and p["reason"] not in ("cas", "roll"))):
                    p.update(x=o[e], j=e, reason="opak")
            book = [p for p in book if p["dir"] == s]
        forced = False
        if s == 0:                              # povinny denny obchod iba ked nie je nic otvorene
            if book or not daily_hour_ok(cfg, df.index[e]) or df.index[e].date() == last_day:
                continue
            s, forced = f, True
        opposite = [p for p in book if p["dir"] != s]
        same = len(book) - len(opposite)
        if same >= cfg.MAX_POSITIONS or (opposite and not cfg.REVERSE_ON_OPPOSITE):
            continue
        if same and lv[same][t] != s:           # na dalsi obchod rovnakym smerom treba silnejsi signal
            continue
        if cfg.MAX_SPREAD_PIPS and spr[e] > cfg.MAX_SPREAD_PIPS:
            continue
        if month_end[e]:
            continue
        if close_mode:
            if flat[e] or hours[e] > cfg.LAST_ENTRY_HOUR:
                continue
        elif flat[e:min(e + H + 1, n)].any():   # rezim block: obchod by bol otvoreny cez rollover
            continue
        if tz is not None and trend_blocks(cfg, tz[i], s):   # proti silnemu dennemu trendu
            continue
        entry, x, j, reason = o[e], None, None, None
        sd, td = cfg.sl_dist(a[i], pip), cfg.tp_dist(a[i], pip)
        SL = entry - s * sd if sd else None
        TP = entry + s * td if td else None
        for k in range(e, min(e + H, n)):
            if close_mode and k > e and flat[k]:  # zatvorenie pred rolloverom na open sviecky
                x, j, reason = o[k], k, "roll"
                break
            q = ask_add[k]                      # short zatvara za ASK -> SL/TP sa spusta na bid + spread
            if SL is not None and ((s > 0 and l[k] <= SL) or (s < 0 and h[k] + q >= SL)):
                # x je vzdy bid; spread shortu sa pripocita nizsie pri nakladoch
                x, j, reason = (min(SL, o[k]) if s > 0 else max(SL, o[k] + q) - q), k, "SL"
                break
            if TP is not None and ((s > 0 and h[k] >= TP) or (s < 0 and l[k] + q <= TP)):
                x, j, reason = (TP if s > 0 else TP - q), k, "TP"
                break
        if x is None:
            if e + H >= n:
                j, reason = n, "cas"            # este otvoreny: zabera miesto, do vysledkov zatial nejde
            else:
                x, j, reason = o[e + H], e + H, "cas"
        # otocenie: povodne obchody sa zavru na open sviecky po vstupe opacneho obchodu
        c = e + 1
        if opposite and c < n:
            for p in opposite:
                # SL/TP pocas sviecky c nastane az po jej open, casovy vystup na open c ostava
                if p["j"] > c or (p["j"] == c and p["reason"] not in ("cas", "roll")):
                    p.update(x=o[c], j=c, reason="otoc")
        rec = {"dir": int(s), "e": e, "j": j, "entry": entry, "x": x, "reason": reason, "forced": forced,
               "no": same + 1, "lot_mult": cfg.CONF_LOW_LOT if (lowc[t] and not forced) else 1.0}
        book.append(rec)
        trades.append(rec)
        last_day = df.index[e].date()

    rows = []
    for p in trades:
        if p["x"] is None:
            continue
        e, j, s = p["e"], p["j"], p["dir"]
        gross = s * (p["x"] - p["entry"]) / pip
        if cfg.SPREAD_MODE == "side":           # long plati spread pri vstupe (ask), short pri vystupe (ask)
            spread = max(cfg.SPREAD_PIPS, spr[e] if s > 0 else spr[min(j, n - 1)])
        elif cfg.SPREAD_MODE == "mt5":
            spread = max(cfg.SPREAD_PIPS, spr[e])
        else:
            spread = cfg.SPREAD_PIPS
        swap = swap_nights(df.index[e], df.index[j]) * (cfg.SWAP_LONG_PIPS if s > 0 else cfg.SWAP_SHORT_PIPS)
        rows.append((df.index[e], df.index[j], s, p["entry"], p["x"], p["reason"], gross,
                     gross - spread - cfg.SLIPPAGE_PIPS + swap, p["forced"], p["no"], p["lot_mult"]))
    return pd.DataFrame(rows, columns=["entry_time", "exit_time", "dir", "entry", "exit", "reason",
                                       "gross_pips", "net_pips", "forced", "position_no", "lot_mult"])


def run_backtest(cfg, df, pip, progress=False, tf_data=None):
    X, A, fwd = prepare(cfg, df, tf_data, pip)
    valid = base_valid(X)
    if not valid.any():
        raise RuntimeError("Prilis malo dat na vypocet indikatorov.")
    starts = sorted({period_start(t, cfg.RETRAIN_MONTHS) for t in df.index[valid]})
    M = prepare_mtf(cfg, df, A, tf_data)
    extra = prepare_extra(cfg, df, A, pip)
    P, folds = walk_forward(cfg, df, X, fwd, starts, progress=progress, M=M, extra=extra)
    if P.empty:
        raise RuntimeError(f"Ziadne obdobie nema aspon {cfg.MIN_TRAIN_ROWS} treningovych sviecok. "
                           "Stiahni dlhsiu historiu (alebo pouzi nizsi TIMEFRAME).")
    rank = volatility_rank(cfg, A)
    levels = [apply_vol_filter(cfg, x, rank) for x in bias.apply(cfg, P, level_signals(cfg, P))]
    sig = levels[0]
    # zahrievanie: prve 2 okna predikcii este nemaju plne prahy ako v live -> do vysledkov sa nerataju
    warm = 2 * cfg.signal_window
    if len(P) <= warm + 500:
        raise RuntimeError("Po zahriati ostava prilis malo testovacich dat. Treba dlhsiu historiu.")
    first = period_start(P.index[warm], 1) + pd.DateOffset(months=1)
    sig = sig[sig.index >= first]
    fb = daily_direction(cfg, P).reindex(sig.index) if cfg.DAILY_TRADE else None
    low = bias.confidence_low(cfg, P, levels[0]) if cfg.CONF_LOW_LOT != 1 else None
    return dict(trades=simulate(cfg, df, A, sig, pip, fb, levels, low), signals=sig, P=P, folds=folds)


class DataNotReady(RuntimeError):
    """Niektory MTF timeframe este nema dotiahnutu poslednu sviecku."""


def latest_signal(cfg, df, cache, tf_data=None, pip=None):
    """Signal pre poslednu uzavretu sviecku - rovnaky postup ako backtest, len pre posledne obdobia."""
    X, A, fwd = prepare(cfg, df, tf_data, pip)
    valid = base_valid(X)
    if not valid.iloc[-1]:
        raise RuntimeError("Indikatory poslednej sviecky nie su kompletne (malo dat / chybne data).")
    need = (3 if cfg.CONF_LOW_LOT != 1 else 2) * cfg.signal_window + 100
    first_row = df.index[valid][-min(need, int(valid.sum()))]
    s, last = period_start(first_row, cfg.RETRAIN_MONTHS), period_start(df.index[-1], cfg.RETRAIN_MONTHS)
    starts = []
    while s <= last:
        starts.append(s); s = s + pd.DateOffset(months=cfg.RETRAIN_MONTHS)
    M = prepare_mtf(cfg, df, A, tf_data)
    extra = prepare_extra(cfg, df, A, pip)
    P, folds = walk_forward(cfg, df, X, fwd, starts, cache=cache, M=M, extra=extra)
    if P.empty or P.index[-1] != df.index[-1] or len(P) < need - 100:
        raise RuntimeError("Nedostatok historie na signal (predikcie pre posledne obdobia sa nedaju vytvorit).")
    horizons, mtf_p = {}, None
    if M is not None:
        stale = sorted({tf for (tf, _, _) in folds[-1]["mtf"] if not M["valid"][tf][-1]})
        if stale:
            raise DataNotReady(f"cakam na aktualne data timeframov: {stale}")
        mtf_p = float(mtf.combine(cfg, P).iloc[-1])
        horizons = {h: float(mtf.combine(cfg, P, horizons=[h]).iloc[-1]) for h in cfg.REG_HORIZONS_HOURS}
    unfiltered = level_signals(cfg, P)
    raw = unfiltered[0]
    all_levels = bias.apply(cfg, P, unfiltered)
    rank = volatility_rank(cfg, A)
    filtered = [apply_vol_filter(cfg, x, rank) for x in all_levels]
    final = filtered[0]
    low = bool(bias.confidence_low(cfg, P, final).iloc[-1]) if cfg.CONF_LOW_LOT != 1 else False
    t = df.index[-1]
    probs = {n: (None if pd.isna(P[n].iloc[-1]) else float(P[n].iloc[-1])) for n in cfg.MODELS}
    for n in ("meta_l", "meta_s", "daily_bias") + tuple(f"{k}_{g}" for g in cfg.PATTERN_MODELS for k in ("pl", "ps")):
        if n in P:
            probs[n] = None if pd.isna(P[n].iloc[-1]) else float(P[n].iloc[-1])
    fallback = int(daily_direction(cfg, P).iloc[-1]) if cfg.DAILY_TRADE else 0
    return dict(time=t, levels=[int(x.iloc[-1]) for x in filtered], fallback=fallback, mtf_p=mtf_p, mtf_horizons=horizons, signal=int(final.iloc[-1]), raw=int(raw.iloc[-1]), vol_rank=float(rank.iloc[-1]),
                atr=float(A.iloc[-1]), close=float(df.close.iloc[-1]), probs=probs,
                lot_mult=cfg.CONF_LOW_LOT if low else 1.0)
