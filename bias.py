"""Filtre nad signalom bota (volitelne, predvolene vypnute):

META_FILTER   - dva lgbm modely ucene na tom, ci long / short obchod PODLA PRAVIDIEL BOTA (SL/TP, ask, casovy
                vystup, rollover) skonci v zisku. Short sa otvori iba ak je short model v hornom META_SHORT_Q
                podiele svojich nedavnych hodnot, long iba ak je long model v hornom META_LONG_Q podiele.
DAILY_BIAS    - denne modely smeru DNESKA (03:00-21:59 servera) iba z uzavretych dni (d1), tyzdnov (w),
                mesiacov (m), stvrtrokov (q) a rokov (y). Long iba ak je priemer predpovedi nad svojim nedavnym
                medianom, short iba ak je pod nim. Bez predpovede (zaciatok historie) filter neblokuje.
Testy (experimenty/, EXPERIMENTY.md, kolo 3): na 3 seedoch PF pred 2022 1.00-1.02 -> 1.14-1.20, ziaden stratovy rok."""
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from features import wilder, rsi

PERIODS = ("d1", "w", "m", "q", "y")
DAY_FROM, DAY_TO = 3, 21          # ciel denneho modelu: pohyb 03:00-21:59 servera
MIN_DAYS = 300


# ---------------- denne modely ----------------
def daily_table(df):
    """Denne sviecky + ciel (zmena 03:00-21:59). Posledny (rozpracovany) den ostava vzdy - v live je to dnesok."""
    day = df.index.normalize()
    g = df.groupby(day)
    D = pd.DataFrame({"open": g.open.first(), "high": g.high.max(), "low": g.low.min(), "close": g.close.last(),
                      "n": g.size()})
    D = D[(D.n >= 20) | (D.index == D.index[-1])].drop(columns="n")
    hr = df.index.hour
    tr = df[(hr >= DAY_FROM) & (hr <= DAY_TO)]
    gt = tr.groupby(tr.index.normalize())
    DY = (gt.close.last() - gt.open.first()).reindex(D.index)
    if len(DY):
        DY.iloc[-1] = np.nan      # posledny den moze byt neukonceny -> nikdy nie je ciel
    return D, DY


def daily_features(D):
    """Indikatory pre den d iba z dat do konca dna d-1. Vrati {perioda: DataFrame}."""
    c, h, l, o = D.close, D.high, D.low, D.open
    TR = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = wilder(TR, 14)
    f = {}
    for n in (1, 2, 3, 5, 10, 20, 60):
        f[f"r{n}"] = (c - c.shift(n)) / (atr * np.sqrt(n))
    for n in (10, 20, 50, 100):
        e = c.ewm(span=n, adjust=False, min_periods=n).mean()
        f[f"ema{n}"] = (c - e) / atr; f[f"ema{n}_sl"] = e.diff(3) / atr
    f["rng"] = (h - l) / atr; f["body"] = (c - o) / (h - l); f["pos"] = (c - l) / (h - l)
    f["rsi14"] = rsi(c, 14); f["rsi3"] = rsi(c, 3); f["atr_r"] = atr / wilder(TR, 60)
    for n in (5, 20):
        f[f"hh{n}"] = (c - h.rolling(n).max()) / atr; f[f"ll{n}"] = (c - l.rolling(n).min()) / atr
    FE = {"d1": pd.DataFrame(f)}

    def period(rule, ks, ema_span, tag, days_per):
        # days_per = pevny pocet obchodnych dni periody (iba mierka; median z dat by zavisel od buducnosti)
        per = D.index.to_period(rule)
        P = D.groupby(per).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                               close=("close", "last"), ndays=("close", "size"))
        pp = P.shift(1).reindex(per); pp.index = D.index
        g = {}
        for k in ks:
            if k > 1:
                g[f"{tag}_r{k}"] = (pp.close.values - P.close.shift(k).reindex(per).values) / (atr.values * np.sqrt(days_per * k))
            else:
                g[f"{tag}_r{k}"] = (pp.close.values - P.open.shift(1).reindex(per).values) / (atr.values * np.sqrt(days_per))
        g[f"{tag}_lastpos"] = ((pp.close - pp.low) / (pp.high - pp.low)).values
        g[f"{tag}_dhi"] = ((c - pp.high) / atr).values; g[f"{tag}_dlo"] = ((c - pp.low) / atr).values
        co = D.open.groupby(per).transform("first"); ch = D.high.groupby(per).cummax(); cl = D.low.groupby(per).cummin()
        g[f"{tag}_todate"] = (c - co) / atr; g[f"{tag}_topos"] = (c - cl) / (ch - cl)
        g[f"{tag}_elapsed"] = pd.Series(D.groupby(per).cumcount().values, index=D.index) / days_per
        if ema_span:
            e = P.close.ewm(span=ema_span, adjust=False, min_periods=ema_span).mean().shift(1).reindex(per).values
            g[f"{tag}_ema"] = (c.values - e) / atr.values
        return pd.DataFrame(g, index=D.index)

    FE["w"] = period("W-SUN", (1, 2, 4, 8), 8, "w", 5)
    FE["m"] = period("M", (1, 2, 3, 6), 6, "m", 22)
    FE["q"] = period("Q", (1, 2, 4), 4, "q", 65)
    FE["y"] = period("Y", (1,), 0, "y", 260)
    dow = pd.Series(D.index.dayofweek, index=D.index)
    for k in FE:
        FE[k] = FE[k].replace([np.inf, -np.inf], np.nan).shift(1)   # den d vidi iba dni < d
        FE[k]["dow"] = dow
    return FE


def prepare_daily(cfg, df):
    if not cfg.DAILY_BIAS:
        return None
    D, DY = daily_table(df)
    FE = daily_features(D)
    return dict(D=D, DY=DY, FE={k: FE[k] for k in cfg.DAILY_BIAS})


def _fit_daily(Xd, yd, seed):
    lg = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000)).fit(Xd, yd)
    gb = [lgb.LGBMClassifier(n_estimators=200, learning_rate=0.02, num_leaves=7, min_child_samples=30,
                             subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10,
                             random_state=seed * 1000 + k, verbose=-1, n_jobs=1).fit(Xd, yd) for k in range(3)]
    return lg, gb


def train_daily(cfg, DB, start):
    """Denny model kazdej periody z dni pred 'start' (okno DAILY_BIAS_TRAIN_YEARS)."""
    if DB is None:
        return None
    D, DY = DB["D"], DB["DY"]
    ok_y = DY.notna() & (DY != 0)
    out = {}
    for name, F in DB["FE"].items():
        m = F.notna().all(axis=1) & ok_y & (D.index < start) & \
            (D.index >= start - pd.DateOffset(years=cfg.DAILY_BIAS_TRAIN_YEARS))
        if m.sum() >= MIN_DAYS:
            out[name] = _fit_daily(F[m].values, (DY[m] > 0).astype(int).values, cfg.MODEL_SEED)
    return out


def predict_daily(DB, models, index):
    """Priemer predpovedi period pre kazdu sviecku (podla dna). NaN = ziadna predpoved."""
    days = pd.DatetimeIndex(index).normalize()
    ps = []
    for name, (lg, gb) in (models or {}).items():
        Xd = DB["FE"][name].reindex(days)
        ok = Xd.notna().all(axis=1).values
        p = np.full(len(days), np.nan)
        if ok.any():
            v = Xd.values[ok]
            p[ok] = 0.5 * lg.predict_proba(v)[:, 1] + 0.5 * np.mean([g.predict_proba(v)[:, 1] for g in gb], axis=0)
        ps.append(p)
    if not ps:
        return np.full(len(days), np.nan)
    with np.errstate(all="ignore"):
        return np.nanmean(np.vstack(ps), axis=0) if len(ps) > 1 else ps[0]


# ---------------- meta modely (long / short podla pravidiel bota) ----------------
def train_meta(cfg, df, X, meta_y, start, build):
    """meta_y = (long_pnl, short_pnl) z engine.trade_outcomes. Vrati {'meta_l': (model, ref), 'meta_s': ...}."""
    if meta_y is None:
        return None
    import math
    base = [c for c in X.columns if "|" not in c]
    valid = X[base].notna().all(axis=1).values
    before = df.index < start
    in_win = before & (df.index >= start - pd.DateOffset(years=cfg.META_TRAIN_YEARS))
    cutoff = int(before.sum()) - (cfg.exit_bars + 3)       # vysledok obchodu musi byt zname pred 'start'
    out = {}
    for key, Y, off in (("meta_l", meta_y[0], 1), ("meta_s", meta_y[1], 2)):
        pos = np.where(valid & in_win & ~np.isnan(Y) & (Y != 0))[0]
        pos = pos[pos < cutoff]
        if len(pos) < cfg.MIN_TRAIN_ROWS:
            continue
        pos = pos[::max(1, math.ceil(len(pos) / cfg.MAX_TRAIN_ROWS))]
        y = (Y[pos] > 0).astype(int)
        m = build("lgbm", len(pos), cfg.MODEL_SEEDS, cfg.MODEL_SEED + 50 + off)
        Xt = X[base].values[pos]
        m.fit(Xt, y)
        out[key] = (m, float(np.quantile(m.predict_proba(Xt[-6000:])[:, 1], 0.5)))
    return out


def predict_meta(models, X):
    base = [c for c in X.columns if "|" not in c]
    P = {}
    for key in ("meta_l", "meta_s"):
        p = np.full(len(X), np.nan)
        if models and key in models and len(X):
            m, ref = models[key]
            ok = X[base].notna().all(axis=1).values
            if ok.any():
                p[ok] = m.predict_proba(X[base].values[ok])[:, 1]
        P[key] = p
    return P


# ---------------- patternove modely (PATTERN_MODELS) ----------------
PATTERN_SEED_OFF = {"engulf": 200, "eng": 500, "fibx": 600, "cand2": 700}


def prepare_patterns(cfg, df, A):
    """{skupina: DataFrame patternovych indikatorov} na indexe df."""
    if not cfg.PATTERN_MODELS:
        return None
    import patterns
    X = patterns.make(df, A, tuple(cfg.PATTERN_MODELS), cfg.tf_seconds)
    pref = {"eng": "eng_", "fibx": "fibx_", "cand2": "c2_", "engulf": "eg_"}
    return {g: X[[c for c in X.columns if c.startswith(pref[g])]] for g in cfg.PATTERN_MODELS}


def train_patterns(cfg, df, PX, meta_y, start, build):
    """Pre kazdu skupinu long a short lgbm z jej indikatorov, ciel = obchod podla pravidiel bota skonci v zisku.
    Okno META_TRAIN_YEARS, iba vysledky zname pred 'start'. Vrati {'pl_<g>': model, 'ps_<g>': model}."""
    if not PX or meta_y is None:
        return None
    import math
    before = df.index < start
    in_win = before & (df.index >= start - pd.DateOffset(years=cfg.META_TRAIN_YEARS))
    cutoff = int(before.sum()) - (cfg.exit_bars + 3)
    out = {}
    for g, F in PX.items():
        valid = F.notna().all(axis=1).values
        for key, Y, off in (("pl", meta_y[0], 71), ("ps", meta_y[1], 72)):
            pos = np.where(valid & in_win & ~np.isnan(Y) & (Y != 0))[0]
            pos = pos[pos < cutoff]
            if len(pos) < cfg.MIN_TRAIN_ROWS:
                break
            pos = pos[::max(1, math.ceil(len(pos) / cfg.MAX_TRAIN_ROWS))]
            m = build("lgbm", len(pos), cfg.MODEL_SEEDS, cfg.MODEL_SEED + off + PATTERN_SEED_OFF[g])
            m.fit(F.values[pos], (Y[pos] > 0).astype(int))
            out[f"{key}_{g}"] = m
    return out


def predict_patterns(cfg, models, PX, index):
    P = {}
    for g in cfg.PATTERN_MODELS:
        F = PX[g].reindex(index)
        ok = F.notna().all(axis=1).values
        for key in ("pl", "ps"):
            p = np.full(len(index), np.nan)
            m = (models or {}).get(f"{key}_{g}")
            if m is not None and ok.any():
                p[ok] = m.predict_proba(F.values[ok])[:, 1]
            P[f"{key}_{g}"] = p
    return P


# ---------------- filter ----------------
def _rel(cfg, p):
    w = cfg.signal_window
    return p - p.rolling(w, min_periods=w // 4).median().shift(1)


def _top(cfg, p, q):
    """True, ak je model v hornom q podiele svojich nedavnych hodnot (q=0.5: nad medianom). NaN -> False."""
    w = cfg.signal_window
    s = _rel(cfg, p)
    if q >= 1:
        return pd.Series(True, index=p.index)
    if q == 0.5:
        return s > 0
    return s > s.rolling(w, min_periods=w // 4).quantile(1 - q).shift(1)


def allowed(cfg, P):
    """(long_ok, short_ok) - boolean Series na indexe P."""
    T = pd.Series(True, index=P.index)
    lok, sok = T.copy(), T.copy()
    if cfg.META_FILTER:
        lok &= _top(cfg, P["meta_l"], cfg.META_LONG_Q).fillna(False)
        sok &= _top(cfg, P["meta_s"], cfg.META_SHORT_Q).fillna(False)
    if cfg.DAILY_BIAS:
        r = _rel(cfg, P["daily_bias"])
        lok &= (r > 0) | r.isna()
        sok &= (r < 0) | r.isna()
    return lok, sok


def apply(cfg, P, levels):
    """Vynuluje signaly, ktore filtre nepustia (vsetky urovne pyramidovania)."""
    if not (cfg.META_FILTER or cfg.DAILY_BIAS):
        return levels
    lok, sok = allowed(cfg, P)
    out = []
    for x in levels:
        lo, so = lok.reindex(x.index).fillna(False).values, sok.reindex(x.index).fillna(False).values
        bad = ((x.values == 1) & ~lo) | ((x.values == -1) & ~so)
        out.append(x.where(~bad, 0).astype(int))
    return out


def _pct(cfg, x):
    """Percentil odchylky od nedavneho medianu (rovnako ako v confidence_low)."""
    w = cfg.signal_window
    return _rel(cfg, x).rolling(w, min_periods=w // 4).rank(pct=True).shift(1)


def pair_vote(cfg, P, long_col, short_col, q):
    """Hlas dvojice long/short modelov: +1 ak je long model v hornom q podiele svojich nedavnych hodnot a short nie,
    -1 naopak, inak 0 (meta modely a patternove modely)."""
    lu = (_pct(cfg, P[long_col]) > 1 - q).values
    su = (_pct(cfg, P[short_col]) > 1 - q).values
    return np.where(lu & ~su, 1, np.where(su & ~lu, -1, 0))


def daily_vote(cfg, P, q):
    """Hlas denneho modelu: znamienko odchylky od nedavneho medianu (q >= 1), alebo iba ked je odchylka
    v hornom q podiele nedavnych odchylok."""
    r = _rel(cfg, P["daily_bias"])
    if q >= 1:
        return np.sign(r.fillna(0)).values
    w = cfg.signal_window
    thr = r.abs().rolling(w, min_periods=w // 4).quantile(1 - q).shift(1)
    return np.nan_to_num(np.where(r.abs() > thr, np.sign(r), 0))


# ---------------- velkost podla istoty ----------------
def confidence_low(cfg, P, sig0):
    """True pre sviecky, kde je sucet istoty modelov v smere signalu sig0 v dolnom CONF_LOW_Q podiele signalov
    za poslednych signal_window sviecok. Istota modelu = percentil jeho odchylky od nedavneho medianu
    (okno signal_window), pre short obratene. Zlozky: CONF_MODELS (predvolene MODELS), priemer MTF regresii, meta modely, denny model.
    Potrebuje ~3 x signal_window predikcii historie."""
    w = cfg.signal_window
    def pr(x):
        return _rel(cfg, x).rolling(w, min_periods=w // 4).rank(pct=True).shift(1)
    up = []
    for n in getattr(cfg, "CONF_MODELS", None) or cfg.MODELS:
        up.append(pr(P[n]))
    mt = [c for c in P.columns if c.startswith("mtf|")]
    if mt:
        up.append(pr(P[mt].mean(axis=1)))
    if "daily_bias" in P:
        up.append(pr(P["daily_bias"]))
    U = pd.concat(up, axis=1)
    lS, sS = U.sum(axis=1, min_count=1), (1 - U).sum(axis=1, min_count=1)
    if "meta_l" in P:
        lS = lS + pr(P["meta_l"]); sS = sS + pr(P["meta_s"])
    sg = sig0.reindex(P.index).fillna(0).values
    score = pd.Series(np.where(sg > 0, lS, np.where(sg < 0, sS, np.nan)), index=P.index)
    thr = score.rolling(w, min_periods=50).quantile(cfg.CONF_LOW_Q).shift(1)
    return (score < thr).fillna(False)
