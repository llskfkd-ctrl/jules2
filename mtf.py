"""Regresne modely na viacerych timeframoch -> pravdepodobnost rastu o 1..24 hodin.

Pre kazdy (timeframe, horizont, typ modelu) je samostatny regresny model:
  vstup  = indikatory poslednej UZAVRETEJ sviecky daneho timeframu v case rozhodnutia
  ciel   = pohyb ceny za h hodin (od dalsieho open zakladneho TF) / (ATR * sqrt(pocet sviecok))
Vystup regresie sa prevedie na P(rast) kalibraciou na poslednych 20 % treningoveho okna. Ak model na tomto
useku nema ziadny kladny vztah k buducnosti, jeho sklon je 0 a P = 0.5 (nema hlas)."""
import gc
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from config import TF_SECONDS
from features import make_features


def align(base_index, base_seconds, tf_df, tf):
    """Indikatory TF zarovnane na rozhodnutia zakladneho TF. Pouzije sa len sviecka, ktora sa uz uzavrela."""
    sec = TF_SECONDS[tf]
    F = features_chunked(tf_df)
    ok = F.notna().all(axis=1)
    F = F[ok]
    right = F.copy()
    right["_t"] = (F.index + pd.Timedelta(seconds=sec)).as_unit("ns")      # kedy sa sviecka uzavrela
    left = pd.DataFrame({"_t": (base_index + pd.Timedelta(seconds=base_seconds)).as_unit("ns")})  # cas rozhodnutia
    tol = pd.Timedelta(seconds=sec + base_seconds)                          # prilis stare data = chyba
    if sec >= 86400:
        tol += pd.Timedelta(days=3)       # D1: v pondelok je posledna uzavreta sviecka piatkova (vikend)
    m = pd.merge_asof(left, right, on="_t", direction="backward", tolerance=tol)
    m.index = base_index
    return m.drop(columns="_t").astype("float32")


def features_chunked(d, chunk=1_000_000, overlap=5000):
    """make_features po castiach (napr. M1 s milionmi sviecok sa inak nezmesti do pamate).
    Najdlhsie okno indikatorov je 500 sviecok a EMA200; prekryv 5000 sviecok dava prakticky rovnaky vysledok."""
    if len(d) <= chunk + overlap:
        return make_features(d)[0].astype("float32")
    parts = []
    for s in range(0, len(d), chunk):
        F, _ = make_features(d.iloc[max(0, s - overlap):s + chunk])
        parts.append(F.iloc[(s - max(0, s - overlap)):].astype("float32"))
        gc.collect()
    return pd.concat(parts)


def horizon_bars(cfg, hours):
    return max(1, round(hours * 3600 / cfg.tf_seconds))


def prepare(cfg, base_df, base_atr, tf_data):
    F = {}
    for tf in cfg.MTF_TIMEFRAMES:
        if tf not in tf_data:
            raise RuntimeError(f"Chybaju data pre MTF timeframe {tf} - spusti: python main.py fetch")
        F[tf] = align(base_df.index, cfg.tf_seconds, tf_data[tf], tf)
        gc.collect()
    Y = {}
    for h in cfg.REG_HORIZONS_HOURS:
        n = horizon_bars(cfg, h)
        Y[h] = ((base_df.open.shift(-(n + 1)) - base_df.open.shift(-1)) / (base_atr * np.sqrt(n)))
    return dict(F=F, Y=Y, valid={tf: f.notna().all(axis=1).values for tf, f in F.items()})


def build_reg(cfg, name):
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=cfg.RIDGE_ALPHA))
    if name == "lgbm_reg":
        return lgb.LGBMRegressor(objective="huber", n_estimators=cfg.LGBM_REG_TREES, learning_rate=0.01,
                                 num_leaves=15, min_child_samples=500, subsample=0.7, subsample_freq=1,
                                 colsample_bytree=0.7, reg_lambda=10, random_state=4, verbose=-1, n_jobs=1)
    raise ValueError(name)


def train_fold(cfg, base_df, M, start):
    before = base_df.index < start
    in_win = before & (base_df.index >= start - pd.DateOffset(years=cfg.TRAIN_YEARS))
    n_before = int(before.sum())
    out = {}
    for tf in cfg.MTF_TIMEFRAMES:
        for h in cfg.REG_HORIZONS_HOURS:
            hb = horizon_bars(cfg, h)
            y = M["Y"][h].values
            pos = np.where(in_win & M["valid"][tf] & np.isfinite(y))[0]
            pos = pos[pos < n_before - (hb + 2)]              # ciel nesmie siahat do testovacieho obdobia
            if len(pos) < cfg.MTF_MIN_TRAIN_ROWS:
                continue                                      # tento TF este nema dost historie
            pos = pos[::max(1, int(np.ceil(len(pos) / cfg.MAX_TRAIN_ROWS)))]
            Xa = M["F"][tf].values[pos]
            target = np.clip(y[pos], -5, 5)
            cut = int(len(pos) * 0.8)
            fit_rows = pos[:cut] < pos[cut] - (hb + 2)        # medzera medzi ucenim a kalibraciou
            for name in cfg.REG_MODELS:
                m = build_reg(cfg, name).fit(Xa[:cut][fit_rows], target[:cut][fit_rows])
                pf_ = m.predict(Xa[:cut][fit_rows])
                z = (m.predict(Xa[cut:]) - np.median(pf_)) / (pf_.std() + 1e-12)
                up = target[cut:] > 0
                slope = 0.0
                if 0 < up.sum() < len(up):
                    cal = LogisticRegression(C=1.0, fit_intercept=False).fit(z.reshape(-1, 1), up)
                    slope = max(0.0, float(cal.coef_[0, 0]))
                final = build_reg(cfg, name).fit(Xa, target)
                pr = final.predict(Xa)
                out[(tf, h, name)] = dict(model=final, center=float(np.median(pr)),
                                          scale=float(pr.std() + 1e-12), slope=slope)
    return out


def column(tf, h, name):
    return f"mtf|{tf}|{h:g}|{name}"


def predict_fold(cfg, models, M, rows_mask):
    """P(rast) pre vsetky kombinacie; NaN tam, kde TF nema data alebo model."""
    n = int(rows_mask.sum())
    out = {}
    for tf in cfg.MTF_TIMEFRAMES:
        ok = M["valid"][tf][rows_mask]
        Xa = M["F"][tf].values[rows_mask]
        for h in cfg.REG_HORIZONS_HOURS:
            for name in cfg.REG_MODELS:
                p = np.full(n, np.nan)
                m = models.get((tf, h, name))
                if m is not None and ok.any():
                    z = (m["model"].predict(Xa[ok]) - m["center"]) / m["scale"]
                    p[ok] = 1 / (1 + np.exp(-m["slope"] * z))
                out[column(tf, h, name)] = p
    return out


def combine(cfg, P, tfs=None, horizons=None):
    """Priemer pravdepodobnosti cez dostupne timeframy, horizonty a typy modelov."""
    cols = [column(tf, h, n) for tf in (tfs or cfg.MTF_TIMEFRAMES)
            for h in (horizons or cfg.REG_HORIZONS_HOURS) for n in cfg.REG_MODELS]
    return P[cols].mean(axis=1)


def votes(cfg, P):
    """Hlas regresneho suboru: smer podla P-0.5, ale len ak patri medzi MTF_Q najsilnejsich v nedavnej historii."""
    dev = (combine(cfg, P) - 0.5).fillna(0.0)
    w = cfg.signal_window
    thr = dev.abs().rolling(w, min_periods=w // 4).quantile(1 - cfg.MTF_Q).shift(1)
    strong = (dev.abs() > thr) & (dev.abs() > max(cfg.MTF_MIN_EDGE, 1e-9))
    return np.where(strong, np.sign(dev), 0)
