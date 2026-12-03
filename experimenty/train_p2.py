"""Walk-forward bota + dalsie modely (kod bota sa nemeni). Ulozi predikcie do P_<tag>.pkl.
 sw5/lw5 : lgbm, ciel = short/long obchod podla pravidiel bota skonci v zisku, okno 5 rokov
 sw2/lw2 : to iste, okno 2 roky (rychlejsie sa prisposobi rezimu)
 d1_5/d1_2: denny model iba z dat PREDOSLYCH dni -> P(dnes 03:00-21:59 rast), okno 5 / 2 roky
python train_p2.py <env> <tag> KEY=VAL ..."""
import os, sys, pickle, math, time
env, tag = sys.argv[1], sys.argv[2]; os.environ["ENV_FILE"] = env
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1); os.environ[k] = v
cfg = config.Config()
import numpy as np, pandas as pd, engine, main
from models import build, SeedBag
from features import wilder, rsi
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import lightgbm as lgb
t0 = time.time()
df, pip, _ = main.load_data()
tf_data = main.load_tf_data(df)
X0, A0 = engine.make_features(df, cfg.FEATURES_EXTRA)
LO, SH = engine.trade_outcomes(cfg, df, A0, pip)
LAB = {"sw": pd.Series(SH, index=df.index), "lw": pd.Series(LO, index=df.index)}

# ---------- denne data a indikatory (iba predosle dni) ----------
day = df.index.normalize()
g = df.groupby(day)
D = pd.DataFrame({"open": g.open.first(), "high": g.high.max(), "low": g.low.min(), "close": g.close.last(), "n": g.size()})
D = D[D.n >= 20]
hr = df.index.hour
tr = df[(hr >= 3) & (hr <= 21)]
gt = tr.groupby(tr.index.normalize())
DY = (gt.close.last() - gt.open.first()).reindex(D.index)          # ciel: pohyb v case obchodovania
c, h, l, o = D.close, D.high, D.low, D.open
TR = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
atr = wilder(TR, 14)
f = {}
for n in (1, 2, 3, 5, 10, 20, 60): f[f"r{n}"] = (c - c.shift(n)) / (atr * np.sqrt(n))
for n in (10, 20, 50, 100):
    e = c.ewm(span=n, adjust=False, min_periods=n).mean(); f[f"ema{n}"] = (c - e) / atr; f[f"ema{n}_sl"] = e.diff(3) / atr
f["rng"] = (h - l) / atr; f["body"] = (c - o) / (h - l); f["pos"] = (c - l) / (h - l)
f["rsi14"] = rsi(c, 14); f["rsi3"] = rsi(c, 3); f["atr_r"] = atr / wilder(TR, 60)
for n in (5, 20): f[f"hh{n}"] = (c - h.rolling(n).max()) / atr; f[f"ll{n}"] = (c - l.rolling(n).min()) / atr
DF = pd.DataFrame(f).shift(1)                                    # den d vidi iba dni < d
DF["dow"] = D.index.dayofweek
DF = DF.replace([np.inf, -np.inf], np.nan)
dvalid = DF.notna().all(axis=1) & DY.notna() & (DY != 0)

def train_daily(start, years):
    m = dvalid & (DF.index < start) & (DF.index >= start - pd.DateOffset(years=years))
    if m.sum() < 300: return None
    Xd, yd = DF[m].values, (DY[m] > 0).astype(int).values
    lg = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000)).fit(Xd, yd)
    gb = [lgb.LGBMClassifier(n_estimators=200, learning_rate=0.02, num_leaves=7, min_child_samples=30, subsample=0.7,
                             subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, random_state=cfg.MODEL_SEED * 1000 + k,
                             verbose=-1, n_jobs=1).fit(Xd, yd) for k in range(3)]
    return lg, gb

def pred_daily(mod, days):
    Xd = DF.reindex(days); ok = Xd.notna().all(axis=1).values
    p = np.full(len(days), np.nan)
    if mod is not None and ok.any():
        lg, gb = mod
        p[ok] = 0.5 * lg.predict_proba(Xd.values[ok])[:, 1] + 0.5 * np.mean([m.predict_proba(Xd.values[ok])[:, 1] for m in gb], axis=0)
    return pd.Series(p, index=days)

orig_train, orig_pred = engine.train_fold, engine.predict_fold

def train_fold(c_, d, X, fwd, start):
    fold = orig_train(c_, d, X, fwd, start)
    if fold is None:
        return None
    base = [col for col in X.columns if "|" not in col]
    valid = engine.base_valid(X).values
    before = d.index < start
    cutoff = int(before.sum()) - (c_.exit_bars + 3)
    ex = {}
    for years in (5, 2):
        in_win = before & (d.index >= start - pd.DateOffset(years=years))
        for key, Y in LAB.items():
            pos = np.where(valid & in_win & Y.notna().values & (Y.values != 0))[0]
            pos = pos[pos < cutoff]
            pos = pos[::max(1, math.ceil(len(pos) / c_.MAX_TRAIN_ROWS))]
            y = (Y.values[pos] > 0).astype(int)
            m = build("lgbm", len(pos), c_.MODEL_SEEDS, c_.MODEL_SEED + 50 + years)
            for mm in (m.models if isinstance(m, SeedBag) else [m]): mm.set_params(n_jobs=2)
            m.fit(X[base].values[pos], y)
            ex[f"{key}{years}"] = (m, base, float(np.quantile(m.predict_proba(X[base].values[pos][-6000:])[:, 1], 0.5)))
        ex[f"d1_{years}"] = train_daily(start, years)
    fold["extra"] = ex
    return fold

def predict_fold(c_, fold, X):
    P = orig_pred(c_, fold, X)
    for k, v in fold["extra"].items():
        if k.startswith("d1_"):
            P[k] = pred_daily(v, X.index.normalize()).values if len(X) else []
            P[k + "_ref"] = 0.5
        else:
            m, base, ref = v
            P[k] = m.predict_proba(X[base].values)[:, 1] if len(X) else []
            P[k + "_ref"] = ref
    return P

engine.train_fold, engine.predict_fold = train_fold, predict_fold
if os.environ.get("SMOKE"):
    st = pd.Timestamp("2020-03-01"); X, A, fwd = engine.prepare(cfg, df, tf_data, pip)
    fo = train_fold(cfg, df, X, fwd, st); m = (df.index >= st) & (df.index < st + pd.DateOffset(months=1))
    Pp = predict_fold(cfg, fo, X[m & engine.base_valid(X)])
    print(Pp.describe().T.round(3).to_string()); print("denne riadky:", int(dvalid.sum()), "smer dna >0:", round(float((DY[dvalid] > 0).mean()), 3))
    sys.exit()
res = engine.run_backtest(cfg, df, pip, tf_data=tf_data)
pickle.dump(dict(P=res["P"], trades=res["trades"], first=res["signals"].index[0], overrides=sys.argv[3:]),
            open(f"{os.path.dirname(env)}/P2_{tag}.pkl", "wb"))
print(tag, "hotovo", round(time.time() - t0), "s")
