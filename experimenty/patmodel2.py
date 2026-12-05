"""Kolo 6: samostatne patternove modely z patfeat2 (eng, fibx, cand2) + povodne skupiny z patfeat (fib, engulf, candle, trend).
lgbm, ciel = long/short obchod podla pravidiel bota skonci v zisku. Walk-forward mesacne, okno 5 rokov, MODEL_SEEDS=3.
python patmodel2.py <seed> <skupina> -> patm_<skupina>_<seed>.pkl (pl, ps)"""
import os, sys, math, time, pickle
W = os.path.dirname(os.path.abspath(__file__)); os.environ["ENV_FILE"] = f"{W}/base.env"
sys.path.insert(0, os.path.dirname(W)); sys.path.insert(0, W)
import config
os.environ["MODEL_SEEDS"] = "3"; os.environ["MODEL_SEED"] = sys.argv[1]
cfg = config.Config(); config.cfg = cfg
import numpy as np, pandas as pd, engine, main, patfeat, patfeat2
from models import build
main.cfg = cfg
seed = int(sys.argv[1]); grp = sys.argv[2]; t0 = time.time()
OLD = {"fib": lambda c: "fib" in c,
       "engulf": lambda c: c.endswith(("_engulf", "_harami", "_outside")),
       "candle": lambda c: c.endswith(("_pin", "_doji", "_star")),
       "trend": lambda c: c.startswith(("brk", "rpos")) or c.endswith(("_streak", "_three", "_inside", "_bodypos")) or c in ("round", "squeeze")}
df, pip, _ = main.load_data(); _, A = engine.make_features(df)
if grp in OLD:
    X = patfeat.make(df, A); X = X[[c for c in X.columns if OLD[grp](c)]]
else:
    X = patfeat2.make(df, A, (grp,))
print(grp, X.shape[1], "stlpcov", file=sys.stderr)
LO, SH = engine.trade_outcomes(cfg, df, A, pip)
valid = X.notna().all(axis=1).values; Xv = X.values
ck = f"{W}/ck_patm_{grp}_{seed}"; os.makedirs(ck, exist_ok=True)
out = pd.DataFrame(index=df.index, columns=["pl", "ps"], dtype=float)
OFF = {"all": 0, "fib": 100, "engulf": 200, "candle": 300, "trend": 400, "eng": 500, "fibx": 600, "cand2": 700}[grp]
for s in pd.date_range(os.environ.get("EXP_START", "2017-01-01"), df.index[-1], freq="MS"):
    f = f"{ck}/{s:%Y%m}.pkl"
    te = (df.index >= s) & (df.index < s + pd.DateOffset(months=1)) & valid
    if os.path.exists(f):
        part = pickle.load(open(f, "rb"))
        if part is not None: out.loc[part.index, ["pl", "ps"]] = part.values
        continue
    before = df.index < s; in_win = before & (df.index >= s - pd.DateOffset(years=5))
    cutoff = int(before.sum()) - (cfg.exit_bars + 3)
    part = None
    if te.any():
        for key, Y, off in (("pl", LO, 71), ("ps", SH, 72)):
            pos = np.where(valid & in_win & ~np.isnan(Y) & (Y != 0))[0]; pos = pos[pos < cutoff]
            if len(pos) < cfg.MIN_TRAIN_ROWS: break
            pos = pos[::max(1, math.ceil(len(pos) / cfg.MAX_TRAIN_ROWS))]
            m = build("lgbm", len(pos), 3, seed + off + OFF); m.fit(Xv[pos], (Y[pos] > 0).astype(int))
            out.loc[te, key] = m.predict_proba(Xv[te])[:, 1]
        part = out.loc[te, ["pl", "ps"]]
    pickle.dump(part, open(f + ".tmp", "wb")); os.replace(f + ".tmp", f)
pickle.dump(out, open(f"{W}/patm_{grp}_{seed}.pkl", "wb"))
from sklearn.metrics import roc_auc_score
for key, Y in (("pl", LO), ("ps", SH)):
    s_ = pd.Series(Y, index=df.index); ok = out[key].notna() & s_.notna() & (s_ != 0)
    r = {y: round(roc_auc_score((s_[ok & (df.index.year == y)] > 0), out[key][ok & (df.index.year == y)]), 3) for y in range(2018, 2027)}
    print(key, "AUC", r, file=sys.stderr)
print(seed, grp, "hotovo", round(time.time() - t0), "s", file=sys.stderr)
