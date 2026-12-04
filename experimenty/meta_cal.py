"""Meta modely (long/short podla pravidiel bota) s kalendarnymi indikatormi. Walk-forward mesacne, okno 5 rokov.
python meta_cal.py <seed> <cal 0/1> -> metacal_<seed>_<cal>.pkl (DataFrame lw, sw na M15 indexe)"""
import os, sys, math, time, pickle
W = os.path.dirname(os.path.abspath(__file__)); os.environ["ENV_FILE"] = f"{W}/base.env"
sys.path.insert(0, "/home/user/jules2")
import config
os.environ["MODEL_SEEDS"] = "3"; os.environ["MODEL_SEED"] = sys.argv[1]
cfg = config.Config()
import numpy as np, pandas as pd, engine, main
from models import build, SeedBag
seed, CAL = int(sys.argv[1]), sys.argv[2]
t0 = time.time()
df, pip, _ = main.load_data()
X, A = engine.make_features(df)
LO, SH = engine.trade_outcomes(cfg, df, A, pip)

def calendar(df):
    idx = df.index
    left = engine.business_days_left(idx)
    D = df.close.resample("D").last().dropna(); datr = D.diff().abs().rolling(20).mean()
    datr_b = datr.shift(1).reindex(idx.normalize()).values            # denny pohyb z predoslych dni
    c1 = df.close.values                                                # uzaver sviecky rozhodnutia
    per_m = idx.to_period("M"); per_w = idx.to_period("W-SUN"); per_q = idx.to_period("Q")
    mo = df.open.groupby(per_m).transform("first").values
    wo = df.open.groupby(per_w).transform("first").values
    qo = df.open.groupby(per_q).transform("first").values
    M = df.close.resample("MS").last(); Mo = df.open.resample("MS").first()
    prev_m = ((M - Mo).shift(1)).reindex(idx.to_period("M").to_timestamp()).values
    f = {"cal_left": left, "cal_dom": idx.day.values, "cal_qend": ((idx.month.values % 3 == 0)).astype(float) * (left < 7),
         "cal_mtd": (c1 - mo) / datr_b, "cal_wtd": (c1 - wo) / datr_b, "cal_qtd": (c1 - qo) / datr_b,
         "cal_prevm": prev_m / datr_b, "cal_mtd_x_left": (c1 - mo) / datr_b * (left < 5)}
    return pd.DataFrame(f, index=idx).replace([np.inf, -np.inf], np.nan).astype("float32")

if CAL == "1":
    X = pd.concat([X, calendar(df)], axis=1)
base = list(X.columns)
valid = X.notna().all(axis=1).values
Xv = X.values.astype(np.float32)
starts = pd.date_range("2017-01-01", df.index[-1], freq="MS")
out = pd.DataFrame(index=df.index, columns=["lw", "sw"], dtype=float)
ck = f"{W}/ck_metacal_{seed}_{CAL}"; os.makedirs(ck, exist_ok=True)
for s in starts:
    fck = f"{ck}/{s:%Y%m}.pkl"
    if os.path.exists(fck):
        part = pickle.load(open(fck, "rb"))
        if part is not None: out.loc[part.index, ["lw", "sw"]] = part.values
        continue
    before = df.index < s
    in_win = before & (df.index >= s - pd.DateOffset(years=5))
    cutoff = int(before.sum()) - (cfg.exit_bars + 3)
    te = (df.index >= s) & (df.index < s + pd.DateOffset(months=1)) & valid
    if not te.any():
        pickle.dump(None, open(fck, "wb")); continue
    for key, Y, off in (("lw", LO, 55), ("sw", SH, 55)):
        pos = np.where(valid & in_win & ~np.isnan(Y) & (Y != 0))[0]; pos = pos[pos < cutoff]
        if len(pos) < cfg.MIN_TRAIN_ROWS: continue
        pos = pos[::max(1, math.ceil(len(pos) / cfg.MAX_TRAIN_ROWS))]
        m = build("lgbm", len(pos), cfg.MODEL_SEEDS, cfg.MODEL_SEED + off)
        m.fit(Xv[pos], (Y[pos] > 0).astype(int))
        out.loc[te, key] = m.predict_proba(Xv[te])[:, 1]
    pickle.dump(out.loc[te, ["lw", "sw"]], open(fck + ".tmp", "wb")); os.replace(fck + ".tmp", fck)
pickle.dump(out, open(f"{W}/metacal_{seed}_{CAL}.pkl", "wb"))
print(seed, CAL, "hotovo", round(time.time() - t0), "s", file=sys.stderr)
