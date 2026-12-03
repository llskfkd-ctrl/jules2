"""Denne/tyzdenne/mesacne/stvrtrocne/rocne filtre (chybajuca predikcia = filter prepusti).
python eval4.py <b0|b1|b2> -> grid4_<tag>.csv"""
import os, sys, copy, pickle, itertools, time
W = os.path.dirname(os.path.abspath(__file__)); os.environ["ENV_FILE"] = f"{W}/base.env"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from config import cfg
import engine, main
import eval_lib as L
tag = sys.argv[1]; seed = int(tag[1])
df, pip, _ = main.load_data()
_, A = engine.make_features(df)
rank = engine.volatility_rank(cfg, A)
d = pickle.load(open(f"{W}/P2_{tag}.pkl", "rb")); P, first = d["P"], d["first"]
H = pickle.load(open(f"{W}/htf_{seed}.pkl", "rb"))
day = P.index.normalize()
for k in H: P["h_" + k] = H[k].reindex(day).values
base = [engine.apply_vol_filter(cfg, x, rank) for x in engine.level_signals(cfg, P)]
SG, LG, _, _ = L.masks(P)
T_ = pd.Series(True, index=P.index)

def agree(col):
    r = L.rel(P[col]); na = r.isna()
    return (r > 0) | na, (r < 0) | na

DL, DS = {"-": T_}, {"-": T_}
DL["d1_5 (predtym)"], DS["d1_5 (predtym)"] = agree("d1_5")
for k in ("d1", "w", "m", "q", "y", "all"):
    DL[k], DS[k] = agree("h_" + k)
V = pd.DataFrame({k: np.sign(L.rel(P["h_" + k])) for k in ("d1", "w", "m", "q", "y")})
up, dn, avail = (V > 0).sum(axis=1), (V < 0).sum(axis=1), V.notna().sum(axis=1)
for need in (3, 4):
    DL[f"vacsina {need}/5"] = (up >= need) | (avail < need); DS[f"vacsina {need}/5"] = (dn >= need) | (avail < need)
avg = L.rel(P[[f"h_{k}" for k in ("d1", "w", "m", "q", "y")]].mean(axis=1))
DL["priemer 5"], DS["priemer 5"] = (avg > 0) | avg.isna(), (avg < 0) | avg.isna()
DL["d1 & w & m"] = DL["d1"] & DL["w"] & DL["m"]; DS["d1 & w & m"] = DS["d1"] & DS["w"] & DS["m"]
DL["d1 & q & y"] = DL["d1"] & DL["q"] & DL["y"]; DS["d1 & q & y"] = DS["d1"] & DS["q"] & DS["y"]
META = {"bez meta modelov": ("-", "-"), "sw5 top30 + lw5>med": ("sw5 top30", "lw5>med")}
rows = []; t0 = time.time()
for db, (mn, (sg, lg)), npos in itertools.product(DL, META.items(), (5, 7)):
    lok = (LG[lg] & DL[db]).fillna(False).values; sok = (SG[sg] & DS[db]).fillna(False).values
    lv = [x.where(~(((x == 1).values & ~lok) | ((x == -1).values & ~sok)), 0).astype(int) for x in base[:npos]]
    c = copy.copy(cfg); c.MAX_POSITIONS = npos; c.PYRAMID_Q_SCHEDULE = cfg.PYRAMID_Q_SCHEDULE[:npos]
    T = engine.simulate(c, df, A, lv[0][lv[0].index >= first], pip, None, lv)
    rows.append(dict(seed=tag, daily=db, meta=mn, pos=npos, **L.metrics(T)))
pd.DataFrame(rows).to_csv(f"{W}/grid4_{tag}.csv", index=False)
print(tag, "hotovo", round(time.time() - t0), "s", file=sys.stderr)
