"""Koniec mesiaca podla pracovnych dni Po-Pi (bez sviatkov, rovnako v live). python monthend.py <seed> [P htf tag]"""
import sys, os; W = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, W)
import numpy as np, pandas as pd, v1, sim_exit, eval_lib as L
s = sys.argv[1]; pf = sys.argv[2] if len(sys.argv) > 2 else f"P2_b{s}.pkl"; hs = sys.argv[3] if len(sys.argv) > 3 else s
tag = sys.argv[4] if len(sys.argv) > 4 else f"b{s}"
G = v1.load(pf, hs)
def bdays_left(t):   # pocet pracovnych dni (Po-Pi) po dni t do konca mesiaca
    d = t.normalize(); me = d + pd.offsets.MonthEnd(0)
    return np.busday_count((d + pd.Timedelta(days=1)).values.astype("datetime64[D]"), (me + pd.Timedelta(days=1)).values.astype("datetime64[D]"))
out = []
for cfgname, kw in [("V1", {}), ("zaklad", dict(sq=0.3, meta=False, daily=False))]:
    c, lv = v1.levels(G, **kw); idx = lv[0].index
    left = bdays_left(idx + pd.Timedelta(minutes=15))
    for N in (0, 3, 4, 5, 6, 7, 8):
        blk = left < N
        lv2 = [x.where(~blk, 0) for x in lv]
        T = sim_exit.simulate(c, G["df"], G["A"], lv2[0], G["pip"], lv2)
        mm = L.metrics(T); mm.update(variant=f"{cfgname} posl. {N} prac. dni", seed=tag); out.append(mm)
pd.DataFrame(out).to_csv(f"{W}/me_{tag}.csv", index=False)
