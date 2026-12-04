import sys, os, copy; W = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, W)
import numpy as np, pandas as pd, v1, engine, bias, eval_lib as L
s = int(sys.argv[1]); G = v1.load(f"P2_b{s}.pkl", s); P = G["P"]
P["meta_l"], P["meta_s"] = P.lw5, P.sw5; P["daily_bias"] = P[[f"h_{k}" for k in ("d1","w","m","q","y")]].mean(axis=1)
out = []
for sq in (0.4, 0.5, 0.6, 0.7):
    for npos in (5, 7):
        c, lv = v1.levels(G, sq=sq, npos=npos); c.SKIP_MONTH_END_DAYS, c.CONF_LOW_LOT = 5, 0.5
        low = bias.confidence_low(c, P, lv[0])
        T = engine.simulate(c, G["df"], G["A"], lv[0], G["pip"], None, lv, low)
        w = T.lot_mult / T.lot_mult.mean(); T = T.assign(net_pips=(T.net_pips - .5) * w + .5)
        m = L.metrics(T); m.update(variant=f"SQ {sq} poz {npos}", seed=s); out.append(m)
pd.DataFrame(out).to_csv(f"{W}/sq_{s}.csv", index=False)
