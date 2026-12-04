"""Kombinacie cez kod bota (engine.simulate, bias.confidence_low). Pipy vazene lot_mult a normalizovane na
priemernu velkost 1 (porovnanie pri rovnakom priemernom riziku). python combo.py <seed> [P htf]"""
import sys, os, copy; W = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, W)
import numpy as np, pandas as pd, v1, engine, bias, eval_lib as L
s = sys.argv[1]; pf = sys.argv[2] if len(sys.argv) > 2 else f"P2_b{s}.pkl"; hs = sys.argv[3] if len(sys.argv) > 3 else s
G = v1.load(pf, hs); P = G["P"]
P["meta_l"], P["meta_s"] = P.lw5, P.sw5
P["daily_bias"] = P[[f"h_{k}" for k in ("d1", "w", "m", "q", "y")]].mean(axis=1)
c, lv = v1.levels(G)
out = []
for me in (0, 5):
    for cl in (1.0, 0.5):
        cc = copy.copy(c); cc.SKIP_MONTH_END_DAYS, cc.CONF_LOW_LOT = me, cl
        low = bias.confidence_low(cc, P, lv[0]) if cl != 1 else None
        T = engine.simulate(cc, G["df"], G["A"], lv[0], G["pip"], None, lv, low)
        wgt = T.lot_mult / T.lot_mult.mean()
        T2 = T.assign(net_pips=(T.net_pips - 0.5) * wgt + 0.5)       # metrics odcitaju 0.5 v _c
        m = L.metrics(T2); m.update(variant=f"V1{' + koniec mes. 5' if me else ''}{' + istota 0.5x' if cl != 1 else ''}",
                                    seed=os.path.basename(pf), low_share=float((T.lot_mult < 1).mean())); out.append(m)
pd.DataFrame(out).to_csv(f"{W}/combo_{os.path.basename(pf)}.csv", index=False)
