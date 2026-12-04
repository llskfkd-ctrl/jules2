"""Kalendarne filtre vstupov nad V1 (koniec mesiaca, streda, neskore hodiny). python calendar_f.py <seed> [P-subor htf]"""
import sys, os; W = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, W)
import numpy as np, pandas as pd, v1, sim_exit, eval_lib as L
s = sys.argv[1]; pf = sys.argv[2] if len(sys.argv) > 2 else f"P2_b{s}.pkl"; hs = sys.argv[3] if len(sys.argv) > 3 else s
G = v1.load(pf, hs); c, lv = v1.levels(G)
idx = lv[0].index; ent = idx + pd.Timedelta(minutes=15)          # vstup na dalsej sviecke
days = pd.DatetimeIndex(G["df"].index.normalize().unique())
# poradie obchodneho dna od konca mesiaca (0 = posledny)
dd = pd.Series(days, index=days); rk = dd.groupby([days.year, days.month]).rank(ascending=False).astype(int) - 1
tdl = rk.reindex(ent.normalize()).values
dom = ent.day.values; dow = ent.dayofweek.values; hr = ent.hour.values
V = {"-": np.zeros(len(idx), bool),
     "den>=25": dom >= 25, "posl. 3 obch. dni": tdl <= 2, "posl. 5 obch. dni": tdl <= 4, "posledny obch. den": tdl == 0,
     "streda": dow == 2, "vstup>=16h": hr >= 16, "vstup>=18h": hr >= 18}
out = []
for k, blk in V.items():
    for side in ((0,) if k == "-" else (0, -1)):              # 0 = oba smery, -1 = iba shorty
        m = blk & ((lv[0].values != 0) if side == 0 else (lv[0].values == -1))
        lv2 = [x.where(~(blk & ((x.values != 0) if side == 0 else (x.values == -1))), 0) for x in lv]
        T = sim_exit.simulate(c, G["df"], G["A"], lv2[0], G["pip"], lv2)
        mm = L.metrics(T); mm.update(variant=k + ("" if side == 0 else " (iba shorty)"), seed=s); out.append(mm)
pd.DataFrame(out).to_csv(f"{W}/cal_{s}{'_' + pf if len(sys.argv) > 2 else ''}.csv", index=False)
