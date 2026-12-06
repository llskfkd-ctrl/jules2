"""Ochranny vypinac (kill switch) nad obchodmi z gs6: obchod sa vynecha / zmensi, ked virtualne (vsetky signaly)
uzavrete obchody za poslednych N dni maju sucet pod prahom. python ks6.py <seed> <spec json> -> ks6_<tag>_<seed>.csv
GS6_FROM/GS6_TO ako v gs6.py."""
import sys, json, os
s = sys.argv[1]; specf = sys.argv[2]
sys.argv = ["gs6.py", s, "none"]
import numpy as np, pandas as pd
import gs6, eval_lib as L
rows = []
for lab, sp in json.load(open(specf)):
    r = gs6.run(sp, lab, keep=True); T = r["_T"].sort_values("entry_time").reset_index(drop=True)
    ex = T.sort_values("exit_time"); et, ex_x = ex.exit_time.values, ex.x.cumsum().values
    def trailing(days):
        en = T.entry_time.values
        hi = np.searchsorted(et, en, side="left") - 1                  # uzavrete pred vstupom
        lo = np.searchsorted(et, en - np.timedelta64(days, "D"), side="left") - 1
        c = np.concatenate([[0.0], ex_x])
        return c[hi + 1] - c[lo + 1]
    for days in (0, 30, 60, 90, 180):
        tr = trailing(days) if days else None
        for thr in ((0,) if not days else (0, -500, -1000, -2000)):
            for k in ((1.0,) if not days else (0.0, 0.5)):
                w = np.ones(len(T)) if not days else np.where(tr < thr, k, 1.0)
                x = T.x.values * w
                Tx = T.assign(x=x).sort_values("exit_time")
                mo = Tx.groupby(Tx.exit_time.dt.to_period("M")).x.sum().reindex(gs6.MONTHS, fill_value=0.0)
                yr = Tx.groupby(Tx.exit_time.dt.year).x.sum().reindex(gs6.YEARS, fill_value=0.0)
                xx = Tx.x[Tx.x != 0]
                rows.append(dict(seed=int(s), label=lab, days=days, thr=thr, k=k, pips=float(x.sum()), pf=float(L.pf(xx)),
                                 dd=float(L.maxdd(Tx.x.values)), lose_m=int((mo < 0).sum()), lose_y=int((yr < 0).sum()),
                                 off=float((w < 1).mean()), **{f"y{y}": float(yr[y]) for y in gs6.YEARS}))
tag = os.path.splitext(os.path.basename(specf))[0]
pd.DataFrame(rows).to_csv(f"{gs6.W}/ks6_{tag}_{s}.csv", index=False)
print(s, "hotovo", len(rows))
