"""Step 1 of research: each family with a handful of textbook parameter sets (no optimisation), dev splits only."""
import sys; sys.path.insert(0, "research")
import pandas as pd, experiment as X, metrics as M
P = {
 "donchian": [dict(N=n, M=n // 2, sl=s, trail=t, trend_ema=te, weekend_flat=w) for n in (24, 55, 120) for s, t in ((3, 3), (2, 0))
              for te in (0, 200) for w in (True, False)],
 "ema_cross": [dict(fast=f, slow=s, sl=3, trail=t) for f, s in ((12, 48), (24, 120), (50, 200)) for t in (0, 3)],
 "tsmom": [dict(L=L, sl=2, hour=9, z=z) for L in (10, 20, 60, 120) for z in (0, 0.5)],
 "rsi_revert": [dict(n=n, lo=lo, sl=2, trend_ema=te, max_hold=12) for n in (2, 4, 14) for lo in (10, 25) for te in (0, 200)],
 "bb_revert": [dict(N=N, k=k, sl=2, adx_max=a, max_hold=12) for N in (20, 50) for k in (2, 2.5) for a in (0, 20)],
 "asia_breakout": [dict(start=s, sl=sl, tp=tp, buffer=0.1) for s in (9, 10) for sl in (1, 2) for tp in (0, 1, 2)],
}
rows = []
for fam, plist in P.items():
    for p in plist:
        tr, r = X.run(fam, p, tag="explore")
        rows.append(dict(family=fam, params=str(p), obj=X.objective(r),
                         **{f"{k}_{m}": r[k][m] for k in ("fit", "val") for m in ("trades", "net_pips", "pf", "sharpe", "max_dd")}))
R = pd.DataFrame(rows)
R.to_csv("research/results/explore_families.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
print(R.groupby("family")[["fit_sharpe", "val_sharpe", "fit_pf", "val_pf"]].agg(["median", "max"]).round(2))
print(R.sort_values("obj", ascending=False).head(15).round(2).to_string())
