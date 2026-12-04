"""ML meta-filter over a primary strategy: compare unfiltered vs filtered on dev splits, several seeds."""
import sys, json; sys.path.insert(0, "research")
import pandas as pd, numpy as np, experiment as X, strategies as S, meta, metrics as M
fam = sys.argv[1]; params = json.loads(sys.argv[2])
df = X.dev_data(); F = meta.feature_matrix(df)
spec = S.FAMILIES[fam](df, params)
rows = {}
for kind in ("lgbm", "logit"):
    for q in (0.3, 0.5):
        for seed in ((0, 1, 2) if kind == "lgbm" else (0,)):
            tr, base = meta.meta_filter(df, spec, F=F, kind=kind, q=q, seed0=seed, min_trades=250)
            r = X.evaluate(tr)
            rows[f"{kind} q{q} s{seed}"] = r
rows = {"unfiltered": X.evaluate(base), **rows}
for k in ("fit", "val"):
    print("==", k); print(M.table({n: v[k] for n, v in rows.items()})[["trades", "net_pips", "pf", "sharpe", "max_dd", "calmar"]].round(2).to_string())
