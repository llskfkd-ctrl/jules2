"""Meta-filter per split (train_ext / train / val) for a primary strategy; LGBM 3 seeds + logit."""
import sys, json; sys.path.insert(0, "research")
import pandas as pd, experiment as X, strategies as S, meta, metrics as M
fam = sys.argv[1]; params = json.loads(sys.argv[2])
df = X.dev_data(); F = meta.feature_matrix(df)
spec = S.FAMILIES[fam](df, params)
rows = {}
for kind, q, seed in (("lgbm", 0.3, 0), ("lgbm", 0.3, 1), ("lgbm", 0.5, 0), ("lgbm", 0.5, 1), ("logit", 0.3, 0), ("logit", 0.5, 0)):
    tr, base = meta.meta_filter(df, spec, F=F, kind=kind, q=q, seed0=seed, min_trades=250)
    rows[f"{kind} q{q} s{seed}"] = X.evaluate(tr)
rows = {"unfiltered": X.evaluate(base), **rows}
cols = ["trades", "pf", "sharpe", "max_dd"]
pd.set_option("display.width", 250)
print(pd.concat({sp: M.table({k: v[sp] for k, v in rows.items()})[cols] for sp in ("train_ext", "train", "val", "fit")}, axis=1).round(2).to_string())
