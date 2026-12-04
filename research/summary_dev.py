"""Development-period table of all candidates (train_ext, train, val) -> results/summary_dev.csv / .md"""
import sys, glob, json; sys.path.insert(0, "research")
import pandas as pd, experiment as X, candidate as K, metrics as M, meta as MT
df = X.dev_data(); F = MT.feature_matrix(df)
rows = {}
for p in sorted(glob.glob("research/candidates/*.json")):
    c = K.load(p); tr = K.build_trades(c, df, F=F)
    rs = K.risk_scaled(tr, c.get("sizing", {}).get("risk_pct", 0.5))
    for sp in ("train_ext", "train", "val"):
        rows[(c["name"], sp, "pips")] = M.summarize(tr, *X.C.SPLITS[sp])
        rows[(c["name"], sp, "% equity")] = M.summarize(rs, *X.C.SPLITS[sp])
T = M.table(rows, ["trades", "net_pips", "pf", "sharpe", "sortino", "max_dd", "calmar", "expectancy", "win_rate", "exposure", "pos_months"])
T.index = pd.MultiIndex.from_tuples(T.index, names=["candidate", "split", "unit"])
T.to_csv("research/results/summary_dev.csv")
pd.set_option("display.width", 250)
print(T.round(2).to_string())
