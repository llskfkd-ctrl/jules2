"""Rolling walk-forward optimisation of the breakout rule (no meta): each year Y, pick the grid setting with the
best daily Sharpe over years Y-6..Y-1 and trade it in year Y. Compares with the fixed candidate parameters
and with the grid median. Dev data only (<= 2023)."""
import sys, itertools; sys.path.insert(0, "research")
import numpy as np, pandas as pd, experiment as X, bt, strategies as S, metrics as M
df = X.dev_data()
grid = list(itertools.product((60, 120, 240, 360, 480), (0.75, 1.0, 1.5, 2.0), (3.0, 4.0, 6.0)))
T = {g: bt.backtest(df, **S.breakout(df, dict(N=g[0], sl=g[1], trail=g[2]))) for g in grid}
def sharpe(tr, a, b):
    d = M.daily_pnl(tr[(tr.entry_time >= a) & (tr.entry_time <= b)], a, b)
    return d.mean() / d.std() * np.sqrt(252) if d.std() > 0 else -9
rows, picks = [], []
for Y in range(2014, 2024):
    a, b = f"{Y-6}-01-01", f"{Y-1}-12-31"
    best = max(grid, key=lambda g: sharpe(T[g], a, b))
    picks.append((Y, best))
    rows.append(T[best][T[best].entry_time.dt.year == Y])
wfo = pd.concat(rows)
fixed = T[(240, 1.0, 4.0)]; fixed = fixed[(fixed.entry_time >= "2014-01-01")]
med_by_year = pd.DataFrame({g: T[g][T[g].entry_time >= "2014-01-01"].groupby(T[g].entry_time.dt.year).net_pips.sum() for g in grid})
print("WFO picks:", picks)
out = {"WFO (re-optimised yearly)": M.summarize(wfo, "2014-01-01", "2023-12-31"),
       "fixed N240 sl1 trail4": M.summarize(fixed, "2014-01-01", "2023-12-31")}
print(M.table(out)[["trades", "net_pips", "pf", "sharpe", "max_dd", "calmar"]].round(2).to_string())
print("per year: WFO", wfo.groupby(wfo.entry_time.dt.year).net_pips.sum().round(0).to_dict())
print("per year: fixed", fixed.groupby(fixed.entry_time.dt.year).net_pips.sum().round(0).to_dict())
print("per year: grid median", med_by_year.median(axis=1).round(0).to_dict())
print("share of grid settings with positive 2014-2023 total: %.2f" % (med_by_year.sum() > 0).mean())
