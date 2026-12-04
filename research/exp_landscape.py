"""Landscape of round-number Donchian settings (fit + val) and lookback ensembles. Choice is made on FIT."""
import sys; sys.path.insert(0, "research")
import itertools, pandas as pd, numpy as np, experiment as X, metrics as M, bt, strategies as S, candidate as K
df = X.dev_data()
rows = {}
def run(p):
    return bt.backtest(df, **S.donchian(df, p))
for N, sl, trail, te in itertools.product((60, 120, 240, 360, 480), (0.75, 1.0, 1.5, 2.0), (3, 4, 6), (0, 200)):
    p = dict(N=N, M=N // 2, sl=sl, trail=trail, trend_ema=te, weekend_flat=True)
    r = X.evaluate(run(p))
    rows[(N, sl, trail, te)] = dict(fit_sh=r["fit"]["sharpe"], fit_pf=r["fit"]["pf"], val_sh=r["val"]["sharpe"],
                                   ext_sh=r["train_ext"]["sharpe"], tr_sh=r["train"]["sharpe"])
L = pd.DataFrame(rows).T; L.index.names = ["N", "sl", "trail", "ema"]
pd.set_option("display.width", 200)
print("mean over other params, by N:"); print(L.groupby("N").mean().round(2))
print("by sl:"); print(L.groupby("sl").mean().round(2))
print("by trail:"); print(L.groupby("trail").mean().round(2))
print("by ema:"); print(L.groupby("ema").mean().round(2))
print("share of settings with fit Sharpe>0: %.2f, val Sharpe>0: %.2f, both: %.2f" % ((L.fit_sh > 0).mean(), (L.val_sh > 0).mean(), ((L.fit_sh > 0) & (L.val_sh > 0)).mean()))
L.to_csv("research/results/donchian_landscape.csv")
# lookback ensembles (equal unit per member), fixed sl=1, trail=4, ema=200
ens = {}
for Ns in ((240,), (120, 240), (240, 480), (120, 240, 480), (60, 120, 240, 480), (120, 240, 360, 480)):
    tr = pd.concat([run(dict(N=N, M=N // 2, sl=1.0, trail=4, trend_ema=200, weekend_flat=True)) for N in Ns])
    tr = tr.sort_values("exit_time")
    tr["net_pips"] /= len(Ns)            # same total risk as one strategy
    r = X.evaluate(tr); ens[str(Ns)] = r
for sp in ("fit", "val"):
    print("== ensembles", sp); print(M.table({k: v[sp] for k, v in ens.items()})[["trades", "net_pips", "pf", "sharpe", "sortino", "max_dd", "calmar"]].round(2))
