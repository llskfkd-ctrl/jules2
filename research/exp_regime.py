import sys; sys.path.insert(0, "research")
import itertools, pandas as pd, experiment as X, metrics as M
B = dict(N=240, M=120, sl=1.0, trail=4, trend_ema=200, weekend_flat=True)
rows = {}
for lo in (0, 0.2, 0.33, 0.5):
    for days, hist in ((60, 750), (20, 500), (120, 1250)):
        _, r = X.run("donchian", {**B, "vol_lo": lo, "vol_days": days, "vol_hist": hist}, tag="regime")
        rows[f"donchian vol>={lo} ({days}d/{hist}d)"] = r
for L, k, sl, vh in itertools.product((10, 20, 40), (1.5, 2.0, 2.5), (2, 3), (0, 0.5)):
    _, r = X.run("zrev_daily", dict(L=L, k=k, sl=sl, vol_hi=vh, max_days=10), tag="regime")
    rows[f"zrev L{L} k{k} sl{sl} volhi{vh}"] = r
cols = ["trades", "pf", "sharpe", "max_dd"]
T = pd.concat({sp: M.table({k: v[sp] for k, v in rows.items()})[cols] for sp in ("train_ext", "train", "val")}, axis=1)
pd.set_option("display.width", 250)
print(T.round(2).to_string())
