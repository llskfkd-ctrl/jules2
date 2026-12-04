"""Realistic execution delay: re-price each H1 entry at the open of the M5/M15 bar `minutes` later (broker data,
2017-2023 = dev period only). Exits unchanged (approximation)."""
import sys; sys.path.insert(0, "research")
import pandas as pd, numpy as np, experiment as X, candidate as K, metrics as M, common as C, meta as MT
name = sys.argv[1]
c = K.load(f"research/candidates/{name}.json")
df = X.dev_data(); F = MT.feature_matrix(df) if K.needs_features(c) else None
tr = K.build_trades(c, df, F=F)
tr = tr[(tr.entry_time >= "2017-01-01")].copy()
for tf, mins in (("M5", (5, 10, 15, 30)), ("M15", (15, 30, 45))):
    b = C.read_bars(tf)
    for m in mins:
        t = tr.copy()
        px = b.open.reindex(t.entry_time + pd.Timedelta(minutes=m)).values
        ok = ~np.isnan(px)
        t.loc[ok, "net_pips"] = t.net_pips[ok] + t.dir[ok] * (t.entry[ok] - px[ok]) / C.PIP
        r = M.summarize(t, "2017-01-01", "2023-12-31")
        print(f"{name} {tf} +{m:2d}min: sharpe {r['sharpe']:.2f} pf {r['pf']:.2f} net {r['net_pips']:.0f} (repriced {ok.mean():.0%})")
r = M.summarize(tr, "2017-01-01", "2023-12-31"); print(f"{name} no delay: sharpe {r['sharpe']:.2f} pf {r['pf']:.2f} net {r['net_pips']:.0f}")
first = tr.dir * (df.open.reindex(tr.entry_time + pd.Timedelta(hours=1)).values - tr.entry) / C.PIP
print("mean favourable move in first hour after entry: %.1f pips (median %.1f)" % (np.nanmean(first), np.nanmedian(first)))
