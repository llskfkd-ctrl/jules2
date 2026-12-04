"""Hour-of-day return profile on the TRAINING data only (2008-2021), stability per year."""
import sys; sys.path.insert(0, "research")
import numpy as np, pandas as pd, experiment as X, common as C
df = X.dev_data()
df = df[(df.index >= "2008-01-01") & (df.index <= "2021-12-31 23:59")]
r = (df.open.shift(-1) - df.open) / C.PIP           # open-to-open return of each H1 bar (pips)
r = r[df.index.dayofweek < 5]
H = r.groupby(r.index.hour)
t = H.mean() / (H.std() / np.sqrt(H.count()))
yr = r.groupby([r.index.year, r.index.hour]).mean().unstack()
print(pd.DataFrame(dict(mean_pips=H.mean(), t=t, pos_years=(yr > 0).mean())).round(2).T.to_string())
# cumulative windows
for a, b in ((3, 10), (2, 9), (10, 18), (9, 17), (11, 16), (16, 21)):
    m = (r.index.hour >= a) & (r.index.hour < b)
    d = r[m].groupby(r[m].index.normalize()).sum()
    y = d.groupby(d.index.year).sum()
    print(f"{a:02d}-{b:02d}: mean/day {d.mean():+.2f} pip t={d.mean()/d.std()*np.sqrt(len(d)):+.2f}  pos years {(y>0).mean():.2f}", y.round(0).astype(int).to_dict())
