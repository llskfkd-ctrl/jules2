"""Meta-labeling na signaloch bota: model sa uci iba na svieckach so signalom (SIGNAL_Q 0.3 bez filtrov),
ciel = zisk obchodu podla pravidiel bota. Filter V1: obchod sa otvori, iba ak predikcia nie je v spodnych X %
(prah z treningovych predikcii). Walk-forward po stvrtrokoch, okno 5 rokov.
python mlab.py <P> <htf> <tag>"""
import sys, os, time
import numpy as np, pandas as pd, lightgbm as lgb
from exitml import *
t0 = time.time()
left = engine.business_days_left(idx).astype(np.float32)
D = df.close.resample("D").last().dropna(); datr = D.diff().abs().rolling(20).mean().shift(1).reindex(idx.normalize()).values
mo = df.open.groupby(idx.to_period("M")).transform("first").values
wo = df.open.groupby(idx.to_period("W-SUN")).transform("first").values
CAL = np.c_[left, idx.day.values, (df.close.values - mo) / datr, (df.close.values - wo) / datr].astype(np.float32)

def featrow(i, s, cal):
    base = [Xv[i], [s, hours[i + 1] if i + 1 < n else 0, tz[i] * s, a[i] / pip], PF[i] * s, [(LW if s > 0 else SW)[i]]]
    if cal: base.append(CAL[i] * np.array([1, 1, s, s], dtype=np.float32))
    return np.concatenate(base).astype(np.float32)

c2, lv2 = v1.levels(G, sq=0.3, meta=False, daily=False)
sig = lv2[0]; posi = idx.get_indexer(sig.index); sv = sig.values
TR = []
for t in np.where(sv != 0)[0]:
    i, s = posi[t], sv[t]; e = i + 1
    if e >= n or spr[e] > c.MAX_SPREAD_PIPS or flat[e] or hours[e] > c.LAST_ENTRY_HOUR: continue
    if engine.trend_blocks(c, tz[i], s): continue
    r = path(e, s, i)
    if r is None: continue
    x, j, reason, SL, TP = r
    sp = max(c.SPREAD_PIPS, spr[e] if s > 0 else spr[min(j, n - 1)])
    TR.append((i, s, e, j, s * (x - o[e]) / pip - sp))
TR = np.array(TR)
print(tag, "signalov", len(TR), "podiel ziskovych", (TR[:, 4] > 0).mean().round(3), file=sys.stderr)
# kandidati V1: vsetky sviecky, kde ma niektora uroven signal
cand = {}
for x in lv:
    for t in np.where(x.values != 0)[0]:
        cand[idx.get_loc(x.index[t])] = int(x.values[t])
ci = np.array(sorted(cand)); cs = np.array([cand[k] for k in ci])
quarters = pd.date_range("2018-01-01", idx[-1], freq="QS")
res = {}
for cal in (0, 1):
    Xt = np.vstack([featrow(int(i), int(s), cal) for i, s, *_ in TR]); yt = (TR[:, 4] > 0).astype(int)
    Xc = np.vstack([featrow(int(i), int(s), cal) for i, s in zip(ci, cs)])
    pc = np.full(len(ci), np.nan); thr = {q: np.full(len(ci), np.nan) for q in (0.2, 0.3, 0.4, 0.5)}
    for qs in quarters:
        qi = idx.searchsorted(qs); lo_ = idx.searchsorted(qs - pd.DateOffset(years=5)); qe = idx.searchsorted(qs + pd.DateOffset(months=3))
        m = (TR[:, 3] < qi) & (TR[:, 2] >= lo_)
        if m.sum() < 3000: continue
        mdl = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.02, num_leaves=15, min_child_samples=100, subsample=0.7,
                                 subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, n_jobs=1, verbose=-1,
                                 random_state=int(sys.argv[2])).fit(Xt[m], yt[m])
        sel = (ci >= qi) & (ci < qe)
        if sel.any():
            pc[sel] = mdl.predict_proba(Xc[sel])[:, 1]
            ptr = mdl.predict_proba(Xt[m][-4000:])[:, 1]
            for q in thr: thr[q][sel] = np.quantile(ptr, q)
    res[cal] = (pc, thr)
out = []
for cal in (None, 0, 1):
    for q in ((None,) if cal is None else (0.2, 0.3, 0.4, 0.5)):
        if cal is None:
            lvx = lv
        else:
            pc, thr = res[cal]
            bad = ~np.isnan(pc) & (pc < thr[q])
            badidx = idx[ci[bad]]
            lvx = [x.where(~x.index.isin(badidx), 0) for x in lv]
        T = sim_exit.simulate(c, df, A, lvx[0], pip, lvx)
        m = L.metrics(T); me = engine.business_days_left(T.entry_time) < 5
        m.update(variant="V1" if cal is None else f"meta-label {'s kal.' if cal else 'bez kal.'} spodnych {int(q*100)} % von",
                 seed=tag, me_n=int(me.sum()), me_pips=float((T.net_pips[me] - .5).sum())); out.append(m)
pd.DataFrame(out).to_csv(f"{W}/mlab_{tag}.csv", index=False)
print(tag, "hotovo", round(time.time() - t0), file=sys.stderr)
