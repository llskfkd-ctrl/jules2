"""Model 'zober zisk': iba ked je obchod v zisku aspon MINP x ATR. Klasifikator: skonci obchod horsie nez teraz?
Vystup ak P > thr. Walk-forward po stvrtrokoch, okno 5 rokov. Pouziva funkcie z exitml.py.
python exitprofit.py <P> <htf> <tag>"""
import sys, os
import numpy as np, pandas as pd, lightgbm as lgb, itertools, time
from exitml import *
t0 = time.time()
c2, lv2 = v1.levels(G, sq=0.3, meta=False, daily=False)
sig = lv2[0]; pos = idx.get_indexer(sig.index); sv = sig.values
RX, RY, RE, RJ = [], [], [], []
for t in np.where(sv != 0)[0]:
    i, s = pos[t], sv[t]; e = i + 1
    if e >= n or spr[e] > c.MAX_SPREAD_PIPS or flat[e] or hours[e] > c.LAST_ENTRY_HOUR: continue
    if engine.trend_blocks(c, tz[i], s): continue
    r = path(e, s, i)
    if r is None: continue
    x, j, reason, SL, TP = r
    k_last = j if reason in ("SL", "TP") else j - 1
    if k_last <= e: continue
    ks, F = feats(e, s, i, k_last, SL, TP)
    m = F[:, Xv.shape[1] + 2] >= 0.5                  # unrealized >= 0.5 ATR
    if not m.any(): continue
    RX.append(F[m]); RY.append((s * (x - o[ks[m]]) < 0).astype(int)); RE.append(np.full(m.sum(), e)); RJ.append(np.full(m.sum(), j))
Xtr, ytr, te, tj = np.vstack(RX), np.concatenate(RY), np.concatenate(RE), np.concatenate(RJ)
print(tag, "riadky", Xtr.shape, "podiel 'vrati sa':", ytr.mean().round(3), file=sys.stderr)
models = {}
for qs in pd.date_range("2018-01-01", idx[-1], freq="QS"):
    qi = idx.searchsorted(qs); lo_ = idx.searchsorted(qs - pd.DateOffset(years=5))
    m = (tj < qi) & (te >= lo_)
    if m.sum() < 10000: continue
    models[qs] = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=200, subsample=0.7,
        subsample_freq=1, colsample_bytree=0.7, n_jobs=1, verbose=-1, random_state=int(sys.argv[2])).fit(Xtr[m], ytr[m])
qkeys = np.array(list(models.keys()), dtype="datetime64[ns]"); cache = {}
def preds(e, s, i):
    if (e, s) not in cache:
        qp = np.searchsorted(qkeys, np.datetime64(idx[e]), side="right") - 1
        if qp < 0: cache[(e, s)] = None
        else:
            sd, td = c.sl_dist(a[i], pip), c.tp_dist(a[i], pip)
            ks, F = feats(e, s, i, min(e + H, n - 1), o[e] - s * sd, o[e] + s * td)
            p = models[pd.Timestamp(qkeys[qp])].predict_proba(F)[:, 1]
            p[F[:, Xv.shape[1] + 2] < 0.5] = 0
            cache[(e, s)] = p
    return cache[(e, s)]
def mk(thr):
    def f(e, s, entry, i, kl):
        p = preds(e, s, i)
        if p is None: return None
        r = np.where(p[:kl - e] > thr)[0]
        return e + 1 + r[0] if len(r) else None
    return f
out = []
for thr in (None, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8):
    T = sim_exit.simulate(c, df, A, lv[0], pip, lv, exit_fn=None if thr is None else mk(thr))
    mm = L.metrics(T); mm.update(variant="-" if thr is None else f"zisk P>{thr}", seed=tag, model_exits=int((T.reason == "model").sum()))
    mm["model_mean"] = float((T.net_pips[T.reason == "model"]).mean()) if mm["model_exits"] else np.nan
    out.append(mm)
pd.DataFrame(out).to_csv(f"{W}/exitprofit_{tag}.csv", index=False)
print(tag, "hotovo", round(time.time() - t0), file=sys.stderr)
