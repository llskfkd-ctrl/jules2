"""Rovnake vystupy ako exitml/rules, ale miesto po predcasnom vystupe ostava obsadene do prirodzeneho konca
(izoluje ucinok samotneho vystupu od ucinku novych vstupov). python exitml_block.py <P> <htf> <tag>"""
import sys, os, pickle, itertools
import numpy as np, pandas as pd
import exitml as X_
from exitml import *
models = pickle.load(open(f"{W}/exitmodels_{tag}.pkl", "rb"))
qkeys = np.array(list(models.keys()), dtype="datetime64[ns]"); cache = {}
def preds(e, s, i):
    if (e, s) not in cache:
        qpos = np.searchsorted(qkeys, np.datetime64(idx[e]), side="right") - 1
        if qpos < 0: cache[(e, s)] = None
        else:
            sd, td = c.sl_dist(a[i], pip), c.tp_dist(a[i], pip)
            ks, F = feats(e, s, i, min(e + H, n - 1), o[e] - s * sd, o[e] + s * td)
            cache[(e, s)] = models[pd.Timestamp(qkeys[qpos])].predict(F)
    return cache[(e, s)]
def mk(thr, minb):
    def f(e, s, entry, i, kl):
        p = preds(e, s, i)
        if p is None: return None
        p = p[:kl - e]; z = p < -thr; z[:minb - 1] = False; r = np.where(z)[0]
        return e + 1 + r[0] if len(r) else None
    return f
def stale(N, thr):
    def f(e, s, entry, i, kl):
        k = e + N
        if k <= kl and s * (o[k] - entry) / a[i] < thr: return k
    return f
out = []
V = {"-": None}
for thr, minb in itertools.product((0, 6, 10, 15), (4,)): V[f"ml thr{thr} min{minb}"] = mk(thr, minb)
for N in (8, 16, 32): V[f"stale {N} 0.0"] = stale(N, 0.0)
for k, fn in V.items():
    T = sim_exit.simulate(c, df, A, lv[0], pip, lv, exit_fn=fn, block_slot=True)
    m = L.metrics(T); m.update(variant=k + " (blok)", seed=tag, model_exits=int((T.reason == "model").sum())); out.append(m)
pd.DataFrame(out).to_csv(f"{W}/exitmlB_{tag}.csv", index=False)
