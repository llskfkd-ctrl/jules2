"""Pravidlove predcasne vystupy nad V1. python rules.py <P> <htf> <tag>"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, copy, itertools
import v1, sim_exit, engine, eval_lib as L
G = v1.load(sys.argv[1], sys.argv[2]); tag = sys.argv[3]
c, lv = v1.levels(G)
df, A, pip, P = G["df"], G["A"], G["pip"], G["P"]
o, a = df.open.values, A.values
idx = df.index
# surovy opacny signal (bez meta/denneho filtra) na sviecke k-1
c0 = copy.copy(c); raw = engine.level_signals(c0, P)[0].reindex(idx).fillna(0).values
c1 = copy.copy(c); c1.SIGNAL_Q, c1.MTF_Q = 0.3, 0.3; raw3 = engine.level_signals(c1, P)[0].reindex(idx).fillna(0).values
sc = (L.rel(P["lgbm"]) + L.rel(P["lgbm@H4"])).reindex(idx).fillna(0).values
scq = pd.Series(np.abs(sc)).rolling(c.signal_window, min_periods=100).quantile(0.7).shift(1).fillna(1).values
def stale(N, thr):
    def f(e, s, entry, i, kl):
        k = e + N
        if k <= kl and s * (o[k] - entry) / a[i] < thr: return k
    return f
def flip(arr):
    def f(e, s, entry, i, kl):
        r = np.where(arr[e:kl] == -s)[0]          # signal na sviecke e..kl-1 -> vystup na open nasledujucej
        if len(r): return e + 1 + r[0]
    return f
def score(minbars):
    def f(e, s, entry, i, kl):
        z = s * sc[e:kl] < -scq[e:kl]; z[:max(0, minbars - 1)] = False
        r = np.where(z)[0]
        if len(r): return e + 1 + r[0]
    return f
V = {"-": (None, None)}
for b, lk in [(1.0, 0.0), (1.5, 0.0), (2.0, 0.0), (1.5, 0.3), (2.5, 0.5)]: V[f"BE {b} lock {lk}"] = (None, dict(be=b, be_lock=lk))
for tr in (1.5, 2.0, 3.0, 4.0): V[f"trail {tr}"] = (None, dict(trail=tr))
for N, th in itertools.product((8, 16, 24, 32), (-0.5, 0.0, 0.3)): V[f"stale {N} {th}"] = (stale(N, th), None)
V["flip raw SQ.6"] = (flip(raw), None); V["flip raw SQ.3"] = (flip(raw3), None)
V["score>q70 opac."] = (score(1), None); V["score>q70 opac. od 4"] = (score(4), None)
rows = []
for k, (fn, ru) in V.items():
    T = sim_exit.simulate(c, df, A, lv[0], pip, lv, exit_fn=fn, rule=ru)
    m = L.metrics(T); m.update(variant=k, seed=tag, model_exits=int((T.reason == "model").sum())); rows.append(m)
pd.DataFrame(rows).to_csv(f"{os.path.dirname(os.path.abspath(__file__))}/rules_{tag}.csv", index=False)
