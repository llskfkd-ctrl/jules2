"""ML model vystupu: pre otvoreny obchod na open sviecky k predpoveda zostavajuci zisk (pipy) do prirodzeneho
vystupu (SL/TP/22:00/48 sviec). Vystup, ked predikcia < -thr. Walk-forward po stvrtrokoch, okno 5 rokov.
Ucenie na vsetkych signaloch SIGNAL_Q=0.3 bez filtrov (nezavisle od knihy obchodov).
python exitml.py <P> <htf> <tag>"""
import sys, os, time; W = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, W)
import numpy as np, pandas as pd, lightgbm as lgb, itertools, pickle
import v1, sim_exit, engine, eval_lib as L
G = v1.load(sys.argv[1], sys.argv[2]); tag = sys.argv[3]
c, lv = v1.levels(G)
df, A, pip, P, X = G["df"], G["A"], G["pip"], G["P"], G["X"]
idx = df.index; n = len(df)
o, h, l = df.open.values, df.high.values, df.low.values
spr = df.spread_pips.values; ask_add = spr * pip; a = A.values
hours = idx.hour.values; flat = np.isin(hours, c.flat_hours); H = c.exit_bars
tz = engine.d1_trend_z(c, df).values
Xv = X.reindex(idx).values.astype(np.float32)
def R(s): return s.reindex(idx).values
mtfc = [k for k in P.columns if k.startswith("mtf|")]
PF = np.c_[R(L.rel(P["lgbm"])), R(L.rel(P["lgbm@H4"])), R(L.rel(P[mtfc].mean(axis=1))),
           R(L.rel(P[[f"h_{k}" for k in ("d1", "w", "m", "q", "y")]].mean(axis=1)))]
LW, SW = R(L.rel(P.lw5)), R(L.rel(P.sw5))
# hodin do 22:00 (vystup roll)
mins_to_roll = ((c.ROLLOVER_CLOSE_HOUR * 60 - (hours * 60 + idx.minute.values)) % (24 * 60)).astype(np.float32)

def path(e, s, i):
    entry = o[e]; sd, td = c.sl_dist(a[i], pip), c.tp_dist(a[i], pip)
    SL, TP = entry - s * sd, entry + s * td
    for k in range(e, min(e + H, n)):
        if k > e and flat[k]: return o[k], k, "roll", SL, TP
        q = ask_add[k]
        if (s > 0 and l[k] <= SL) or (s < 0 and h[k] + q >= SL):
            return (min(SL, o[k]) if s > 0 else max(SL, o[k] + q) - q), k, "SL", SL, TP
        if (s > 0 and h[k] >= TP) or (s < 0 and l[k] + q <= TP):
            return (TP if s > 0 else TP - q), k, "TP", SL, TP
    if e + H >= n: return None
    return o[e + H], e + H, "cas", SL, TP

NF = None
def feats(e, s, i, k_last, SL, TP):
    ks = np.arange(e + 1, k_last + 1)
    entry, ai = o[e], a[i]
    hi = np.maximum.accumulate(h[e:k_last]); lo = np.minimum.accumulate(l[e:k_last])
    mfe = (hi - entry if s > 0 else entry - lo) / ai; mae = (entry - lo if s > 0 else hi - entry) / ai
    un = s * (o[ks] - entry) / ai
    st = np.c_[np.full(len(ks), s), ks - e, un, mfe, mae, s * (o[ks] - SL) / ai, s * (TP - o[ks]) / ai,
               mins_to_roll[ks], np.full(len(ks), ai / pip), PF[ks - 1] * s, np.repeat(PF[i][None, :], len(ks), 0) * s, (PF[ks - 1] - PF[i]) * s,
               (LW if s > 0 else SW)[ks - 1], np.full(len(ks), (LW if s > 0 else SW)[i]), np.full(len(ks), tz[i] * s)]
    return ks, np.c_[Xv[ks - 1], st].astype(np.float32)

if __name__ == "__main__":
    t0 = time.time()
    c2, lv2 = v1.levels(G, sq=0.3, meta=False, daily=False)
    sig = lv2[0]; pos = idx.get_indexer(sig.index); sv = sig.values
    rows_X, rows_y, rows_t, rows_x = [], [], [], []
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
        rows_X.append(F[::2]); rows_y.append((s * (x - o[ks]) / pip)[::2]); rows_t.append(np.full(len(ks[::2]), e)); rows_x.append(np.full(len(ks[::2]), j))
    Xtr = np.vstack(rows_X); ytr = np.clip(np.concatenate(rows_y), -60, 120)
    te = np.concatenate(rows_t); tj = np.concatenate(rows_x)
    print(tag, "riadky", Xtr.shape, round(time.time() - t0), "s", file=sys.stderr)
    first = G["first"]; quarters = pd.date_range("2018-01-01", idx[-1], freq="QS")
    models = {}
    for qs in quarters:
        qi = idx.searchsorted(qs); lo_ = idx.searchsorted(qs - pd.DateOffset(years=5))
        m = (tj < qi) & (te >= lo_)
        if m.sum() < 20000: continue
        mdl = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=300,
                                subsample=0.7, subsample_freq=1, colsample_bytree=0.7, n_jobs=1, verbose=-1, random_state=int(sys.argv[2]))
        mdl.fit(Xtr[m], ytr[m]); models[qs] = mdl
    print(tag, "modely", len(models), round(time.time() - t0), "s", file=sys.stderr)
    qkeys = np.array(list(models.keys()), dtype="datetime64[ns]")
    cache = {}
    def preds(e, s, i, k_last):
        key = (e, s)
        if key not in cache:
            qpos = np.searchsorted(qkeys, np.datetime64(idx[e]), side="right") - 1
            if qpos < 0: cache[key] = None
            else:
                sd, td = c.sl_dist(a[i], pip), c.tp_dist(a[i], pip)
                ks, F = feats(e, s, i, min(e + H, n - 1), o[e] - s * sd, o[e] + s * td)
                cache[key] = models[pd.Timestamp(qkeys[qpos])].predict(F)
        return cache[key]
    def mk(thr, minb):
        def f(e, s, entry, i, kl):
            p = preds(e, s, i, kl)
            if p is None: return None
            p = p[:kl - e]; z = p < -thr; z[:minb - 1] = False
            r = np.where(z)[0]
            return e + 1 + r[0] if len(r) else None
        return f
    out = []
    for thr, minb in [(None, None)] + list(itertools.product((0, 3, 6, 10, 15), (1, 4, 8))):
        T = sim_exit.simulate(c, df, A, lv[0], pip, lv, exit_fn=None if thr is None else mk(thr, minb))
        m = L.metrics(T); m.update(variant="-" if thr is None else f"ml thr{thr} min{minb}", seed=tag,
                                   model_exits=int((T.reason == "model").sum())); out.append(m)
    pd.DataFrame(out).to_csv(f"{W}/exitml_{tag}.csv", index=False)
    pickle.dump(models, open(f"{W}/exitmodels_{tag}.pkl", "wb"))
    print(tag, "hotovo", round(time.time() - t0), "s", file=sys.stderr)
