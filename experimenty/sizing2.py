"""Velkost podla suctu istoty modelov - kauzalny prah: tretinovy kvantil skore na svieckach so signalom (uroven 0)
za predoslych WIN sviecok (dostupne aj v live). Vysledok vazeny, priemerna velkost normalizovana na 1."""
import sys, os; W = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, W)
import numpy as np, pandas as pd, v1, sim_exit, eval_lib as L
def maxdd(x):
    e = np.r_[0, np.cumsum(x)]; return float((np.maximum.accumulate(e) - e).max())
res = {}
for s in (0, 1, 2):
    G = v1.load(f"P2_b{s}.pkl", s); c, lv = v1.levels(G); P = G["P"]
    T = sim_exit.simulate(c, G["df"], G["A"], lv[0], G["pip"], lv).sort_values("exit_time").reset_index(drop=True)
    w = c.signal_window
    def pr(x): return x.rolling(w * 4, min_periods=500).rank(pct=True).shift(1)
    mt = [k for k in P.columns if k.startswith("mtf|")]
    U = {k: pr(L.rel(v)) for k, v in {"lgbm": P.lgbm, "h4": P["lgbm@H4"], "mtf": P[mt].mean(axis=1),
         "d5": P[[f"h_{k}" for k in ("d1", "w", "m", "q", "y")]].mean(axis=1)}.items()}
    ml, ms = pr(L.rel(P.lw5)), pr(L.rel(P.sw5))
    longS = ml + U["lgbm"] + U["h4"] + U["mtf"] + U["d5"]
    shortS = ms + (1 - U["lgbm"]) + (1 - U["h4"]) + (1 - U["mtf"]) + (1 - U["d5"])
    sig0 = lv[0].reindex(P.index).fillna(0)
    score_sig = pd.Series(np.where(sig0 > 0, longS, np.where(sig0 < 0, shortS, np.nan)), index=P.index)
    i = T.e.values - 1; tix = G["df"].index[i]
    sc = np.where(T.dir.values > 0, longS.reindex(tix).values, shortS.reindex(tix).values)
    x = T.net_pips.values - .5; dv = (T.entry_time < "2022").values
    for WIN in (2, 4, 8):
        q = score_sig.rolling(w * WIN, min_periods=200).quantile(1 / 3).shift(1).reindex(tix).values
        for lowf in (0.5, 0.0):
            wt = np.where(sc < q, lowf, 1.0); wt = wt / wt.mean()
            y = pd.Series(x * wt).groupby(T.exit_time.dt.year.values).sum()
            res.setdefault(f"okno {WIN}x, dolna tretina {lowf}x", []).append(((x * wt).sum(), (x * wt)[dv].sum(), maxdd(x * wt), (y < 0).sum(), y.min(), (sc < q).mean()))
    y = pd.Series(x).groupby(T.exit_time.dt.year.values).sum()
    res.setdefault("rovnako", []).append((x.sum(), x[dv].sum(), maxdd(x), (y < 0).sum(), y.min(), 0))
for k, r in res.items():
    r = np.array(r)
    print(f"{k:32s} pipy min {r[:,0].min():6.0f} | pred 2022 min {r[:,1].min():5.0f} | DD max {r[:,2].max():5.0f} | pomer min {(r[:,0]/r[:,2]).min():5.2f} | strat.roky {int(r[:,3].max())} | najhorsi rok {r[:,4].min():5.0f} | podiel malych {r[:,5].mean():.2f}")
