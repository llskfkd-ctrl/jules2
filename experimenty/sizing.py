"""Velkost pozicie podla istoty modelov: priemerny zisk V1 obchodov podla tercilov skore (pred 2022 / od 2022)."""
import sys, os; W = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, W)
import numpy as np, pandas as pd
import v1, sim_exit, eval_lib as L
out = []
for s in (0, 1, 2):
    G = v1.load(f"P2_b{s}.pkl", s); c, lv = v1.levels(G); P, idx = G["P"], G["df"].index
    T = sim_exit.simulate(c, G["df"], G["A"], lv[0], G["pip"], lv)
    i = T.e.values - 1; d = T.dir.values
    def R(x): return x.reindex(idx).values[i]
    def pr(x):   # percentil voci poslednym hodnotam (bez buducnosti)
        return x.rolling(c.signal_window * 4, min_periods=500).rank(pct=True).shift(1)
    mt = [k for k in P.columns if k.startswith("mtf|")]
    S = {"meta": np.where(d > 0, R(pr(L.rel(P.lw5))), R(pr(L.rel(P.sw5)))),
         "lgbm": np.where(d > 0, R(pr(L.rel(P.lgbm))), 1 - R(pr(L.rel(P.lgbm)))),
         "lgbmH4": np.where(d > 0, R(pr(L.rel(P["lgbm@H4"]))), 1 - R(pr(L.rel(P["lgbm@H4"])))),
         "mtf": np.where(d > 0, R(pr(L.rel(P[mt].mean(axis=1)))), 1 - R(pr(L.rel(P[mt].mean(axis=1))))),
         "denny5": np.where(d > 0, R(pr(L.rel(P[[f"h_{k}" for k in ("d1","w","m","q","y")]].mean(axis=1)))),
                            1 - R(pr(L.rel(P[[f"h_{k}" for k in ("d1","w","m","q","y")]].mean(axis=1)))))}
    S["sucet"] = sum(S[k] for k in ("meta", "lgbm", "lgbmH4", "mtf", "denny5"))
    T["net_c"] = T.net_pips - 0.5
    for k, v in S.items():
        for per, m in (("dev", T.entry_time < "2022"), ("hold", T.entry_time >= "2022")):
            vv = v[m.values]; q = np.nanquantile(v[(T.entry_time < "2022").values], [1/3, 2/3])
            b = np.digitize(vv, q)
            for bb in range(3):
                out.append(dict(seed=s, score=k, per=per, tercil=bb, n=int((b == bb).sum()), mean=T.net_c[m].values[b == bb].mean()))
    T.assign(**{f"s_{k}": v for k, v in S.items()}).to_pickle(f"{W}/v1trades_b{s}.pkl")
O = pd.DataFrame(out)
print(O.pivot_table(index=["score", "per"], columns=["tercil", "seed"], values="mean").round(2).to_string())
