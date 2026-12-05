"""Nacita P2 subor a pripravi signaly konfiguracie V1 (alebo inej) pre sim_exit."""
import os, sys, copy, pickle
W = os.path.dirname(os.path.abspath(__file__)); os.environ["ENV_FILE"] = f"{W}/base.env"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd

def load(pfile, hseed):
    d = pickle.load(open(f"{W}/{pfile}", "rb"))
    import config
    for kv in d["overrides"]:
        k, v = kv.split("=", 1); os.environ[k] = v
    cfg = config.Config(); config.cfg = cfg
    import engine, main
    main.cfg = cfg
    df, pip, _ = main.load_data(); X, A = engine.make_features(df)
    P = d["P"]; H = pickle.load(open(f"{W}/htf_{hseed}.pkl", "rb")); day = P.index.normalize()
    for k in H: P["h_" + k] = H[k].reindex(day).values
    return dict(cfg=cfg, df=df, pip=pip, X=X, A=A, P=P, first=d["first"], trades=d["trades"])

SCHED = {"tvoj": [1, .5, 1, .5, 1, .5, 1], "rovnomerny": [1] * 7, "klesajuci": [1, .8, .6, .5, .4, .35, .3]}

def levels(G, sq=0.6, mq=0.3, sched="tvoj", meta=True, daily=True, npos=7):
    import engine, eval_lib as L
    cfg, P, A = G["cfg"], G["P"], G["A"]
    c = copy.copy(cfg); c.SIGNAL_Q, c.MTF_Q = sq, mq; c.PYRAMID_Q_SCHEDULE = SCHED[sched][:npos]; c.MAX_POSITIONS = npos
    rank = engine.volatility_rank(c, A)
    base = [engine.apply_vol_filter(c, x, rank) for x in engine.level_signals(c, P)]
    T_ = pd.Series(True, index=P.index)
    avg = L.rel(P[[f"h_{k}" for k in ("d1", "w", "m", "q", "y")]].mean(axis=1))
    dl, ds = ((avg > 0) | avg.isna(), (avg < 0) | avg.isna()) if daily else (T_, T_)
    lok = ((L.top(P.lw5, .5) if meta else T_) & dl).fillna(False).values
    sok = ((L.top(P.sw5, .3) if meta else T_) & ds).fillna(False).values
    lv = [x.where(~(((x == 1).values & ~lok) | ((x == -1).values & ~sok)), 0).astype(int) for x in base[:npos]]
    lv = [x[x.index >= G["first"]] for x in lv]
    return c, lv
