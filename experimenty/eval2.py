"""Mriezka filtrov nad ulozenymi predikciami. python eval2.py P2_b0.pkl P2_b1.pkl -> grid.csv"""
import os, sys, copy, pickle, itertools, time
W = os.path.dirname(os.path.abspath(__file__)); os.environ["ENV_FILE"] = f"{W}/base.env"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from config import cfg
import engine, main, report
df, pip, _ = main.load_data()
_, A = engine.make_features(df)
rank = engine.volatility_rank(cfg, A)
w = cfg.signal_window
COST = 0.5
DEV_YEARS, HOLD_YEARS = [2018, 2019, 2020, 2021], [2022, 2023, 2024, 2025, 2026]

def rel(p):
    return p - p.rolling(w, min_periods=w // 4).median().shift(1)

def top(p, q):
    """horny podiel q vlastneho nedavneho rozdelenia (q=0.5 = nad medianom)"""
    s = rel(p)
    if q == 0.5: return s > 0
    return s > s.rolling(w, min_periods=w // 4).quantile(1 - q).shift(1)

def bottom(p, q):
    s = rel(p)
    return s < s.rolling(w, min_periods=w // 4).quantile(q).shift(1)

def pf(x): return float(x[x > 0].sum() / -x[x < 0].sum()) if (x < 0).any() else np.nan

def maxdd(x):
    e = np.r_[0, np.cumsum(x)]; return float((np.maximum.accumulate(e) - e).max())

def metrics(T):
    T = T.sort_values("exit_time"); y = T.exit_time.dt.year
    out = dict(n=len(T))
    for c in (0.0, COST):
        x = T.net_pips - c; k = "" if c == 0 else "_c"
        dv, hd = T.entry_time < "2022", T.entry_time >= "2022"
        out.update({f"dev_pf{k}": pf(x[dv]), f"dev_pips{k}": x[dv].sum(), f"hold_pf{k}": pf(x[hd]),
                    f"hold_pips{k}": x[hd].sum(), f"dd{k}": maxdd(x.values)})
        yr = x.groupby(y).sum()
        for yy in DEV_YEARS + HOLD_YEARS: out[f"y{yy}{k}"] = float(yr.get(yy, 0.0))
        out[f"dev_lose{k}"] = int(sum(yr.get(yy, 0) < 0 for yy in DEV_YEARS))
        out[f"hold_lose{k}"] = int(sum(yr.get(yy, 0) < 0 for yy in HOLD_YEARS))
    out["dev_t"] = report.t_stat(T[T.entry_time < "2022"], True)
    out["short_share"] = float((T.dir < 0).mean())
    return out

rows = []
for f in sys.argv[1:]:
    t0 = time.time()
    d = pickle.load(open(f"{W}/{f}", "rb")); P, first = d["P"], d["first"]
    base = [engine.apply_vol_filter(cfg, x, rank) for x in engine.level_signals(cfg, P)]
    rng = np.random.default_rng(7)
    rnd = pd.Series(rng.random(len(P)) < 0.5, index=P.index)
    T_ = pd.Series(True, index=P.index); F_ = ~T_
    SG = {"-": T_, "ziadne shorty": F_, "sw5>med": top(P.sw5, .5), "sw5 top40": top(P.sw5, .4), "sw5 top30": top(P.sw5, .3),
          "sw2>med": top(P.sw2, .5), "sw2 top30": top(P.sw2, .3), "sw5&sw2>med": top(P.sw5, .5) & top(P.sw2, .5),
          "nahodne 50%": rnd}
    LG = {"-": T_, "lw5>med": top(P.lw5, .5), "lw5 top70": top(P.lw5, .7), "lw2>med": top(P.lw2, .5), "nahodne 50%": rnd}
    DBL, DBS = {}, {}
    DBL["-"] = DBS["-"] = T_
    for k in ("d1_5", "d1_2"):
        DBL[f"{k} suhlas"], DBS[f"{k} suhlas"] = rel(P[k]) > 0, rel(P[k]) < 0
        DBL[f"{k} veto"], DBS[f"{k} veto"] = ~bottom(P[k], .3), ~top(P[k], .3)
    for (sg, sm), (lg, lm), db, npos in itertools.product(SG.items(), LG.items(), DBL, (7, 5, 3)):
        lok = (lm & DBL[db]).fillna(False).values; sok = (sm & DBS[db]).fillna(False).values
        lv = [x.where(~(((x == 1).values & ~lok) | ((x == -1).values & ~sok)), 0).astype(int) for x in base[:npos]]
        c = copy.copy(cfg); c.MAX_POSITIONS = npos; c.PYRAMID_Q_SCHEDULE = cfg.PYRAMID_Q_SCHEDULE[:npos]
        sig = lv[0][lv[0].index >= first]
        T = engine.simulate(c, df, A, sig, pip, None, lv)
        rows.append(dict(seed=f, short=sg, long=lg, daily=db, pos=npos, **metrics(T)))
        if os.environ.get("SMOKE") and len(rows) >= 3: break
    print(f, "hotovo", round(time.time() - t0), "s", file=sys.stderr)
pd.DataFrame(rows).to_csv(f"{W}/grid_{os.environ.get("OUT","x")}.csv", index=False)
