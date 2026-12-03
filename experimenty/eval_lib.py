"""Spolocne funkcie: filtre (gates) a metriky."""
import numpy as np, pandas as pd
from config import cfg
import report
w = cfg.signal_window
COST = 0.5
DEV_YEARS, HOLD_YEARS = [2018, 2019, 2020, 2021], [2022, 2023, 2024, 2025, 2026]

def rel(p): return p - p.rolling(w, min_periods=w // 4).median().shift(1)

def top(p, q):
    s = rel(p)
    if q == 0.5: return s > 0
    return s > s.rolling(w, min_periods=w // 4).quantile(1 - q).shift(1)

def bottom(p, q):
    s = rel(p); return s < s.rolling(w, min_periods=w // 4).quantile(q).shift(1)

def masks(P):
    T_ = pd.Series(True, index=P.index)
    SG = {"-": T_, "ziadne shorty": ~T_, "sw5>med": top(P.sw5, .5), "sw5 top40": top(P.sw5, .4),
          "sw5 top30": top(P.sw5, .3), "sw2>med": top(P.sw2, .5), "sw2 top30": top(P.sw2, .3),
          "sw5&sw2>med": top(P.sw5, .5) & top(P.sw2, .5)}
    LG = {"-": T_, "lw5>med": top(P.lw5, .5), "lw5 top70": top(P.lw5, .7), "lw2>med": top(P.lw2, .5)}
    DBL, DBS = {"-": T_}, {"-": T_}
    for k in ("d1_5", "d1_2"):
        DBL[f"{k} suhlas"], DBS[f"{k} suhlas"] = rel(P[k]) > 0, rel(P[k]) < 0
        DBL[f"{k} veto"], DBS[f"{k} veto"] = ~bottom(P[k], .3), ~top(P[k], .3)
    return SG, LG, DBL, DBS

_cache = {}
def gated(P, base, sg, lg, db, npos, extra=None):
    if id(P) not in _cache: _cache.clear(); _cache[id(P)] = masks(P)
    SG, LG, DBL, DBS = _cache[id(P)]
    ex = extra if extra is not None else pd.Series(True, index=P.index)
    lok = (LG[lg] & DBL[db] & ex).fillna(False).values; sok = (SG[sg] & DBS[db] & ex).fillna(False).values
    return [x.where(~(((x == 1).values & ~lok) | ((x == -1).values & ~sok)), 0).astype(int) for x in base[:npos]]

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
