"""Hladanie nastaveni: max pipy a min. stratovych mesiacov. python gs.py <seed> <stage> [hodnoty z JSON pre stage 2]
Metriky s nakladom 0.5 pip/obchod, pipy vazene lotom (CONF_LOW_LOT) a normalizovane na priemernu velkost 1."""
import sys, os, copy, json, itertools, time; W = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, W)
import numpy as np, pandas as pd, v1, engine, bias, eval_lib as L, pickle
s = int(sys.argv[1]); stage = sys.argv[2] if len(sys.argv) > 2 else '-'
G = v1.load(f"P2_b{s}.pkl", s); P = G["P"]; df, A, pip = G["df"], G["A"], G["pip"]
P["meta_l"], P["meta_s"] = P.lw5, P.sw5
P["daily_bias"] = P[[f"h_{k}" for k in ("d1", "w", "m", "q", "y")]].mean(axis=1)
pm = f"{W}/patm_{s}.pkl"
if os.path.exists(pm):
    M = pickle.load(open(pm, "rb")).reindex(P.index); P["pl"], P["ps"] = M.pl.values, M.ps.values
cfg0 = G["cfg"]; rank = engine.volatility_rank(cfg0, A)
SCHED = {"tvoj": [1, .5, 1, .5, 1, .5, 1], "rovnomerny": [1] * 7, "klesajuci": [1, .8, .6, .5, .4, .35, .3]}
_lv = {}
def base_levels(sq, mq, sched, npos):
    k = (sq, mq, sched, npos)
    if k not in _lv:
        c = copy.copy(cfg0); c.SIGNAL_Q, c.MTF_Q, c.MAX_POSITIONS = sq, mq, npos; c.PYRAMID_Q_SCHEDULE = SCHED[sched][:npos]
        _lv[k] = (c, engine.level_signals(c, P))
    return _lv[k]
T_ = pd.Series(True, index=P.index)
def gate(c, lv, ms, ml, daily, pat):
    lok, sok = T_.copy(), T_.copy()
    if ms < 1: sok &= bias._top(c, P.meta_s, ms).fillna(False)
    if ml < 1: lok &= bias._top(c, P.meta_l, ml).fillna(False)
    if daily:
        r = bias._rel(c, P.daily_bias); lok &= (r > 0) | r.isna(); sok &= (r < 0) | r.isna()
    if pat != "-" and "pl" in P:
        q = {"pat>med": 0.5, "pat top70": 0.7, "pat top50s": None}[pat]
        if q: lok &= bias._top(c, P.pl, q).fillna(False); sok &= bias._top(c, P.ps, q).fillna(False)
        else: sok &= bias._top(c, P.ps, 0.5).fillna(False)
    out = []
    for x in lv:
        bad = ((x.values == 1) & ~lok.values) | ((x.values == -1) & ~sok.values)
        out.append(engine.apply_vol_filter(c, x.where(~bad, 0).astype(int), rank))
    first = G["first"]
    return [x[x.index >= first] for x in out]
def conf_low(c, lv0, withpat):
    PP = P if withpat and "pl" in P else P.drop(columns=[k for k in ("pl", "ps") if k in P])
    low = bias.confidence_low(c, PP, lv0)
    if withpat and "pl" in P:   # pridat patternovy model do suctu istoty
        w = c.signal_window
        pr = lambda x: bias._rel(c, x).rolling(w, min_periods=w // 4).rank(pct=True).shift(1)
        U = [pr(P[n]) for n in c.MODELS] + [pr(P[[k for k in P.columns if k.startswith("mtf|")]].mean(axis=1)), pr(P.daily_bias)]
        Uc = pd.concat(U, axis=1); lS = Uc.sum(axis=1) + pr(P.meta_l) + pr(P.pl); sS = (1 - Uc).sum(axis=1) + pr(P.meta_s) + pr(P.ps)
        sg = lv0.reindex(P.index).fillna(0).values
        sc = pd.Series(np.where(sg > 0, lS, np.where(sg < 0, sS, np.nan)), index=P.index)
        low = (sc < sc.rolling(w, min_periods=50).quantile(c.CONF_LOW_Q).shift(1)).fillna(False)
    return low
def run(sq, mq, sched, npos, ms, ml, daily, pat, me, cl, cpat=False):
    c, lv = base_levels(sq, mq, sched, npos)
    c = copy.copy(c); c.SKIP_MONTH_END_DAYS, c.CONF_LOW_LOT = me, cl
    lv = gate(c, lv, ms, ml, daily, pat)
    low = conf_low(c, lv[0], cpat) if cl != 1 else None
    T = engine.simulate(c, df, A, lv[0], pip, None, lv, low)
    w = (T.lot_mult / T.lot_mult.mean()).values
    x = (T.net_pips.values - 0.5) * w
    T = T.assign(x=x).sort_values("exit_time")
    mo = T.groupby(T.exit_time.dt.to_period("M")).x.sum()
    mo = mo.reindex(pd.period_range("2018-01", "2026-11", freq="M"), fill_value=0.0)
    yr = T.groupby(T.exit_time.dt.year).x.sum()
    return dict(seed=s, sq=sq, mq=mq, sched=sched, pos=npos, meta_s=ms, meta_l=ml, daily=daily, pat=pat, me=me, conf=cl, cpat=cpat,
                n=len(T), pips=float(T.x[T.entry_time >= "2018"].sum()), dd=L.maxdd(T.x.values), lose_m=int((mo < 0).sum()),
                worst_m=float(mo.min()), lose_y=int((yr.reindex(range(2018, 2027), fill_value=0) < 0).sum()),
                **{f"y{y}": float(yr.get(y, 0)) for y in range(2018, 2027)})
if __name__ == '__main__':
    rows = []; t0 = time.time()
    if stage == "1":
        for sq, mq, sched, npos, ms, ml, daily in itertools.product((0.5, 0.6, 0.7), (0.2, 0.3, 0.4), ("tvoj", "rovnomerny"), (5, 7),
                                                                  (0.2, 0.3, 0.5), (0.5, 0.7, 1.0), (True, False)):
            rows.append(run(sq, mq, sched, npos, ms, ml, daily, "-", 5, 0.5))
    else:
        base = json.loads(sys.argv[3])
        for cfgs in base:
            for me, cl, pat, cpat in itertools.product((0, 3, 4, 5, 6), (1.0, 0.5, 0.25), ("-", "pat>med", "pat top70", "pat top50s"), (False, True)):
                if cl == 1 and cpat: continue
                rows.append(run(*cfgs, pat, me, cl, cpat))
    pd.DataFrame(rows).to_csv(f"{W}/gs{stage}_{s}.csv", index=False)
    print(s, stage, len(rows), "hotovo", round(time.time() - t0), "s", file=sys.stderr)
