"""Samostatne patternove modely (fib, engulf, candle, trend) s vahami. Kombinovane skore v smere obchodu:
S = sum(w_g * (percentil_g - 0.5)) / sum(w_g), percentil = poradie odchylky modelu od nedavneho medianu (okno signalov).
Pouzitie: 'hlas' = patternovy hlas k MIN_AGREE (ked S > thr), 'filter' = obchod sa neotvori ked S < -thr,
'oboje'. python gs3.py <seed> '<JSON zakladnej konfiguracie>'"""
import sys, os, copy, json, itertools, time, pickle; W = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, W)
import numpy as np, pandas as pd
import gs as GS                     # nacita P, G, run(), atd. pre seed
from gs import *
import mtf as MTF
base = json.loads(sys.argv[3])      # [sq, mq, sched, npos, ms, ml, daily, me, cl]
GR = ("fib", "engulf", "candle", "trend")
for g in GR:
    M = pickle.load(open(f"{W}/patm_{g}_{s}.pkl", "rb")).reindex(P.index); P[f"pl_{g}"], P[f"ps_{g}"] = M.pl.values, M.ps.values
w = cfg0.signal_window
pr = lambda x: bias._rel(cfg0, x).rolling(w, min_periods=w // 4).rank(pct=True).shift(1)
PL = {g: pr(P[f"pl_{g}"]) - 0.5 for g in GR}; PS = {g: pr(P[f"ps_{g}"]) - 0.5 for g in GR}
def combo(weights):
    tw = sum(weights.values())
    return (sum(weights[g] * PL[g] for g in GR) / tw).fillna(0), (sum(weights[g] * PS[g] for g in GR) / tw).fillna(0)
def signals_with(c, extra_vote, min_agree):
    V = [engine.votes(c, P, n) for n in c.MODELS] + [MTF.votes(c, P), extra_vote]
    V = np.vstack(V); buy, sell = (V > 0).sum(0), (V < 0).sum(0)
    return pd.Series(np.where((buy >= min_agree) & (sell == 0), 1, np.where((sell >= min_agree) & (buy == 0), -1, 0)), index=P.index)
def levels_with(c, extra_vote, min_agree):
    out = []
    for f in c.PYRAMID_Q_SCHEDULE:
        cc = copy.copy(c); cc.SIGNAL_Q, cc.MTF_Q = c.SIGNAL_Q * f, c.MTF_Q * f
        x = signals_with(cc, extra_vote, min_agree)
        out.append(x if not out else x.where(x == out[0], 0).astype(int))
    return out
sq, mq, sched, npos, ms, ml, daily, me, cl = base
c0, lv0 = base_levels(sq, mq, sched, npos)
WS = {"rovnake": dict(fib=1, engulf=1, candle=1, trend=1), "fib 2x": dict(fib=2, engulf=1, candle=1, trend=1),
      "engulf 2x": dict(fib=1, engulf=2, candle=1, trend=1), "candle 2x": dict(fib=1, engulf=1, candle=2, trend=1),
      "trend 2x": dict(fib=1, engulf=1, candle=1, trend=2), "iba fib": dict(fib=1, engulf=0, candle=0, trend=0),
      "iba engulf": dict(fib=0, engulf=1, candle=0, trend=0), "iba candle": dict(fib=0, engulf=0, candle=1, trend=0),
      "iba trend": dict(fib=0, engulf=0, candle=0, trend=1)}
def finish(c, lv, label):
    c = copy.copy(c); c.SKIP_MONTH_END_DAYS, c.CONF_LOW_LOT = me, cl
    lv = gate(c, lv, ms, ml, daily, "-")
    low = conf_low(c, lv[0], False) if cl != 1 else None
    T = engine.simulate(c, df, A, lv[0], pip, None, lv, low)
    wt = (T.lot_mult / T.lot_mult.mean()).values; x = (T.net_pips.values - 0.5) * wt
    T = T.assign(x=x).sort_values("exit_time")
    mo = T.groupby(T.exit_time.dt.to_period("M")).x.sum().reindex(pd.period_range("2018-01", "2026-11", freq="M"), fill_value=0.0)
    yr = T.groupby(T.exit_time.dt.year).x.sum()
    return dict(seed=s, variant=label, n=len(T), pips=float(T.x[T.entry_time >= "2018"].sum()), dd=L.maxdd(T.x.values),
                lose_m=int((mo < 0).sum()), worst_m=float(mo.min()), lose_y=int((yr.reindex(range(2018, 2027), fill_value=0) < 0).sum()),
                **{f"y{y}": float(yr.get(y, 0)) for y in range(2018, 2027)})
rows = [finish(c0, lv0, "zaklad (bez patternov)")]
for wn, wts in WS.items():
    SL_, SS_ = combo(wts)
    for thr in (0.05, 0.1, 0.15, 0.2):
        vote = np.where((SL_ > thr) & ~(SS_ > thr), 1, np.where((SS_ > thr) & ~(SL_ > thr), -1, 0))
        lvv = levels_with(c0, vote, c0.MIN_AGREE)
        rows.append(finish(c0, lvv, f"hlas | {wn} | thr {thr}"))
        bad_l, bad_s = (SL_ < -thr).values, (SS_ < -thr).values
        lvf = [x.where(~(((x.values == 1) & bad_l) | ((x.values == -1) & bad_s)), 0).astype(int) for x in lv0]
        rows.append(finish(c0, lvf, f"filter | {wn} | thr {thr}"))
        if thr in (0.1, 0.2):
            lvb = levels_with(c0, vote, 3)
            rows.append(finish(c0, lvb, f"hlas, zhoda 3 | {wn} | thr {thr}"))
pd.DataFrame(rows).to_csv(f"{W}/gs3_{s}.csv", index=False)
print(s, "hotovo", len(rows), file=sys.stderr)
