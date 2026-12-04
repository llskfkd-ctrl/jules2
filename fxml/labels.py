"""Triple-barrier outcomes (Lopez de Prado): for every bar t, the net result in ATR units of a long and of a short
trade entered at the OPEN of bar t+1 with stop sl*ATR(t), target tp*ATR(t) and a time limit of T bars (exit at
the open), closed early at a flat bar (weekend). Same fill rules as research/bt.py: bid bars, long pays the spread
at entry, short at exit, stop and target in the same bar -> stop. Costs = max(floor, bar spread) + commission +
slippage. The outcome of bar t uses prices up to t+T+1: training rows must be purged accordingly."""
import numpy as np
from numba import njit


@njit(cache=True)
def _barrier(o, h, l, spr, atr, flat, sl, tp, T, fixed_cost):
    n = len(o)
    RL = np.full(n, np.nan); RS = np.full(n, np.nan)
    for t in range(n - 2):
        a = atr[t]
        if not (a > 0):
            continue
        e = t + 1
        for side in (1, -1):
            pe = o[e] + (spr[e] if side > 0 else 0.0)            # long buys at ask
            stop = pe - side * sl * a; targ = pe + side * tp * a
            px = np.nan
            last = min(e + T, n - 1)
            for j in range(e, last + 1):
                if j > e and flat[j]:
                    px = o[j]; break
                if j == last and j > e:
                    px = o[j]; break
                if side > 0:
                    if l[j] <= stop:
                        px = min(stop, o[j]) if j > e else stop; break
                    if h[j] >= targ:
                        px = max(targ, o[j]) if j > e else targ; break
                else:
                    if h[j] + spr[j] >= stop:
                        px = max(stop, o[j] + spr[j]) if j > e else stop; break
                    if l[j] + spr[j] <= targ:
                        px = min(targ, o[j] + spr[j]) if j > e else targ; break
            if px != px:
                continue
            if side > 0:
                pnl = px - pe                                    # exit at bid
            else:
                pnl = pe - px                                    # px is the ask paid at exit
            r = (pnl - fixed_cost) / a
            if side > 0:
                RL[t] = r
            else:
                RS[t] = r
    return RL, RS


def outcomes(df, A, flat, sl, tp, T, floor, comm_slip, pip=0.01):
    spr = np.maximum(df["spread_pips"].fillna(0).values if "spread_pips" in df else np.zeros(len(df)), floor) * pip
    return _barrier(df.open.values, df.high.values, df.low.values, spr, np.asarray(A, float),
                    np.asarray(flat, bool), float(sl), float(tp), int(T), comm_slip * pip)
