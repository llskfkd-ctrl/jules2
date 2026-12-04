"""Fast bar-based backtester for research strategies (numba). Same execution rules as the original bot where they
overlap:
  * decision at the CLOSE of bar i, fill at the OPEN of bar i+1 (no look-ahead)
  * bars are BID; long pays spread at entry, short at exit; short SL/TP trigger on ASK (bid + spread)
  * SL and TP inside the same bar -> SL (worst case); gap through SL -> fill at the open
  * one position at a time; optional exit on signal, opposite signal (reverse), max holding time, trailing stop
  * flat_bar[i] = True: any open position is closed at the OPEN of bar i (rollover / weekend), no entry at bar i
  * cost per trade = max(SPREAD_FLOOR, bar spread) + COMMISSION + SLIPPAGE (+ swap per night held)
Optional entry_delay (extra bars between decision and fill) for robustness tests.
"""
import numpy as np, pandas as pd
from numba import njit
import common as C


@njit(cache=True)
def _run(o, h, l, spr, long_e, short_e, exit_l, exit_s, sl_d, tp_d, tr_d, max_hold, flat_bar, no_entry,
         reverse, delay):
    n = len(o)
    E = np.empty(n, np.int64); X = np.empty(n, np.int64); D = np.empty(n, np.int64)
    PE = np.empty(n); PX = np.empty(n); R = np.empty(n, np.int64); SLD = np.empty(n)
    k = 0
    pos = 0; e = 0; pe = 0.0; sl = 0.0; tp = 0.0; trd = 0.0; ext = 0.0; sl0 = 0.0
    for i in range(1 + delay, n):
        j = i - 1 - delay              # decision bar
        q = spr[i]
        if pos != 0:
            close_now = False; reason = 0
            if flat_bar[i]:
                close_now = True; reason = 3
            elif (pos > 0 and (exit_l[j] or (reverse and short_e[j]))) or \
                 (pos < 0 and (exit_s[j] or (reverse and long_e[j]))):
                close_now = True; reason = 4
            elif max_hold > 0 and i - e >= max_hold:
                close_now = True; reason = 5
            if close_now:
                E[k] = e; X[k] = i; D[k] = pos; PE[k] = pe; PX[k] = o[i]; R[k] = reason; SLD[k] = sl0
                k += 1; pos = 0
        if pos == 0 and not flat_bar[i] and not no_entry[i]:
            s = 1 if long_e[j] else (-1 if short_e[j] else 0)
            if s != 0 and sl_d[j] == sl_d[j]:
                pos = s; e = i; pe = o[i]
                sl = pe - s * sl_d[j] if sl_d[j] > 0 else 0.0
                sl0 = sl_d[j] if sl_d[j] > 0 else 0.0       # INITIAL stop distance (for sizing / diagnostics)
                tp = pe + s * tp_d[j] if tp_d[j] > 0 else 0.0
                trd = tr_d[j] if tr_d[j] == tr_d[j] else 0.0
                ext = pe
        if pos != 0:
            hit = 0; px = 0.0
            if pos > 0:
                if sl > 0 and l[i] <= sl:
                    hit = 1; px = min(sl, o[i])
                elif tp > 0 and h[i] >= tp:
                    hit = 2; px = max(tp, o[i]) if i > e else tp
            else:
                if sl > 0 and h[i] + q >= sl:
                    hit = 1; px = max(sl, o[i] + q) - q
                elif tp > 0 and l[i] + q <= tp:
                    hit = 2; px = (min(tp, o[i] + q) - q) if i > e else tp - q
            if hit:
                E[k] = e; X[k] = i; D[k] = pos; PE[k] = pe; PX[k] = px; R[k] = hit; SLD[k] = sl0
                k += 1; pos = 0
            elif trd > 0:                 # trailing stop, updated after the bar (used from the next bar on)
                if pos > 0:
                    ext = max(ext, h[i]); ns = ext - trd
                    if sl == 0.0 or ns > sl:
                        sl = ns
                else:
                    ext = min(ext, l[i]); ns = ext + trd
                    if sl == 0.0 or ns < sl:
                        sl = ns
    return E[:k], X[:k], D[:k], PE[:k], PX[:k], R[:k], SLD[:k]


REASONS = {1: "SL", 2: "TP", 3: "flat", 4: "signal", 5: "time"}


def swap_nights(t0, t1):
    """Same convention as the bot: nights between entry and exit, Wednesday night counts 3x."""
    a = pd.DatetimeIndex(t0).normalize().values.astype("datetime64[D]")
    b = pd.DatetimeIndex(t1).normalize().values.astype("datetime64[D]")
    wd = np.busday_count(a, b)
    wed = np.busday_count(a, b, weekmask="0010000")
    return wd + 2 * wed


def backtest(df, long_e, short_e, sl_d, tp_d=None, tr_d=None, exit_l=None, exit_s=None, max_hold=0,
             flat_bar=None, no_entry=None, reverse=False, delay=0, cost_mult=1.0, extra_cost=0.0,
             spread_floor=None):
    n = len(df)
    z = np.zeros(n, bool)
    f = lambda x, d: np.asarray(x, dtype=d) if x is not None else None
    long_e = f(long_e, bool); short_e = f(short_e, bool)
    exit_l = f(exit_l, bool) if exit_l is not None else z
    exit_s = f(exit_s, bool) if exit_s is not None else z
    sl_d = np.broadcast_to(np.asarray(sl_d, float), (n,)).copy()
    tp_d = np.broadcast_to(np.asarray(0.0 if tp_d is None else tp_d, float), (n,)).copy()
    tr_d = np.broadcast_to(np.asarray(0.0 if tr_d is None else tr_d, float), (n,)).copy()
    flat_bar = f(flat_bar, bool) if flat_bar is not None else z
    no_entry = f(no_entry, bool) if no_entry is not None else z
    floor = C.SPREAD_FLOOR if spread_floor is None else spread_floor
    spr = np.maximum(df.spread_pips.fillna(0).values, floor) * C.PIP if "spread_pips" in df else np.full(n, floor * C.PIP)
    E, X, D, PE, PX, R, SLD = _run(df.open.values, df.high.values, df.low.values, spr, long_e, short_e, exit_l,
                                   exit_s, sl_d, tp_d, tr_d, int(max_hold), flat_bar, no_entry, bool(reverse),
                                   int(delay))
    idx = df.index
    gross = D * (PX - PE) / C.PIP
    spread = np.where(D > 0, spr[E], spr[X]) / C.PIP
    swap = swap_nights(idx[E], idx[X]) * np.where(D > 0, C.SWAP_LONG, C.SWAP_SHORT)
    cost = (spread + C.COMMISSION + C.SLIPPAGE) * cost_mult + extra_cost
    tr = pd.DataFrame(dict(entry_time=idx[E], exit_time=idx[X], dir=D, entry=PE, exit=PX,
                           reason=[REASONS[r] for r in R], gross_pips=gross, net_pips=gross - cost + swap,
                           cost_pips=cost, swap_pips=swap, sl_pips=SLD / C.PIP, bars=X - E))
    return tr
