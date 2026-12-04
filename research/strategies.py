"""Candidate strategy families. Every function takes H1 bars (server time) + params and returns keyword arguments
for bt.backtest. All indicators are causal: a value at bar i uses bars <= i only; daily values come from
COMPLETED server days and are applied from the next day on. Entries during the rollover hours (22:00-01:59
server, spread spike) are never allowed."""
import numpy as np, pandas as pd
import common as C

ROLL_HOURS = (22, 23, 0, 1)


def wilder(s, n):
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def atr(df, n=14):
    pc = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return wilder(tr, n)


def rsi(c, n):
    d = c.diff()
    u, dn = wilder(d.clip(lower=0), n), wilder((-d).clip(lower=0), n)
    return 100 - 100 / (1 + u / dn)


def daily(df):
    """Completed server-day bars, indexed by day."""
    g = df.groupby(df.index.normalize())
    D = pd.DataFrame(dict(open=g.open.first(), high=g.high.max(), low=g.low.min(), close=g.close.last(), n=g.size()))
    return D[D.n >= 4]


def to_bars(df, s):
    """Daily series (value known at END of day d) -> H1 bars of the FOLLOWING trading day (shift 1 day)."""
    s = s.shift(1)
    return pd.Series(s.reindex(df.index.normalize()).values, index=df.index)


def frames(df, weekend_flat=True, intraday=False, last_entry=20, close_hour=22):
    """flat_bar / no_entry masks. intraday: flat from close_hour to 02:59, no entry after last_entry.
    weekend_flat: close everything at the open of the Friday 21:00 bar (before the weekend gap)."""
    h = df.index.hour.values; dow = df.index.dayofweek.values
    no_entry = np.isin(h, ROLL_HOURS)
    flat = np.zeros(len(df), bool)
    if intraday:
        flat |= (h >= close_hour) | (h < 3)
        no_entry |= (h > last_entry) | (h < 3)
    if weekend_flat:
        fri = (dow == 4) & (h >= 21)
        flat |= fri
        no_entry |= (dow == 4) & (h >= 19)
    return flat, no_entry


def vol_regime(df, days=60, hist=750):
    """Percentile of the current `days`-day realised D1 volatility within its own last `hist` days
    (completed days only, applied from the next day). 0..1"""
    D = daily(df)
    v = np.log(D.close).diff().rolling(days).std()
    r = v.rolling(hist, min_periods=hist // 3).rank(pct=True)
    return to_bars(df, r)


# ---------------------------------------------------------------- trend following
def donchian(df, p):
    """Breakout of the N-bar channel (H1 bars). Exit: opposite M-bar channel or ATR trailing stop."""
    A = atr(df, 14) if p.get("atr_n", 14) == 14 else atr(df, p["atr_n"])
    N, M = int(p["N"]), int(p["M"])
    hi, lo = df.high.rolling(N).max().shift(1), df.low.rolling(N).min().shift(1)
    c = df.close
    le, se = (c > hi).values.copy(), (c < lo).values.copy()
    if p.get("trend_ema", 0):
        e = c.ewm(span=int(p["trend_ema"]), adjust=False).mean()
        le &= (c > e).values; se &= (c < e).values
    if p.get("long_only"):
        se[:] = False
    xl = (c < df.low.rolling(M).min().shift(1)).values
    xs = (c > df.high.rolling(M).max().shift(1)).values
    if p.get("vol_lo", 0) or p.get("vol_hi", 0):
        vr = vol_regime(df, int(p.get("vol_days", 60)), int(p.get("vol_hist", 750)))
        ok = (vr >= p.get("vol_lo", 0)).values & (vr <= p.get("vol_hi", 1) if p.get("vol_hi", 0) else True)
        le &= ok; se &= ok
    flat, ne = frames(df, p.get("weekend_flat", True))
    return dict(long_e=le, short_e=se, exit_l=xl, exit_s=xs, sl_d=p["sl"] * A.values,
                tr_d=p.get("trail", 0) * A.values, tp_d=p.get("tp", 0) * A.values,
                flat_bar=flat, no_entry=ne, max_hold=int(p.get("max_hold", 0)))


def breakout(df, p):
    """FINAL primary strategy (simplified Donchian; the trend-EMA filter and the opposite-channel exit of
    `donchian` never changed a trade at these settings and were removed).
    Long when the H1 close breaks above the highest high of the previous N bars, short below the lowest low.
    Entry at the next open; initial stop sl x ATR14(H1); trailing stop trail x ATR from the best price since
    entry (only tightens); every position is closed at the open of the Friday 21:00 server bar."""
    A = atr(df, 14)
    N = int(p["N"])
    c = df.close
    le = (c > df.high.rolling(N).max().shift(1)).values.copy()
    se = (c < df.low.rolling(N).min().shift(1)).values.copy()
    if p.get("long_only"):
        se[:] = False
    flat, ne = frames(df, True)
    return dict(long_e=le, short_e=se, sl_d=p["sl"] * A.values, tr_d=p["trail"] * A.values,
                flat_bar=flat, no_entry=ne)


def ema_cross(df, p):
    """Fast/slow EMA regime on H1. Long while fast > slow (entry on cross), exit on opposite cross or trail."""
    A = atr(df, 14); c = df.close
    f, s = c.ewm(span=int(p["fast"]), adjust=False).mean(), c.ewm(span=int(p["slow"]), adjust=False).mean()
    up = f > s
    cross_up = (up & ~up.shift(1, fill_value=False)).values.copy()
    cross_dn = (~up & up.shift(1, fill_value=False)).values
    se = cross_dn.copy()
    if p.get("long_only"):
        se[:] = False
    flat, ne = frames(df, p.get("weekend_flat", True))
    return dict(long_e=cross_up, short_e=se, exit_l=cross_dn, exit_s=cross_up, sl_d=p["sl"] * A.values,
                tr_d=p.get("trail", 0) * A.values, flat_bar=flat, no_entry=ne, reverse=False)


def tsmom(df, p):
    """Daily time-series momentum: sign of the L-day return (completed days), checked once per day at
    `hour`. Position follows the sign; ATR(D1) stop as disaster protection."""
    D = daily(df)
    r = np.log(D.close).diff(int(p["L"]))
    vol = np.log(D.close).diff().rolling(60).std() * np.sqrt(int(p["L"]))
    z = to_bars(df, r / vol)
    DA = to_bars(df, wilder(pd.concat([D.high - D.low, (D.high - D.close.shift()).abs(),
                                       (D.low - D.close.shift()).abs()], axis=1).max(axis=1), 20))
    at = np.asarray(df.index.hour == int(p.get("hour", 9)))
    thr = p.get("z", 0.0)
    le = at & (z > thr).values; se = at & (z < -thr).values
    if p.get("long_only"):
        se[:] = False
    xl = at & (z < p.get("z_exit", 0.0)).values; xs = at & (z > -p.get("z_exit", 0.0)).values
    flat, ne = frames(df, p.get("weekend_flat", False))
    return dict(long_e=le, short_e=se, exit_l=xl, exit_s=xs, sl_d=p["sl"] * DA.values,
                tr_d=p.get("trail", 0) * DA.values, flat_bar=flat, no_entry=ne)


# ---------------------------------------------------------------- mean reversion
def rsi_revert(df, p):
    """Intraday RSI(n) extreme with long-term trend filter (Connors-style). Exit when RSI crosses back to
    `exit_lvl`, at max_hold or at the daily close hour."""
    A = atr(df, 14); c = df.close
    R = rsi(c, int(p["n"]))
    lo, hi = p["lo"], 100 - p["lo"]
    le, se = (R < lo).values.copy(), (R > hi).values.copy()
    if p.get("trend_ema", 0):
        e = c.ewm(span=int(p["trend_ema"]), adjust=False).mean()
        le &= (c > e).values; se &= (c < e).values
    if p.get("long_only"):
        se[:] = False
    xl = (R > p.get("exit_lvl", 50)).values; xs = (R < 100 - p.get("exit_lvl", 50)).values
    flat, ne = frames(df, True, intraday=p.get("intraday", True))
    return dict(long_e=le, short_e=se, exit_l=xl, exit_s=xs, sl_d=p["sl"] * A.values, tp_d=p.get("tp", 0) * A.values,
                flat_bar=flat, no_entry=ne, max_hold=int(p.get("max_hold", 24)))


def bb_revert(df, p):
    """Close outside the N-bar Bollinger band (k std) -> fade, exit at the mean or max_hold."""
    A = atr(df, 14); c = df.close
    m, sd = c.rolling(int(p["N"])).mean(), c.rolling(int(p["N"])).std()
    z = (c - m) / sd
    le, se = (z < -p["k"]).values.copy(), (z > p["k"]).values.copy()
    if p.get("adx_max", 0):
        up, dn = df.high.diff(), -df.low.diff()
        pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0), index=df.index)
        mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0), index=df.index)
        pdi, mdi = wilder(pdm, 14) / A, wilder(mdm, 14) / A
        adx = wilder((pdi - mdi).abs() / (pdi + mdi), 14) * 100
        quiet = (adx < p["adx_max"]).values
        le &= quiet; se &= quiet
    if p.get("long_only"):
        se[:] = False
    xl, xs = (z > 0).values, (z < 0).values
    flat, ne = frames(df, True, intraday=True)
    return dict(long_e=le, short_e=se, exit_l=xl, exit_s=xs, sl_d=p["sl"] * A.values, flat_bar=flat, no_entry=ne,
                max_hold=int(p.get("max_hold", 24)))


def zrev_daily(df, p):
    """Daily mean reversion: completed-day close z-score vs L-day mean below -k -> long (above k -> short),
    checked once a day at `hour`; exit when z crosses back to 0 or after max_days; stop sl x ATR(D1)."""
    D = daily(df)
    z = (D.close - D.close.rolling(int(p["L"])).mean()) / D.close.rolling(int(p["L"])).std()
    zb = to_bars(df, z)
    DA = to_bars(df, wilder(pd.concat([D.high - D.low, (D.high - D.close.shift()).abs(),
                                       (D.low - D.close.shift()).abs()], axis=1).max(axis=1), 20))
    at = np.asarray(df.index.hour == int(p.get("hour", 9)))
    le = at & (zb < -p["k"]).values; se = at & (zb > p["k"]).values
    if p.get("vol_hi", 0):
        ok = (vol_regime(df) <= p["vol_hi"]).values
        le &= ok; se &= ok
    xl = at & (zb > 0).values; xs = at & (zb < 0).values
    flat, ne = frames(df, p.get("weekend_flat", False))
    return dict(long_e=le, short_e=se, exit_l=xl, exit_s=xs, sl_d=p["sl"] * DA.values, flat_bar=flat, no_entry=ne,
                max_hold=int(p.get("max_days", 10)) * 24)


# ---------------------------------------------------------------- session breakout
def asia_breakout(df, p):
    """Tokyo range (server 03:00..start-1) breakout during [start, last_entry]. Entry on an H1 close beyond the
    range +- buffer*ATR, SL at sl*ATR, TP at tp*range, closed at 22:00 server."""
    A = atr(df, 14); h = df.index.hour.values
    day = df.index.normalize()
    s0 = int(p["start"])
    inr = (h >= 3) & (h < s0)
    rh = df.high.where(inr).groupby(day).cummax().groupby(day).ffill()
    rl = df.low.where(inr).groupby(day).cummin().groupby(day).ffill()
    rng = (rh - rl)
    b = p.get("buffer", 0.0) * A
    win = (h >= s0) & (h <= int(p.get("last_entry", 14)))
    ok = (rng / A).between(p.get("rmin", 0.0), p.get("rmax", 99.0)).values
    le = win & ok & (df.close > rh + b).values
    se = win & ok & (df.close < rl - b).values
    # one trade per day per side: only the first breakout bar counts
    first = lambda m: (pd.Series(m, index=df.index).groupby(day).cumsum() == 1).values & m
    le, se = first(le), first(se)
    if p.get("long_only"):
        se[:] = False
    flat, ne = frames(df, True, intraday=True, last_entry=int(p.get("last_entry", 14)))
    tp = p.get("tp", 0) * rng.values
    return dict(long_e=le, short_e=se, sl_d=p["sl"] * A.values, tp_d=tp, flat_bar=flat, no_entry=ne)


FAMILIES = dict(breakout=breakout, donchian=donchian, ema_cross=ema_cross, tsmom=tsmom, rsi_revert=rsi_revert, bb_revert=bb_revert,
                asia_breakout=asia_breakout, zrev_daily=zrev_daily)
