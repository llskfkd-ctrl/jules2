"""Feature library of the new bot. Input: H1 bid bars (server time = New York + 7 h) with columns open, high, low,
close. Output: one row per bar, computed ONLY from bars <= that bar (decision at the bar's close).
Daily / weekly values come from COMPLETED server days / weeks only.

Groups (prefix):
  r_   returns over 1..240 h, in ATR units
  ma_  EMA / SMA / moving-median distances, slopes, crossings, MACD, ADX
  osc_ RSI, stochastic, Williams %R, CCI, Bollinger %b / width, z-scores
  vol_ volatility ratios, NR4 / NR7 days, range expansion
  lv_  daily / weekly / monthly highs and lows, pivots, today's range, Tokyo range, round numbers
  sr_  support / resistance from confirmed swing points (fractals): distance, touches, age, breaks
  cdl_ candlestick patterns (H1 and previous day): body / wicks, engulfing, pin bar, inside / outside, doji, runs
  st_  statistics: autocorrelation, variance ratio, skewness, kurtosis, share of up bars
  t_   hour / weekday (cyclic)
"""
import numpy as np, pandas as pd
from numba import njit

EPS = 1e-12


# ------------------------------------------------------------------ helpers
def wilder(s, n):
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def ema(s, n):
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def true_range(df):
    pc = df.close.shift()
    return pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)


def atr(df, n=14):
    return wilder(true_range(df), n)


def daily_bars(df):
    """Completed server-day bars (>= 4 hourly bars)."""
    g = df.groupby(df.index.normalize())
    D = pd.DataFrame(dict(open=g.open.first(), high=g.high.max(), low=g.low.min(), close=g.close.last(), n=g.size()))
    return D[D.n >= 4].drop(columns="n")


def period_bars(df, rule):
    """Completed calendar periods (W-FRI weeks / month-end) of server time."""
    g = df.resample(rule)
    P = pd.DataFrame(dict(high=g.high.max(), low=g.low.min(), close=g.close.last(), open=g.open.first())).dropna()
    return P


def on_bars(df, s, key):
    """Series indexed by period end (known when the period is complete) -> value on every later H1 bar."""
    s = s.copy(); s.index = pd.DatetimeIndex(s.index)
    idx = df.index
    pos = s.index.searchsorted(key, side="left") - 1           # last period that ENDED before this bar's period
    v = np.where(pos >= 0, s.values[np.clip(pos, 0, None)], np.nan)
    return pd.Series(v, index=idx)


def daily_to_bars(df, s):
    """Daily series (value known at the END of day d) -> H1 bars of the following days."""
    return on_bars(df, s, df.index.normalize())


@njit(cache=True)
def _sr(close, high, low, atr_, w, lookback, nmax, tol):
    """Support / resistance from confirmed fractal swing points. A swing high at bar k (high[k] = max of
    high[k-w..k+w]) is known from bar k+w on. For bar t: nearest swing-high level above close (resistance) and
    swing-low level below (support) among the last nmax swings within `lookback` bars; distances in ATR; number of
    swings (highs and lows) within tol*ATR of that level (touches); age of the level in bars."""
    n = len(close)
    out = np.full((n, 8), np.nan)
    ph_v = np.empty(nmax); ph_t = np.empty(nmax, np.int64); nph = 0
    pl_v = np.empty(nmax); pl_t = np.empty(nmax, np.int64); npl = 0
    for t in range(n):
        k = t - w
        if k - w >= 0:
            isH = True; isL = True
            for j in range(k - w, k + w + 1):
                if high[j] > high[k]:
                    isH = False
                if low[j] < low[k]:
                    isL = False
            if isH:
                if nph == nmax:
                    ph_v[:-1] = ph_v[1:]; ph_t[:-1] = ph_t[1:]; nph -= 1
                ph_v[nph] = high[k]; ph_t[nph] = k; nph += 1
            if isL:
                if npl == nmax:
                    pl_v[:-1] = pl_v[1:]; pl_t[:-1] = pl_t[1:]; npl -= 1
                pl_v[npl] = low[k]; pl_t[npl] = k; npl += 1
        a = atr_[t]
        if not (a > 0):
            continue
        c = close[t]
        # resistance: lowest swing high above close
        best = np.inf; bt = -1
        for i in range(nph):
            if t - ph_t[i] <= lookback and ph_v[i] > c and ph_v[i] < best:
                best = ph_v[i]; bt = ph_t[i]
        if bt >= 0:
            out[t, 0] = (best - c) / a
            cnt = 0
            for i in range(nph):
                if t - ph_t[i] <= lookback and abs(ph_v[i] - best) <= tol * a:
                    cnt += 1
            for i in range(npl):
                if t - pl_t[i] <= lookback and abs(pl_v[i] - best) <= tol * a:
                    cnt += 1
            out[t, 1] = cnt
            out[t, 2] = t - bt
        best = -np.inf; bt = -1
        for i in range(npl):
            if t - pl_t[i] <= lookback and pl_v[i] < c and pl_v[i] > best:
                best = pl_v[i]; bt = pl_t[i]
        if bt >= 0:
            out[t, 3] = (c - best) / a
            cnt = 0
            for i in range(nph):
                if t - ph_t[i] <= lookback and abs(ph_v[i] - best) <= tol * a:
                    cnt += 1
            for i in range(npl):
                if t - pl_t[i] <= lookback and abs(pl_v[i] - best) <= tol * a:
                    cnt += 1
            out[t, 4] = cnt
            out[t, 5] = t - bt
        # breaks: close above the most recent swing high / below the most recent swing low
        if nph > 0:
            out[t, 6] = (c - ph_v[nph - 1]) / a
        if npl > 0:
            out[t, 7] = (c - pl_v[npl - 1]) / a
    return out


def _bars_since(cond):
    """Number of bars since cond was last True (capped at 500)."""
    c = np.asarray(cond, bool); out = np.full(len(c), 500.0); last = -10 ** 9
    for i in range(len(c)):
        if c[i]:
            last = i
        out[i] = min(i - last, 500)
    return out


# ------------------------------------------------------------------ main
def make_features(df):
    o, h, l, c = df.open, df.high, df.low, df.close
    A = atr(df, 14)
    a = A.replace(0, np.nan)
    F = {}
    # --- returns
    for k in (1, 2, 4, 8, 12, 24, 48, 120, 240):
        F[f"r_{k}"] = (c - c.shift(k)) / a / np.sqrt(k)
    # --- moving averages
    E = {n: ema(c, n) for n in (8, 21, 50, 100, 200)}
    for n, e in E.items():
        F[f"ma_ema{n}_d"] = (c - e) / a
        F[f"ma_ema{n}_slope"] = (e - e.shift(5)) / a
    for n in (20, 50):
        F[f"ma_sma{n}_d"] = (c - c.rolling(n).mean()) / a
    for n in (24, 120):
        med = c.rolling(n).median()
        mad = (c - med).abs().rolling(n).median()
        F[f"ma_med{n}_d"] = (c - med) / a
        F[f"ma_med{n}_z"] = (c - med) / (mad + EPS)
    for f_, s_ in ((8, 21), (21, 50), (50, 200)):
        d = np.sign(E[f_] - E[s_])
        F[f"ma_x{f_}_{s_}"] = d
        F[f"ma_x{f_}_{s_}_age"] = np.log1p(_bars_since(d != d.shift()))
    macd = ema(c, 12) - ema(c, 26)
    F["ma_macd_hist"] = (macd - ema(macd, 9)) / a
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    tr14 = wilder(true_range(df), 14)
    pdi, mdi = 100 * wilder(pdm, 14) / tr14, 100 * wilder(mdm, 14) / tr14
    F["ma_adx"] = wilder(100 * (pdi - mdi).abs() / (pdi + mdi + EPS), 14)
    F["ma_di"] = (pdi - mdi) / 100
    # --- oscillators
    for n in (2, 14):
        d = c.diff(); u = wilder(d.clip(lower=0), n); v = wilder((-d).clip(lower=0), n)
        F[f"osc_rsi{n}"] = 100 - 100 / (1 + u / (v + EPS))
    hh14, ll14 = h.rolling(14).max(), l.rolling(14).min()
    F["osc_stoch"] = (c - ll14) / (hh14 - ll14 + EPS)
    tp = (h + l + c) / 3
    F["osc_cci"] = (tp - tp.rolling(20).mean()) / (0.015 * (tp - tp.rolling(20).mean()).abs().rolling(20).mean() + EPS) / 100
    m20, s20 = c.rolling(20).mean(), c.rolling(20).std()
    F["osc_bb_pb"] = (c - (m20 - 2 * s20)) / (4 * s20 + EPS)
    F["osc_bb_width"] = 4 * s20 / a
    for n in (50, 240):
        F[f"osc_z{n}"] = (c - c.rolling(n).mean()) / (c.rolling(n).std() + EPS)
    for n in (24, 120, 240):
        hh, ll = h.rolling(n).max(), l.rolling(n).min()
        F[f"osc_don{n}"] = (c - ll) / (hh - ll + EPS)
    # --- volatility
    F["vol_atr_ratio"] = A / atr(df, 100)
    lr = np.log(c).diff()
    F["vol_rv24_120"] = lr.rolling(24).std() / (lr.rolling(120).std() + EPS)
    F["vol_range_bar"] = (h - l) / a
    F["vol_park24"] = np.sqrt((np.log(h / l) ** 2).rolling(24).mean() / (4 * np.log(2))) / (a / c)
    D = daily_bars(df)
    Datr = wilder(pd.concat([D.high - D.low, (D.high - D.close.shift()).abs(), (D.low - D.close.shift()).abs()],
                            axis=1).max(axis=1), 14)
    Dr = D.high - D.low
    F["vol_d_nr4"] = daily_to_bars(df, (Dr <= Dr.rolling(4).min()).astype(float))
    F["vol_d_nr7"] = daily_to_bars(df, (Dr <= Dr.rolling(7).min()).astype(float))
    F["vol_d_range_ratio"] = daily_to_bars(df, Dr / Datr)
    datr = daily_to_bars(df, Datr)
    F["vol_d_atr_h1"] = datr / a
    # --- levels: previous day / week / month, today so far, pivots, Tokyo range, round numbers
    pdh, pdl, pdc = daily_to_bars(df, D.high), daily_to_bars(df, D.low), daily_to_bars(df, D.close)
    day = df.index.normalize()
    th = h.groupby(day).cummax(); tl = l.groupby(day).cummin(); to = o.groupby(day).transform("first")
    F["lv_pdh"] = (c - pdh) / a; F["lv_pdl"] = (c - pdl) / a; F["lv_pdc"] = (c - pdc) / a
    F["lv_today_pos"] = (c - tl) / (th - tl + EPS)
    F["lv_today_range"] = (th - tl) / datr
    F["lv_today_open"] = (c - to) / a
    F["lv_above_pdh"] = (th > pdh).astype(float) - (tl < pdl).astype(float)
    P = (pdh + pdl + pdc) / 3
    F["lv_pivot"] = (c - P) / a
    F["lv_r1"] = (c - (2 * P - pdl)) / a
    F["lv_s1"] = (c - (2 * P - pdh)) / a
    W = period_bars(df, "W-FRI")
    wk = df.index.to_period("W-FRI").start_time
    F["lv_pwh"] = (c - on_bars(df, W.high.set_axis(W.index.to_period("W-FRI").start_time), wk)) / a
    F["lv_pwl"] = (c - on_bars(df, W.low.set_axis(W.index.to_period("W-FRI").start_time), wk)) / a
    Mo = period_bars(df, "ME")
    mk = df.index.to_period("M").start_time
    F["lv_pmh"] = (c - on_bars(df, Mo.high.set_axis(Mo.index.to_period("M").start_time), mk)) / a
    F["lv_pml"] = (c - on_bars(df, Mo.low.set_axis(Mo.index.to_period("M").start_time), mk)) / a
    hr = df.index.hour
    intok = (hr >= 3) & (hr < 11)
    tkh = h.where(intok).groupby(day).cummax().groupby(day).ffill()
    tkl = l.where(intok).groupby(day).cummin().groupby(day).ffill()
    F["lv_tokyo_hi"] = (c - tkh) / a
    F["lv_tokyo_lo"] = (c - tkl) / a
    for step, name in ((1.0, "lv_round100"), (0.5, "lv_round50")):
        r = c / step
        F[name] = (r - np.round(r)) * step / a           # signed distance to the nearest round level
    # --- support / resistance from swing points
    for w, lb in ((3, 240), (12, 720)):
        S = _sr(c.values, h.values, l.values, A.values, w, lb, 40, 0.3)
        for i, nm in enumerate(("res_d", "res_touch", "res_age", "sup_d", "sup_touch", "sup_age", "brk_hi", "brk_lo")):
            v = S[:, i]
            if nm.endswith("age"):
                v = np.log1p(v)
            F[f"sr{w}_{nm}"] = v
    # --- candlesticks (H1)
    rng = (h - l).replace(0, np.nan)
    body = c - o
    F["cdl_body"] = body / rng
    F["cdl_uw"] = (h - np.maximum(o, c)) / rng
    F["cdl_lw"] = (np.minimum(o, c) - l) / rng
    F["cdl_body_atr"] = body / a
    pb = body.shift()
    F["cdl_engulf"] = (((body > 0) & (pb < 0) & (c >= o.shift()) & (o <= c.shift())).astype(float)
                       - ((body < 0) & (pb > 0) & (c <= o.shift()) & (o >= c.shift())).astype(float))
    F["cdl_pin"] = (((F["cdl_lw"] > 0.6) & (body.abs() / rng < 0.3)).astype(float)
                    - ((F["cdl_uw"] > 0.6) & (body.abs() / rng < 0.3)).astype(float))
    F["cdl_inside"] = ((h <= h.shift()) & (l >= l.shift())).astype(float)
    F["cdl_outside"] = ((h > h.shift()) & (l < l.shift())).astype(float)
    F["cdl_doji"] = (body.abs() / rng < 0.1).astype(float)
    sgn = np.sign(body)
    run = sgn.groupby((sgn != sgn.shift()).cumsum()).cumcount() + 1
    F["cdl_run"] = run * sgn
    F["cdl_3same"] = ((sgn == sgn.shift()) & (sgn == sgn.shift(2))).astype(float) * sgn
    # previous day candle
    Dg = D.high - D.low
    F["cdl_d_body"] = daily_to_bars(df, (D.close - D.open) / Dg)
    F["cdl_d_uw"] = daily_to_bars(df, (D.high - np.maximum(D.open, D.close)) / Dg)
    F["cdl_d_lw"] = daily_to_bars(df, (np.minimum(D.open, D.close) - D.low) / Dg)
    F["cdl_d_inside"] = daily_to_bars(df, ((D.high <= D.high.shift()) & (D.low >= D.low.shift())).astype(float))
    Db = D.close - D.open
    F["cdl_d_engulf"] = daily_to_bars(df, (((Db > 0) & (Db.shift() < 0) & (D.close >= D.open.shift())).astype(float)
                                           - ((Db < 0) & (Db.shift() > 0) & (D.close <= D.open.shift())).astype(float)))
    # --- daily trend
    for n in (20, 50, 200):
        F[f"ma_d_ema{n}"] = (c - daily_to_bars(df, ema(D.close, n))) / datr
    F["ma_d_slope20"] = daily_to_bars(df, (ema(D.close, 20) - ema(D.close, 20).shift(5)) / Datr)
    F["r_d5"] = daily_to_bars(df, (D.close - D.close.shift(5)) / Datr)
    F["r_d20"] = daily_to_bars(df, (D.close - D.close.shift(20)) / Datr)
    # --- statistics
    F["st_ac1_120"] = lr.rolling(120).corr(lr.shift())
    r4 = np.log(c).diff(4)
    F["st_vr4_240"] = r4.rolling(240).var() / (4 * lr.rolling(240).var() + EPS)
    F["st_skew120"] = lr.rolling(120).skew()
    F["st_kurt120"] = lr.rolling(120).kurt()
    F["st_up24"] = (lr > 0).astype(float).rolling(24).mean()
    # --- time
    F["t_hour_s"] = np.sin(2 * np.pi * hr / 24); F["t_hour_c"] = np.cos(2 * np.pi * hr / 24)
    F["t_dow"] = df.index.dayofweek.astype(float)
    X = pd.DataFrame(F, index=df.index).astype("float32")
    return X.replace([np.inf, -np.inf], np.nan)
