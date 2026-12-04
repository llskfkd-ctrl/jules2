"""Round 2, part B: trading rules taken from published research (no fitting to our data). Every function takes H1
bars in broker server time (New York + 7h) and returns keyword arguments for bt.backtest.

Timing convention of bt.backtest: a signal at bar j is filled at the OPEN of bar j+1; flat_bar[i] closes at the
OPEN of bar i. Every signal below uses the calendar (known in advance) and prices up to the decision bar only.

* gotobi_long   – Tokyo fixing (9:55 JST) on "gotobi" days (5th, 10th, ..., 25th, month end; weekend -> previous
                  Friday): importers buy USD before the fix, the yen weakens into it (Ito & Yamada 2017,
                  NBER w22820; Bessho, Sugimoto & Suzuki 2023, arXiv 2301.13204). Long from JST hour a to 10:00.
* gotobi_fade   – the same days, short from 10:00 JST (after the fix) to JST hour b (reversal of the pre-fix move).
* session       – currencies depreciate during their local trading hours (Breedon & Ranaldo 2013, JMCB 45(5)):
                  long EURJPY in Tokyo hours (yen weak), short in European hours (euro weak).
* intraday_mom  – the return of the first part of the trading day predicts the rest (Gao, Han, Li & Zhou 2018,
                  JFE; Elaut, Froemmel & Lampaert 2018, JFM for FX): trade the sign of open(02 server)->bar k.
* monthend_fix  – last business day of the month: the move into the London 4 pm WM/R fix partly reverses after
                  it (Evans 2018; Melvin & Prins 2015, JFE): trade against the 14:00-16:00 London move.
"""
import numpy as np, pandas as pd
import strategies as S


def local_times(idx, tz):
    """Server-time index -> wall clock in time zone `tz` (server = New York + 7h)."""
    ny = (idx - pd.Timedelta(hours=7)).tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward")
    loc = ny.tz_convert(tz).tz_localize(None)
    s = pd.Series(loc, index=idx)
    return pd.DatetimeIndex(s.ffill().bfill().values)       # the ambiguous NY hour once a year -> neighbour


def gotobi_days(dates):
    """Boolean array: date (normalised) is a gotobi day. Weekend dates move to the previous Friday.
    Japanese public holidays are ignored (not available offline)."""
    d = pd.DatetimeIndex(dates).normalize()
    years = range(d.year.min(), d.year.max() + 1)
    days = set()
    for y in years:
        for m in range(1, 13):
            last = (pd.Timestamp(y, m, 1) + pd.offsets.MonthEnd(0))
            for t in [pd.Timestamp(y, m, k) for k in (5, 10, 15, 20, 25)] + [last]:
                while t.dayofweek >= 5:
                    t -= pd.Timedelta(days=1)
                days.add(t)
    return np.array([x in days for x in d])


def last_business_days(dates):
    d = pd.DatetimeIndex(dates).normalize()
    out = set()
    for y in range(d.year.min(), d.year.max() + 1):
        for m in range(1, 13):
            t = pd.Timestamp(y, m, 1) + pd.offsets.MonthEnd(0)
            while t.dayofweek >= 5:
                t -= pd.Timedelta(days=1)
            out.add(t)
    return np.array([x in out for x in d])


def _sig(at):
    """Entry wanted at the OPEN of bar i -> signal at bar i-1."""
    s = np.zeros(len(at), bool); s[:-1] = at[1:]; return s


def _weekend(df):
    h = df.index.hour.values; dow = df.index.dayofweek.values
    return (dow == 4) & (h >= 21)


def _window(df, tz, h0, h1, day_mask=None):
    """Enter at the open of local hour h0, flat at the open of local hour h1 (same local day)."""
    L = local_times(df.index, tz)
    lh = L.hour.values
    ent = lh == h0
    if day_mask is not None:
        ent &= day_mask(L)
    flat = (lh == h1) | _weekend(df)
    return ent, flat


def gotobi_long(df, p):
    ent, flat = _window(df, "Asia/Tokyo", int(p["a"]), 10, gotobi_days)
    z = np.zeros(len(df), bool)
    return dict(long_e=_sig(ent), short_e=z, sl_d=0.0, flat_bar=flat, no_entry=z)


def gotobi_fade(df, p):
    ent, flat = _window(df, "Asia/Tokyo", 10, int(p["b"]), gotobi_days)
    z = np.zeros(len(df), bool)
    return dict(long_e=z, short_e=_sig(ent), sl_d=0.0, flat_bar=flat, no_entry=z)


def session(df, p):
    side = p["side"]
    if side == "tokyo_long":
        ent, flat = _window(df, "Asia/Tokyo", int(p["h0"]), int(p["h1"]))
    else:
        ent, flat = _window(df, "Europe/London", int(p["h0"]), int(p["h1"]))
    ent &= df.index.dayofweek.values < 5
    z = np.zeros(len(df), bool)
    s = _sig(ent)
    return dict(long_e=s if side == "tokyo_long" else z, short_e=s if side != "tokyo_long" else z, sl_d=0.0,
                flat_bar=flat, no_entry=z)


def intraday_mom(df, p):
    """Server day starts at 02:00 (after the rollover hours). Decision at the close of bar k-1 (= open of k)."""
    k = int(p["k"]); h = df.index.hour.values
    day = df.index.normalize()
    o2 = df.open.where(h == 2).groupby(day).transform("first")
    r1 = (df.close - o2).values                                     # known at the close of bar k-1
    D = S.daily(df)
    atr_d = (D.high - D.low).rolling(20).mean()
    thr = p.get("m", 0.0) * S.to_bars(df, atr_d).values             # completed days only
    dec = (h == k - 1) & (df.index.dayofweek.values < 5)
    big = np.abs(r1) >= np.nan_to_num(thr, nan=np.inf)
    le = dec & big & (r1 > 0); se = dec & big & (r1 < 0)
    flat = (h == int(p.get("exit", 21))) | _weekend(df)
    z = np.zeros(len(df), bool)
    return dict(long_e=le, short_e=se, sl_d=0.0, flat_bar=flat, no_entry=z)


def monthend_fix(df, p):
    L = local_times(df.index, "Europe/London")
    lh = L.hour.values
    lbd = last_business_days(L)
    # decision at the close of the London 15:00 bar (= 16:00, the fix): move since the open of the 14:00 bar
    o14 = pd.Series(np.where(lh == 14, df.open.values, np.nan), index=df.index).ffill(limit=2).values
    r = df.close.values - o14
    dec = lbd & (lh == 15)
    le = dec & (r < 0); se = dec & (r > 0)
    flat = (lh == int(p["exit"])) | _weekend(df)
    z = np.zeros(len(df), bool)
    return dict(long_e=le, short_e=se, sl_d=0.0, flat_bar=flat, no_entry=z)


FAMILIES = dict(gotobi_long=gotobi_long, gotobi_fade=gotobi_fade, session=session, intraday_mom=intraday_mom,
                monthend_fix=monthend_fix)

# pre-registered grid (research/grid/PREREG3.md). A config is a list of sleeves (family, params); several sleeves
# are traded side by side at full size each.
GRID = {
    "b01_gotobi_long_7": [("gotobi_long", dict(a=7))],
    "b02_gotobi_long_8": [("gotobi_long", dict(a=8))],
    "b03_gotobi_long_9": [("gotobi_long", dict(a=9))],
    "b04_gotobi_fade_12": [("gotobi_fade", dict(b=12))],
    "b05_gotobi_fade_15": [("gotobi_fade", dict(b=15))],
    "b06_tokyo_long_9_15": [("session", dict(side="tokyo_long", h0=9, h1=15))],
    "b07_tokyo_long_9_12": [("session", dict(side="tokyo_long", h0=9, h1=12))],
    "b08_europe_short_8_17": [("session", dict(side="europe_short", h0=8, h1=17))],
    "b09_europe_short_8_12": [("session", dict(side="europe_short", h0=8, h1=12))],
    "b10_tokyo_long_europe_short": [("session", dict(side="tokyo_long", h0=9, h1=15)),
                                    ("session", dict(side="europe_short", h0=8, h1=17))],
    "b11_imom_k10": [("intraday_mom", dict(k=10, m=0.0))],
    "b12_imom_k14": [("intraday_mom", dict(k=14, m=0.0))],
    "b13_imom_k17": [("intraday_mom", dict(k=17, m=0.0))],
    "b14_imom_k10_m025": [("intraday_mom", dict(k=10, m=0.25))],
    "b15_imom_k14_m025": [("intraday_mom", dict(k=14, m=0.25))],
    "b16_imom_k17_m025": [("intraday_mom", dict(k=17, m=0.25))],
    "b17_monthend_fix_18": [("monthend_fix", dict(exit=18))],
    "b18_monthend_fix_20": [("monthend_fix", dict(exit=20))],
}
