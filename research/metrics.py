"""Performance metrics from a trade list (net pips per trade, fixed unit size).
Daily P&L = sum of net pips of trades CLOSED that day; Sharpe/Sortino use every business day of the period
(zero-P&L days included), annualised with sqrt(252). Max drawdown on the daily closed-trade equity curve.
Exposure = share of hours with at least one position open. Regime = trailing 60-day D1 trend z-score of EURJPY
(bull z > 1, bear z < -1, else sideways), computed only from past closes."""
import numpy as np, pandas as pd
import common as C


def pf(x):
    g, l = x[x > 0].sum(), -x[x < 0].sum()
    return float(g / l) if l > 0 else (np.inf if g > 0 else np.nan)


def daily_pnl(tr, start, end):
    days = pd.bdate_range(start, end)
    d = tr.groupby(pd.DatetimeIndex(tr.exit_time).normalize()).net_pips.sum() if len(tr) else pd.Series(dtype=float)
    return d.reindex(days, fill_value=0.0)


def max_dd(eq):
    peak = np.maximum.accumulate(np.r_[0.0, eq])[1:]
    return float((peak - eq).max()) if len(eq) else 0.0


def regime_series(d1_close):
    r = np.log(d1_close).diff()
    z = (np.log(d1_close) - np.log(d1_close).shift(60)) / (r.rolling(250, min_periods=60).std() * np.sqrt(60))
    return pd.Series(np.where(z > 1, "bull", np.where(z < -1, "bear", "side")), index=d1_close.index).where(z.notna())


def exposure(tr, start, end):
    if not len(tr):
        return 0.0
    hrs = pd.date_range(start, end, freq="h")
    hrs = hrs[hrs.dayofweek < 5]
    a = np.searchsorted(hrs.values, pd.DatetimeIndex(tr.entry_time).values)
    b = np.searchsorted(hrs.values, pd.DatetimeIndex(tr.exit_time).values)
    m = np.zeros(len(hrs) + 1)
    np.add.at(m, a, 1); np.add.at(m, b, -1)
    return float((np.cumsum(m)[:-1] > 0).mean())


def summarize(tr, start, end, regimes=None):
    tr = tr[(tr.entry_time >= start) & (tr.entry_time <= end)]
    x = tr.net_pips.values
    d = daily_pnl(tr, start, end)
    eq = d.cumsum().values
    years = max((pd.Timestamp(end) - pd.Timestamp(start)).days / 365.25, 1e-9)
    sd = d.std(); dn = np.sqrt((np.minimum(d, 0) ** 2).mean())
    mdd = max_dd(eq)
    out = dict(trades=len(x), net_pips=float(x.sum()), pf=pf(x), win_rate=float((x > 0).mean()) if len(x) else np.nan,
               expectancy=float(x.mean()) if len(x) else np.nan,
               t_stat=float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 2 and x.std() > 0 else np.nan,
               sharpe=float(d.mean() / sd * np.sqrt(252)) if sd > 0 else np.nan,
               sortino=float(d.mean() / dn * np.sqrt(252)) if dn > 0 else np.nan,
               max_dd=mdd, annual_pips=float(x.sum() / years),
               calmar=float(x.sum() / years / mdd) if mdd > 0 else np.nan,
               exposure=exposure(tr, start, end), trades_per_year=len(x) / years,
               long_net=float(x[tr.dir.values > 0].sum()), short_net=float(x[tr.dir.values < 0].sum()),
               pf_long=pf(x[tr.dir.values > 0]), pf_short=pf(x[tr.dir.values < 0]),
               avg_cost=float(tr.cost_pips.mean()) if "cost_pips" in tr and len(tr) else np.nan)
    if len(tr):
        yr = tr.groupby(pd.DatetimeIndex(tr.entry_time).year).net_pips.sum()
        out["years"] = {int(k): round(float(v), 1) for k, v in yr.items()}
        out["pos_years"] = float((yr > 0).mean())
        mo = d.groupby(d.index.to_period("M")).sum()
        out["pos_months"] = float((mo > 0).mean())
    if regimes is not None and len(tr):
        rg = regimes.reindex(pd.DatetimeIndex(tr.entry_time).normalize()).values
        for r in ("bull", "bear", "side"):
            xr = x[rg == r]
            out[f"{r}_n"] = int(len(xr)); out[f"{r}_net"] = float(xr.sum()); out[f"{r}_pf"] = pf(xr)
    return out


def by_split(tr, splits=C.DEV_SPLITS, regimes=None):
    return {k: summarize(tr, *C.SPLITS[k], regimes=regimes) for k in splits}


COLS = ["trades", "net_pips", "pf", "sharpe", "sortino", "max_dd", "calmar", "expectancy", "t_stat", "win_rate",
        "exposure", "pos_months"]


def table(rows, cols=COLS):
    """rows: {name: summary dict} -> formatted DataFrame."""
    df = pd.DataFrame({k: {c: v.get(c, np.nan) for c in cols} for k, v in rows.items()}).T
    return df
