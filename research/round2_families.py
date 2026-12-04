"""Round 2, part B (research/grid/PREREG3.md): published trading rules (research/families2.py) on EURJPY 2008-2026,
walk-forward selection among them, and the same selection on USDJPY / GBPJPY (public H1, 2008-2023) as an
independent check.

  python research/round2_families.py --synthetic    # code check on a random walk (no real result is printed)
  python research/round2_families.py                # the pre-registered run, writes results/round2_families.json
"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "research")
import common as C, metrics as M, robust as R, bt, families2 as F
from grid_select import dsr

MIN_TRADES = 40
SCORE_FROM = "2008-01-01"
PAIRS = {  # symbol: (spread floor in pips, first selection year, end of data)
    "EURJPY": (C.SPREAD_FLOOR, 2012, "2026-12-04 23:59"),
    "USDJPY": (0.6, 2012, "2023-08-31 23:59"),
    "GBPJPY": (1.5, 2012, "2023-08-31 23:59"),
}


def data(symbol, synthetic=False):
    df = C.h1_extended() if symbol == "EURJPY" else C.public_h1(symbol)
    df = df[df.index >= "2007-10-01"]
    if synthetic:                                    # random walk with the same timestamps and volatility
        rng = np.random.default_rng(1)
        r = rng.normal(0, df.close.pct_change().std(), len(df))
        c = df.close.iloc[0] * np.exp(np.cumsum(r)); o = np.r_[c[0], c[:-1]]
        w = (df.high - df.low).values
        df = df.assign(open=o, close=c, high=np.maximum(o, c) + w / 4, low=np.minimum(o, c) - w / 4)
    return df


def trades(df, sleeves, floor):
    parts = []
    for fam, p in sleeves:
        spec = F.FAMILIES[fam](df, p)
        parts.append(bt.backtest(df, spread_floor=floor, **spec).assign(sleeve=fam))
    return pd.concat(parts).sort_values("entry_time").reset_index(drop=True)


def score(tr, y):
    w = tr[(tr.exit_time < f"{y}-01-01") & (tr.entry_time >= SCORE_FROM)]
    if len(w) < MIN_TRADES:
        return np.nan
    d = M.daily_pnl(w, SCORE_FROM, f"{y - 1}-12-31")
    return float(d.mean() / d.std() * np.sqrt(252)) if d.std() > 0 else np.nan


def stitch(T, k, years):
    parts, chosen = [], {}
    for y in years:
        s = pd.Series({n: score(t, y) for n, t in T.items()}).dropna().sort_values(ascending=False)
        s = s[s > 0]                                   # nothing with a positive past Sharpe -> stay flat that year
        pick = list(s.index[:k]); chosen[y] = {n: round(float(s[n]), 2) for n in pick}
        for n in pick:
            t = T[n]; t = t[t.entry_time.dt.year == y].copy()
            t["net_pips"] = t.net_pips / len(pick); t["config"] = n
            parts.append(t)
    cols = next(iter(T.values())).columns
    return (pd.concat(parts) if parts else pd.DataFrame(columns=cols)).sort_values("entry_time"), chosen


def equal_all(T):
    return pd.concat([t.assign(net_pips=t.net_pips / len(T), config=n) for n, t in T.items()]).sort_values("entry_time")


def criterion(r_all, r_recent, r_eq):
    ok = r_all["pf"] >= 1.15 and r_all["t_stat"] >= 2 and r_all["sharpe"] > r_eq["sharpe"] and r_recent["net_pips"] > 0
    return bool(ok)


def run_pair(symbol, synthetic):
    floor, y0, end = PAIRS[symbol]
    df = data(symbol, synthetic)
    T = {n: trades(df, sl, floor) for n, sl in F.GRID.items()}
    years = range(y0, int(end[:4]) + 1)
    start = f"{y0}-01-01"
    per = {f"{y0}-{end[:4]}": (start, end), f"{y0}-2019": (start, "2019-12-31 23:59"),
           f"2020-{end[:4]}": ("2020-01-01", end)}
    if symbol == "EURJPY":
        per["2024-2026"] = ("2024-01-01", end)
    strat = {}
    strat["select top1"], ch1 = stitch(T, 1, years)
    strat["select top3"], ch3 = stitch(T, 3, years)
    strat["all configs equal weight"] = equal_all(T)
    out = dict(chosen_top1=ch1, chosen_top3=ch3, results={}, configs={})
    show = ["trades", "net_pips", "pf", "sharpe", "max_dd", "t_stat", "pos_months", "avg_cost"]
    print(f"\n######## {symbol}  (spread floor {floor} pip{'  SYNTHETIC RANDOM WALK' if synthetic else ''})")
    for lab, (a, b) in per.items():
        rows = {k: M.summarize(v, a, b) for k, v in strat.items()}
        out["results"][lab] = rows
        print(f"== {lab}"); print(pd.DataFrame(rows).T[show].astype(float).round(2).to_string())
    full = list(per)[0]; recent = "2024-2026" if symbol == "EURJPY" else f"2020-{end[:4]}"
    rr = out["results"]
    out["criterion"] = {k: criterion(rr[full][k], rr[recent][k], rr[full]["all configs equal weight"])
                        for k in ("select top1", "select top3")}
    print("criterion met:", out["criterion"])
    for k, v in strat.items():
        t = v[v.entry_time >= start]
        out["results"][k + " MC"] = R.mc_blocks(M.daily_pnl(t, start, end))
        print(f"MC {k}: P(loss) {out['results'][k + ' MC']['p_loss']:.1%}, Sharpe p5 {out['results'][k + ' MC']['sharpe_p5']:.2f}")
    per_cfg = {n: M.summarize(t, start, end) for n, t in T.items()}
    out["configs"] = per_cfg
    tab = pd.DataFrame(per_cfg).T[show].astype(float).sort_values("sharpe", ascending=False)
    print(f"== every configuration {full} (information only, not used to choose)")
    print(tab.round(2).to_string())
    best = tab.index[0]
    out["dsr_best_config"] = dict(config=best, n=len(T), dsr=dsr(T[best], len(T), tab.sharpe.std(), start, end))
    print(f"hindsight best {best}: DSR (N={len(T)}) {out['dsr_best_config']['dsr']:.3f}")
    print("top1 per year:", {y: list(v)[0] if v else None for y, v in ch1.items()})
    return out, T


if __name__ == "__main__":
    syn = "--synthetic" in sys.argv
    res = {"rule": dict(min_trades=MIN_TRADES, score_from=SCORE_FROM, pairs=PAIRS, grid=list(F.GRID))}
    for sym in PAIRS:
        res[sym], T = run_pair(sym, syn)
        if sym == "EURJPY" and not syn:
            for n, t in T.items():
                t.to_csv(C.RES / "round2_families" / f"{n}.csv.gz", index=False) if (C.RES / "round2_families").mkdir(
                    exist_ok=True) is None else None
    C.save_json(C.RES / ("round2_families_synthetic.json" if syn else "round2_families.json"), res)
