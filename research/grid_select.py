"""Walk-forward SELECTION over the pre-registered grid (research/grid/PREREG.md). The rule is fixed before the
grid results exist; it is the only thing evaluated, so the stitched result is out-of-sample for the choice of
model / parameters (each configuration's trades are themselves walk-forward out-of-sample from the bot).

Rule, for every year Y = 2020 .. 2026:
  window   = trades CLOSED between 2017-01-01 and Y-01-01 (exclusive) of every configuration
  eligible = configurations with >= MIN_TRADES trades in the window
  score    = annualised Sharpe of the window's daily closed P&L (business days, zero days included)
  top1     = trade year Y with the best-scoring configuration (trades ENTERED in year Y)
  top3     = equal-weight average of the three best (each trade's pips x 1/3)
Benchmarks (no selection): g00_default, and the equal-weight average of ALL configurations.

  python research/grid_select.py            # prints tables, writes research/results/grid_select.json
  python research/grid_select.py --grids grid.json,grid2.json --out grid_select_round2.json   # round 2
"""
import json, sys
import numpy as np, pandas as pd
from scipy.stats import norm, skew, kurtosis
sys.path.insert(0, "research")
import common as C, metrics as M, robust as R

YEARS = range(2020, 2027)
MIN_TRADES = 40
START, END = "2020-01-01", "2026-12-04 23:59"
PERIODS = {"2020-2026": (START, END), "2020-2023": (START, "2023-12-31 23:59"), "2024-2026": ("2024-01-01", END)}


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def load():
    G = {}
    for g in arg("--grids", "grid.json").split(","):
        G.update(json.loads((C.ROOT / "research" / "grid" / g).read_text(encoding="utf-8"))["configs"])
    out = {}
    for name in G:
        f = C.RES / f"orig_{name}" / "trades.csv"
        if f.exists():
            out[name] = pd.read_csv(f, parse_dates=["entry_time", "exit_time"])
    return out


def score(tr, y):
    w = tr[tr.exit_time < f"{y}-01-01"]
    if len(w) < MIN_TRADES:
        return np.nan
    d = M.daily_pnl(w, "2017-01-01", f"{y - 1}-12-31")
    return float(d.mean() / d.std() * np.sqrt(252)) if d.std() > 0 else np.nan


def stitch(T, k):
    parts, chosen = [], {}
    for y in YEARS:
        s = pd.Series({n: score(t, y) for n, t in T.items()}).dropna().sort_values(ascending=False)
        pick = list(s.index[:k]); chosen[y] = {n: round(s[n], 2) for n in pick}
        for n in pick:
            t = T[n]; t = t[t.entry_time.dt.year == y].copy()
            t["net_pips"] = t.net_pips / len(pick); t["config"] = n
            parts.append(t)
    return pd.concat(parts).sort_values("entry_time"), chosen


def equal_all(T):
    parts = []
    for n, t in T.items():
        t = t.copy(); t["net_pips"] = t.net_pips / len(T); t["config"] = n; parts.append(t)
    return pd.concat(parts).sort_values("entry_time")


def dsr(tr, n_trials, sr_std_annual, start, end):
    """Deflated Sharpe ratio (Bailey & Lopez de Prado) of a daily P&L series given n_trials tried."""
    d = M.daily_pnl(tr[(tr.entry_time >= start) & (tr.entry_time <= end)], start, end)
    sr = d.mean() / d.std(); T = len(d); g = 0.5772
    v = sr_std_annual / np.sqrt(252)
    e0 = v * ((1 - g) * norm.ppf(1 - 1 / n_trials) + g * norm.ppf(1 - 1 / (n_trials * np.e)))
    return float(norm.cdf((sr - e0) * np.sqrt(T - 1) / np.sqrt(1 - skew(d) * sr + (kurtosis(d, fisher=False) - 1) / 4 * sr ** 2)))


def main():
    T = load()
    print(f"{len(T)} configurations loaded")
    strat = {}
    strat["select top1"], ch1 = stitch(T, 1)
    strat["select top3"], ch3 = stitch(T, 3)
    if "g00_default" in T:
        strat["default (g00)"] = T["g00_default"]
    strat["all configs equal weight"] = equal_all(T)
    res = {"rule": {"years": list(YEARS), "min_trades": MIN_TRADES}, "chosen_top1": ch1, "chosen_top3": ch3,
           "results": {}, "configs": {}}
    show = ["trades", "net_pips", "pf", "sharpe", "max_dd", "t_stat", "pos_months"]
    for lab, (a, b) in PERIODS.items():
        rows = {k: M.summarize(v, a, b) for k, v in strat.items()}
        res["results"][lab] = rows
        print(f"\n== {lab}"); print(M.table(rows)[show].round(2).to_string())
    for k, v in strat.items():
        t = v[v.entry_time >= START]
        res["results"][k + " MC"] = dict(trades=R.mc_trades(t.net_pips.values), blocks=R.mc_blocks(M.daily_pnl(t, START, END)))
        print(f"MC {k}: P(loss) blocks {res['results'][k + ' MC']['blocks']['p_loss']:.1%}, "
              f"Sharpe p5 {res['results'][k + ' MC']['blocks']['sharpe_p5']:.2f}")
    per = {n: M.summarize(t, START, END) for n, t in T.items()}
    res["configs"] = per
    tab = M.table(per)[show].sort_values("sharpe", ascending=False)
    print("\n== every configuration 2020-2026 (for information; NOT used to choose anything)")
    print(tab.round(2).to_string())
    sd = tab.sharpe.std()
    best = tab.index[0]
    res["dsr_best_config"] = dict(config=best, n=len(T), sr_std=float(sd), dsr=dsr(T[best], len(T), sd, START, END))
    print(f"\nbest single configuration in hindsight: {best}, Deflated Sharpe ratio with N={len(T)}: "
          f"{res['dsr_best_config']['dsr']:.3f}")
    print("\nchosen top1 per year:", ch1)
    C.save_json(C.RES / arg("--out", "grid_select.json"), res)


if __name__ == "__main__":
    main()
