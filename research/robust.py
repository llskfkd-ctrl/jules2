"""Robustness battery for a candidate on DEVELOPMENT data only (<= 2023-12-31):
  costs x1.5 / x2 / +1 pip, entry delay 1-2 bars, ML seeds, 1-D parameter sweeps, Monte Carlo (trade bootstrap
  and 20-day block bootstrap of daily P&L), market regimes, per-year stability, a second independent data feed
  (public H1, 2017-2023) and other JPY pairs (GBPJPY, USDJPY, public H1 2008-2023) with frozen parameters.

  python research/robust.py <candidate.json>
"""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "research")
import common as C, experiment as X, metrics as M, candidate as K, meta as MT, strategies as S

SHOW = ["trades", "net_pips", "pf", "sharpe", "max_dd", "calmar", "expectancy", "pos_months"]


def ev(tr, splits=("fit", "val")):
    r = X.evaluate(tr)
    return {k: r[k] for k in splits}


def mc_trades(x, n=5000, seed=11):
    rng = np.random.default_rng(seed)
    tot, dd = np.empty(n), np.empty(n)
    for i in range(n):
        s = rng.choice(x, len(x), replace=True)
        eq = np.cumsum(s); tot[i] = eq[-1]; dd[i] = M.max_dd(eq)
    return dict(p_loss=float((tot <= 0).mean()), total_p5=float(np.percentile(tot, 5)),
                total_p50=float(np.median(tot)), dd_p50=float(np.median(dd)), dd_p95=float(np.percentile(dd, 95)))


def mc_blocks(d, n=5000, block=20, seed=12):
    rng = np.random.default_rng(seed)
    v = d.values; L = len(v); nb = int(np.ceil(L / block))
    sh = np.empty(n); tot = np.empty(n); dd = np.empty(n)
    for i in range(n):
        st = rng.integers(0, L - block, nb)
        s = np.concatenate([v[a:a + block] for a in st])[:L]
        sh[i] = s.mean() / s.std() * np.sqrt(252) if s.std() > 0 else 0; tot[i] = s.sum(); dd[i] = M.max_dd(np.cumsum(s))
    return dict(sharpe_p5=float(np.percentile(sh, 5)), sharpe_p50=float(np.median(sh)),
                p_loss=float((tot <= 0).mean()), dd_p95=float(np.percentile(dd, 95)))


def sweeps(cand, df, F):
    out = {}
    if cand.get("members"):
        return pd.DataFrame(columns=["fit_sharpe", "val_sharpe", "fit_pf", "val_pf"])
    for k, v in cand["params"].items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v == 0 or k in ("hour",):
            continue
        for f in (0.6, 0.8, 0.9, 1.1, 1.25, 1.5):
            p = dict(cand["params"]); p[k] = max(1, int(round(v * f))) if isinstance(v, int) else v * f
            if "M" in p and "N" in p:
                p["M"] = min(p["M"], 2 * p["N"])
            r = ev(K.build_trades(cand, df, F=F, params=p))
            out[f"{k} x{f}"] = dict(fit_sharpe=r["fit"]["sharpe"], val_sharpe=r["val"]["sharpe"],
                                    fit_pf=r["fit"]["pf"], val_pf=r["val"]["pf"])
    return pd.DataFrame(out).T


def other_feed(cand, symbol, start, extra_cost=0.0):
    p = C.public_h1(symbol)
    prof = C.read_bars("H1").spread_pips.groupby(C.read_bars("H1").index.hour).median()
    p["spread_pips"] = prof.reindex(p.index.hour).values
    p = p[p.index <= X.DEV_END]
    tr = K.build_trades(cand, p, F=MT.feature_matrix(p) if K.needs_features(cand) else None, extra_cost=extra_cost)
    return M.summarize(tr, start, str(p.index[-1]))


def main(path):
    cand = K.load(path); name = cand["name"]
    df = X.dev_data(); F = MT.feature_matrix(df) if K.needs_features(cand) else None
    rows, extra = {}, {}
    base = K.build_trades(cand, df, F=F)
    rows["base"] = ev(base)
    for lab, kw in (("cost x1.5", dict(cost_mult=1.5)), ("cost x2", dict(cost_mult=2.0)),
                    ("cost +1pip", dict(extra_cost=1.0)), ("delay 1 bar", dict(delay=1)),
                    ("delay 2 bars", dict(delay=2))):
        rows[lab] = ev(K.build_trades(cand, df, F=F, **kw))
    if cand.get("meta") or any(m.get("meta") for m in cand.get("members", [])):
        for s in (1, 2, 3, 4):
            rows[f"seed {s}"] = ev(K.build_trades(cand, df, F=F, seed=s))
    for sp in ("fit", "val"):
        print(f"\n== {name}: stress tests, {sp}")
        print(M.table({k: v[sp] for k, v in rows.items()})[SHOW].round(2).to_string())
    rg = X.regimes()
    full = M.summarize(base, "2008-01-01", str(X.DEV_END), regimes=rg)
    extra["regimes"] = {r: dict(n=full[f"{r}_n"], net=full[f"{r}_net"], pf=full[f"{r}_pf"]) for r in ("bull", "bear", "side")}
    extra["years"] = full["years"]
    print("\nregimes 2008-2023:", json.dumps(extra["regimes"], default=lambda x: round(x, 2)))
    print("years:", extra["years"])
    for sp in ("fit", "val"):
        a, b = (X.FIT if sp == "fit" else C.SPLITS["val"])
        t = base[(base.entry_time >= a) & (base.entry_time <= b)]
        extra[f"mc_trades_{sp}"] = mc_trades(t.net_pips.values)
        extra[f"mc_blocks_{sp}"] = mc_blocks(M.daily_pnl(t, a, b))
        print(f"MC {sp}: trades", {k: round(v, 3) for k, v in extra[f'mc_trades_{sp}'].items()},
              "| blocks", {k: round(v, 3) for k, v in extra[f'mc_blocks_{sp}'].items()})
    sw = sweeps(cand, df, F)
    print("\nparameter sweeps (each parameter alone):"); print(sw.round(2).to_string())
    extra["sweep_share_fit_positive"] = float((sw.fit_sharpe > 0).mean())
    extra["sweep_share_val_positive"] = float((sw.val_sharpe > 0).mean())
    feeds = {"EURJPY public feed 2017-2023": other_feed(cand, "EURJPY", "2017-01-01"),
             "GBPJPY public 2008-2023 (+1 pip)": other_feed(cand, "GBPJPY", "2008-01-01", 1.0),
             "USDJPY public 2008-2023": other_feed(cand, "USDJPY", "2008-01-01")}
    print("\nother data / pairs (frozen parameters):")
    print(M.table(feeds)[SHOW].round(2).to_string())
    print("EURJPY broker 2017-2023 for comparison:",
          {k: round(v, 2) for k, v in M.summarize(base, "2017-01-01", str(X.DEV_END)).items() if k in SHOW})
    C.save_json(C.RES / f"robust_{name}.json", dict(candidate=cand, stress={k: v for k, v in rows.items()},
                                                    extra=extra, sweeps=sw.to_dict(), feeds=feeds))


if __name__ == "__main__":
    main(sys.argv[1])
