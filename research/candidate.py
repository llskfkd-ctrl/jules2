"""A candidate = JSON {name, family, params, meta: null | {kind, q, seeds, min_trades, first_year}, sizing}.
build_trades() produces its trade list on any H1 data frame with optional seed / delay / cost stress."""
import json
import numpy as np, pandas as pd
import bt, strategies as S, meta as MT, common as C


def load(path):
    return json.loads(open(path, encoding="utf-8").read())


def needs_features(cand):
    return bool(cand.get("meta")) or any(needs_features(m) for m in cand.get("members", []))


def build_trades(cand, df, seed=0, delay=0, cost_mult=1.0, extra_cost=0.0, F=None, params=None):
    if cand.get("members"):                       # portfolio: weighted sum of independent member strategies
        parts = []
        for m, w in zip(cand["members"], cand["weights"]):
            t = build_trades(m, df, seed, delay, cost_mult, extra_cost, F)
            t = t.assign(net_pips=t.net_pips * w, gross_pips=t.gross_pips * w, cost_pips=t.cost_pips * w,
                         member=m["name"])
            parts.append(t)
        return pd.concat(parts).sort_values("entry_time").reset_index(drop=True)
    spec = S.FAMILIES[cand["family"]](df, params or cand["params"])
    spec.update(delay=delay, cost_mult=cost_mult, extra_cost=extra_cost)
    m = cand.get("meta")
    if not m:
        return bt.backtest(df, **spec)
    tr, _ = MT.meta_filter(df, spec, F=F, kind=m["kind"], q=m["q"], seeds=m.get("seeds", 5), seed0=seed,
                           min_trades=m.get("min_trades", 250), first_year=m.get("first_year", 2012))
    return tr


def risk_scaled(tr, risk_pct=0.5):
    """Fixed-fractional view: every trade risks risk_pct % of equity at its initial stop -> net_pips column is
    replaced by the % return (simple, non-compounded). Requires sl_pips > 0."""
    out = tr.copy()
    out["net_pips"] = np.where(out.sl_pips > 0, out.net_pips / out.sl_pips * risk_pct, 0.0)
    return out
