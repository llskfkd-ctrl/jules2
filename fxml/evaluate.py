"""Trading evaluation of the walk-forward predictions (fxml/wf.py output).

Scores: each model's probability is turned into a percentile rank within the pool of that model's OWN
out-of-sample predictions of the previous two years (causal, no calibration on the year itself). Ensembles:
  soft  = mean rank of the models, re-ranked against its own past pool; trade the top q of bars
  hard  = vote: a model votes for a side if its rank >= 0.8; trade when >= 3 of 5 vote for it and < 3 for the other
Rule: when flat and outside the no-entry hours, long if the long score passes and beats the short score (short
symmetric). Exits: stop sl*ATR14, target tp*ATR14, time limit T bars, flat Friday 21:00 (research/bt.py).

  python -m fxml.evaluate dev                # development menu (years <= 2023 only)
"""
import sys, itertools
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research"))
import common as C, metrics as M, bt                    # noqa: E402
from fxml import wf                                     # noqa: E402
from fxml.models import MODELS                          # noqa: E402

SPLITS = {"fit": ("2012-01-01", "2021-12-31 23:59"), "val": ("2022-01-01", "2023-12-31 23:59")}
QS = (0.05, 0.10, 0.20)
ENS = ("soft5", "hard3of5")


def ranks(v, years, pool_years=2):
    """Percentile rank of v[t] within the values of the previous `pool_years` years (NaN-free)."""
    out = np.full(len(v), np.nan)
    for y in np.unique(years):
        pool = v[(years >= y - pool_years) & (years < y)]
        pool = np.sort(pool[~np.isnan(pool)])
        cur = years == y
        if len(pool) < 500:
            continue
        r = np.searchsorted(pool, v[cur], side="right") / len(pool)
        out[cur] = np.where(np.isnan(v[cur]), np.nan, r)            # missing stays missing
    return out


def scores(P, models, ens, q):
    yrs = P.index.year.values
    S = {}
    for side in ("L", "S"):
        R = np.column_stack([ranks(P[f"{m}_{side}"].values, yrs) for m in models])
        if ens.startswith("soft") or ens == "single":
            S[side] = ranks(np.nanmean(R, axis=1) if R.shape[1] > 1 else R[:, 0], yrs)
        else:
            S[side] = np.where(np.isnan(R).all(axis=1), np.nan, (R >= 0.8).sum(axis=1)).astype(float)
    if ens.startswith("hard"):
        k = int(ens[4])
        le = (S["L"] >= k) & ~(S["S"] >= k)
        se = (S["S"] >= k) & ~(S["L"] >= k)
    else:
        thr = 1 - q
        sl_, ss_ = np.nan_to_num(S["L"], nan=-1), np.nan_to_num(S["S"], nan=-1)
        le = (sl_ >= thr) & (sl_ > ss_)
        se = (ss_ >= thr) & (ss_ > sl_)
    el = P["elig"].values.astype(bool)
    return le & el, se & el


def backtest(df, P, geom, le, se):
    g = wf.GEOM[geom]
    d = df.loc[P.index]
    A = wf.atr(df, 14).reindex(P.index).values          # ATR on the full history (warm-up)
    flat, no_entry = wf.masks(P.index)
    return bt.backtest(d, le, se, sl_d=g["sl"] * A, tp_d=g["tp"] * A, max_hold=g["T"], flat_bar=flat,
                       no_entry=no_entry, spread_floor=wf.FLOOR.get(SYMBOL, C.SPREAD_FLOOR))


SYMBOL = "EURJPY"


def menu(geoms=("G1", "G2", "G3")):
    """The pre-registered development menu: 3 geometries x 2 ensembles x 3 q (hard ignores q -> 1 entry)."""
    for g in geoms:
        for e in ENS:
            for q in (QS if e == "soft5" else (None,)):
                yield g, e, q


def dev():
    df = wf.load(SYMBOL)
    rows, info = {}, {}
    runs = [(g, "") for g in ("G1", "G2", "G3", "G4", "G5")] + [(g, "_pool") for g in ("G2", "G4", "G5")]
    for g, tag in runs:
        f = wf.OUT / f"oos_{g}_{SYMBOL}{tag}.pkl.gz"
        if not f.exists():
            print("missing", f); continue
        P = pd.read_pickle(f); P = P[P.index < "2024-01-01"]
        for _, e, q in [x for x in menu((g,))]:
            le, se = scores(P, MODELS, e, q)
            tr = backtest(df, P, g, le, se)
            key = f"{g}{tag} {e} q={q}"
            rows[key] = {s: M.summarize(tr, a, b) for s, (a, b) in SPLITS.items()}
        for m in MODELS:                            # single models, information only
            le, se = scores(P, (m,), "single", 0.10)
            tr = backtest(df, P, g, le, se)
            info[f"{g}{tag} {m} q=0.1"] = {s: M.summarize(tr, a, b) for s, (a, b) in SPLITS.items()}
    show = ["trades", "net_pips", "pf", "sharpe", "max_dd", "t_stat"]

    def tab(R):
        return pd.DataFrame({k: {f"{s}_{c}": v[s][c] for s in SPLITS for c in show} for k, v in R.items()}).T

    print("== pre-registered menu (selection by fit Sharpe)")
    t = tab(rows).astype(float).sort_values("fit_sharpe", ascending=False); print(t.round(2).to_string())
    print("\n== single models (information only)")
    print(tab(info).astype(float).round(2).to_string())
    ok = t[(t.fit_trades >= 150) & (t.val_sharpe > 0) & (t.fit_t_stat >= 2)]
    choice = ok.index[0] if len(ok) else None
    print(f"\nvariants tried: {len(t)}; passing the gate (fit trades >= 150, val Sharpe > 0, fit t >= 2):",
          list(ok.index), "-> chosen:", choice)
    C.save_json(Path(__file__).resolve().parent / "out" / "dev_results.json",
                dict(menu=rows, singles=info, chosen=choice))
    return t


if __name__ == "__main__":
    if sys.argv[1] == "dev":
        dev()
