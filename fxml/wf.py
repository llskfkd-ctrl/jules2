"""Walk-forward training of the model zoo (fxml/models.py) on triple-barrier outcomes (fxml/labels.py).

Every January of year Y each model is trained on all bars from 2008-01-01 to Y-01-01 MINUS the last T+2 bars
(purging: their outcomes need prices after the cut), separately for long and short outcomes (> 0 = success), and
predicts every bar of year Y. Nothing of year Y or later is used for the model of year Y.

  python -m fxml.wf G1 2011 2023           # development years only (writes fxml/out/oos_<cfg>_<sym>.pkl.gz)
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research"))
import common as C                                   # noqa: E402
from fxml.features import make_features, atr          # noqa: E402
from fxml.labels import outcomes                      # noqa: E402
from fxml import models as MZ                         # noqa: E402

OUT = Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True)
GEOM = {"G1": dict(sl=1.5, tp=2.0, T=24), "G2": dict(sl=2.0, tp=3.0, T=48), "G3": dict(sl=1.0, tp=1.5, T=12),
        # iteration 2 (DEV_PLAN.md): longer horizons
        "G4": dict(sl=2.5, tp=4.0, T=96), "G5": dict(sl=2.0, tp=4.0, T=72)}
TRAIN_FROM = "2008-01-01"
ROLL_HOURS = (22, 23, 0, 1)


def masks(idx):
    h = idx.hour.values; dow = idx.dayofweek.values
    flat = (dow == 4) & (h >= 21)
    no_entry = np.isin(h, ROLL_HOURS) | ((dow == 4) & (h >= 19)) | (dow >= 5)
    return flat, no_entry


def load(symbol="EURJPY"):
    if symbol == "EURJPY":
        df = C.h1_extended()
    elif symbol == "AUDJPY":
        d = pd.read_csv(C.RAW / "ejtrader2" / "AUDJPYh1.csv", parse_dates=["Date"]).set_index("Date")
        d.index.name = "time"; df = d[["open", "high", "low", "close"]] / 1000.0
    else:
        df = C.public_h1(symbol)
    df = df[~df.index.duplicated()].sort_index()
    return df[df.index >= "2007-08-01"]


FLOOR = {"EURJPY": C.SPREAD_FLOOR, "USDJPY": 0.6, "GBPJPY": 1.5, "AUDJPY": 1.0}


def prepare(df, symbol, geom):
    X = make_features(df[["open", "high", "low", "close"]])
    A = atr(df, 14).values
    flat, no_entry = masks(df.index)
    g = GEOM[geom]
    RL, RS = outcomes(df, A, flat, g["sl"], g["tp"], g["T"], FLOOR[symbol], C.COMMISSION + C.SLIPPAGE)
    return X, A, flat, no_entry, RL, RS


def _train_rows(idx, elig, R, Y, T):
    cut = idx.searchsorted(pd.Timestamp(f"{Y}-01-01"))
    tr = np.zeros(len(idx), bool)
    tr[idx.searchsorted(pd.Timestamp(TRAIN_FROM)):max(cut - T - 2, 0)] = True
    return tr & elig & ~np.isnan(R)


def fit_year(X, RL, RS, elig, idx, Y, T, models=MZ.MODELS, n_jobs=2, symbol="", geom="", extra=()):
    """Models of year Y: trained on bars from TRAIN_FROM to Y-01-01, the last T+2 bars before the cut purged.
    extra = [(X, RL, RS, elig, idx), ...] of other pairs whose rows are added to the training set (pooling)."""
    fitted = {}
    for side, k in (("L", 1), ("S", 2)):
        parts = [(X, RL, RS, elig, idx)] + list(extra)
        Xs, ys = [], []
        for (Xp, RLp, RSp, ep, ip) in parts:
            R = (Xp, RLp, RSp)[k]
            rows = _train_rows(ip, ep, R, Y, T)
            Xs.append(Xp.values[rows]); ys.append((R[rows] > 0).astype(int))
        Xt, y = np.vstack(Xs), np.concatenate(ys)
        rows = np.ones(len(y), bool)
        for m in models:
            t0 = time.time()
            mdl = MZ.build(m, seed=Y, n_jobs=n_jobs)
            mdl.fit(Xt, y)
            fitted[(m, side)] = mdl
            print(f"{symbol} {geom} {Y} {side} {m}: n={rows.sum()} base={y.mean():.3f} {time.time() - t0:.0f}s",
                  flush=True)
    return fitted


def run(symbol, geom, y0, y1, models=MZ.MODELS, n_jobs=2, tag="", pool=()):
    df = load(symbol)
    X, A, flat, no_entry, RL, RS = prepare(df, symbol, geom)
    extra = []
    for p in pool:                                   # other pairs only ADD training rows (never predicted)
        dp = load(p)
        Xp, Ap, _, nep, RLp, RSp = prepare(dp, p, geom)
        extra.append((Xp, RLp, RSp, (~nep) & (Ap > 0), dp.index))
    T = GEOM[geom]["T"]
    idx = df.index
    elig = (~no_entry) & (A > 0)
    out = pd.DataFrame(index=idx); out["RL"] = RL; out["RS"] = RS; out["elig"] = elig
    for m in models:
        out[f"{m}_L"] = np.nan; out[f"{m}_S"] = np.nan
    for Y in range(y0, y1 + 1):
        cut = idx.searchsorted(pd.Timestamp(f"{Y}-01-01"))
        end = idx.searchsorted(pd.Timestamp(f"{Y + 1}-01-01"))
        te = np.zeros(len(idx), bool); te[cut:end] = True
        te &= elig
        if not te.any():
            continue
        fitted = fit_year(X, RL, RS, elig, idx, Y, T, models, n_jobs, symbol, geom, extra)
        for (m, side), mdl in fitted.items():
            out.loc[te, f"{m}_{side}"] = mdl.predict_proba(X.values[te])[:, 1]
    f = OUT / f"oos_{geom}_{symbol}{tag}.pkl.gz"
    out[(out.index >= f"{y0}-01-01") & (out.index < f"{y1 + 1}-01-01")].to_pickle(f)
    return f


if __name__ == "__main__":
    geom, y0, y1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    sym = sys.argv[4] if len(sys.argv) > 4 else "EURJPY"
    tag = sys.argv[5] if len(sys.argv) > 5 else ""
    pool = tuple(p for p in (sys.argv[6].split(",") if len(sys.argv) > 6 else []) if p)
    print(run(sym, geom, y0, y1, tag=tag, pool=pool))
