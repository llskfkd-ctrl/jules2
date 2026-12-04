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
GEOM = {"G1": dict(sl=1.5, tp=2.0, T=24), "G2": dict(sl=2.0, tp=3.0, T=48), "G3": dict(sl=1.0, tp=1.5, T=12)}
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


def fit_year(X, RL, RS, elig, idx, Y, T, models=MZ.MODELS, n_jobs=2, symbol="", geom=""):
    """Models of year Y: trained on bars from TRAIN_FROM to Y-01-01, the last T+2 bars before the cut purged."""
    cut = idx.searchsorted(pd.Timestamp(f"{Y}-01-01"))
    tr = np.zeros(len(idx), bool)
    tr[idx.searchsorted(pd.Timestamp(TRAIN_FROM)):max(cut - T - 2, 0)] = True
    Xv = X.values
    fitted = {}
    for side, R in (("L", RL), ("S", RS)):
        rows = tr & elig & ~np.isnan(R)
        y = (R[rows] > 0).astype(int)
        for m in models:
            t0 = time.time()
            mdl = MZ.build(m, seed=Y, n_jobs=n_jobs)
            mdl.fit(Xv[rows], y)
            fitted[(m, side)] = mdl
            print(f"{symbol} {geom} {Y} {side} {m}: n={rows.sum()} base={y.mean():.3f} {time.time() - t0:.0f}s",
                  flush=True)
    return fitted


def run(symbol, geom, y0, y1, models=MZ.MODELS, n_jobs=2, tag=""):
    df = load(symbol)
    X, A, flat, no_entry, RL, RS = prepare(df, symbol, geom)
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
        fitted = fit_year(X, RL, RS, elig, idx, Y, T, models, n_jobs, symbol, geom)
        for (m, side), mdl in fitted.items():
            out.loc[te, f"{m}_{side}"] = mdl.predict_proba(X.values[te])[:, 1]
    f = OUT / f"oos_{geom}_{symbol}{tag}.pkl.gz"
    out[(out.index >= f"{y0}-01-01") & (out.index < f"{y1 + 1}-01-01")].to_pickle(f)
    return f


if __name__ == "__main__":
    geom, y0, y1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    sym = sys.argv[4] if len(sys.argv) > 4 else "EURJPY"
    tag = sys.argv[5] if len(sys.argv) > 5 else ""
    print(run(sym, geom, y0, y1, tag=tag))
