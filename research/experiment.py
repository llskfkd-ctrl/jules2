"""Experiment runner + registry. Every run is appended to research/results/registry.jsonl with all parameters,
seed, data hash, git revision and metrics per DEVELOPMENT split (train_ext, train, fit=train_ext+train, val).

dev_data() is the ONLY loader research scripts use: it truncates the data at the end of the validation period,
so nothing in the test period (2024+) can influence features, signals or selection."""
import hashlib, json, time
from functools import lru_cache
import numpy as np, pandas as pd
import common as C, bt, metrics as M, strategies as S

FIT = ("2008-01-01", "2021-12-31")
REG = C.RES / "registry.jsonl"
DEV_END = pd.Timestamp(C.SPLITS["val"][1]) + pd.Timedelta(hours=23, minutes=59)


@lru_cache(maxsize=2)
def dev_data():
    df = C.h1_extended()
    return df[df.index <= DEV_END]


@lru_cache(maxsize=1)
def regimes():
    return M.regime_series(S.daily(dev_data()).close)


def exp_id(family, params, kw):
    s = json.dumps(dict(f=family, p=params, k=kw), sort_keys=True, default=str)
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def evaluate(tr, with_regimes=False):
    rg = regimes() if with_regimes else None
    out = {k: M.summarize(tr, *C.SPLITS[k], regimes=rg) for k in ("train_ext", "train", "val")}
    out["fit"] = M.summarize(tr, *FIT, regimes=rg)
    return out


def run(family, params, log=True, tag="", seed=None, df=None, with_regimes=False, **kw):
    df = dev_data() if df is None else df
    t0 = time.time()
    spec = S.FAMILIES[family](df, params)
    spec.update(kw)
    tr = bt.backtest(df, **spec)
    res = evaluate(tr, with_regimes)
    if log:
        rec = dict(id=exp_id(family, params, {k: v for k, v in kw.items()}), time=pd.Timestamp.now().isoformat(),
                   tag=tag, family=family, params=params, bt_kwargs={k: v for k, v in kw.items()}, seed=seed,
                   git=C.git_rev(), data=data_fingerprint(), seconds=round(time.time() - t0, 2),
                   metrics={k: {m: v.get(m) for m in M.COLS + ["annual_pips", "pos_years"]} for k, v in res.items()})
        with open(REG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=float) + "\n")
    return tr, res


@lru_cache(maxsize=1)
def data_fingerprint():
    return dict(broker_h1=C.file_hash(C.DATA / "EURJPY_H1.csv"),
                public_h1=C.file_hash(C.RAW / "snowguru" / "EURJPY_H1.csv"), dev_end=str(DEV_END))


def objective(res, min_trades=150):
    """Training objective (fit period 2008-2021 only): daily Sharpe, penalised for few trades and for
    losing years. Validation is NEVER part of the objective."""
    f = res["fit"]
    if f["trades"] < min_trades or not np.isfinite(f.get("sharpe", np.nan)):
        return -5.0
    years = res["fit"].get("years", {})
    neg = np.mean([v < 0 for v in years.values()]) if years else 1
    return float(f["sharpe"] - 0.5 * max(0.0, neg - 0.3))
