"""Meta-labelling (ML filter) over a primary rule strategy.

1. Run the primary strategy unfiltered -> trades with known net outcome.
2. Walk-forward, yearly: an ML model learns P(net > 0) from the trades whose EXIT happened before the fold start
   (no label leakage), features = the bot's causal H1 indicators (features.make_features) at the decision bar
   + trade direction + daily trend z-scores.
3. Entry signals in the fold are kept only if P >= the q-quantile of the model's predictions on its own training
   trades (threshold fixed before the fold). Then the strategy is backtested again with the filtered signals.
Stochastic models are bagged over `seeds` random seeds; the seed offset is a parameter (robustness test)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from features import make_features          # original bot's indicators (causal, tested)
import bt, strategies as S


def feature_matrix(df):
    F, _ = make_features(df[["open", "high", "low", "close", "volume"]])
    D = S.daily(df)
    lc = np.log(D.close); r1 = lc.diff()
    vol = r1.rolling(60).std()
    for L in (5, 20, 60, 120):
        F[f"d_z{L}"] = S.to_bars(df, (lc - lc.shift(L)) / (vol * np.sqrt(L))).astype("float32").values
    return F


def _model(kind, seed):
    if kind == "logit":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))
    return lgb.LGBMClassifier(n_estimators=200, learning_rate=0.02, num_leaves=7, min_child_samples=40,
                              subsample=0.7, subsample_freq=1, colsample_bytree=0.6, reg_lambda=10,
                              random_state=seed, verbose=-1, n_jobs=1)


def fit_models(kind, Xtr, ytr, seeds, seed0):
    ms = [_model(kind, seed0 * 1000 + k) for k in range(1 if kind == "logit" else seeds)]
    for m in ms:
        m.fit(np.nan_to_num(Xtr), ytr)
    return ms


def predict(ms, X):
    X = np.nan_to_num(np.asarray(X, dtype=float))
    return np.mean([m.predict_proba(X)[:, 1] for m in ms], axis=0)


def training_set(df, spec, F):
    """Unfiltered primary trades + their features at the decision bar (+ direction) and labels (net > 0)."""
    base = bt.backtest(df, **spec)
    pos = df.index.get_indexer(base.entry_time) - 1          # decision bar of each trade
    X0 = np.column_stack([F.values[pos], base.dir.values])
    y0 = (base.net_pips.values > 0).astype(int)
    return base, X0, y0


def year_model(kind, base, X0, y0, start, q, seeds, seed0, min_trades, train_years=0):
    """Model valid from `start`: learns only from trades whose exit happened before `start`.
    Returns (models, threshold) or None if there are fewer than min_trades such trades (-> no filtering)."""
    tr_m = (base.exit_time < start).values
    if train_years:
        tr_m &= (base.entry_time >= start - pd.DateOffset(years=train_years)).values
    if tr_m.sum() < min_trades:
        return None
    ms = fit_models(kind, X0[tr_m], y0[tr_m], seeds, seed0)
    return ms, float(np.quantile(predict(ms, X0[tr_m]), q))


def meta_filter(df, spec, F=None, kind="lgbm", q=0.5, seeds=5, seed0=0, min_trades=300, first_year=2012,
                train_years=0, return_probs=False):
    F = feature_matrix(df) if F is None else F
    base, X0, y0 = training_set(df, spec, F)
    le, se = spec["long_e"].copy(), spec["short_e"].copy()
    keep_l, keep_s = le.copy(), se.copy()            # pass-through where no model exists yet
    probs = pd.Series(np.nan, index=df.index)
    Fv = F.values
    for y in sorted(set(df.index.year)):
        if y < first_year:
            continue
        start, end = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y + 1}-01-01")
        rows = np.where((df.index >= start) & (df.index < end) & (le | se))[0]
        if not len(rows):
            continue
        ym = year_model(kind, base, X0, y0, start, q, seeds, seed0, min_trades, train_years)
        if ym is None:
            continue
        ms, thr = ym
        pte = predict(ms, np.column_stack([Fv[rows], np.where(le[rows], 1, -1)]))
        ok = pte >= thr
        keep_l[rows] = ok & le[rows]; keep_s[rows] = ok & se[rows]
        probs.iloc[rows] = pte
    spec2 = dict(spec); spec2["long_e"] = keep_l; spec2["short_e"] = keep_s
    tr = bt.backtest(df, **spec2)
    return (tr, base, probs) if return_probs else (tr, base)
