"""Indikatory musia byt kauzalne: hodnota v riadku t sa nesmie zmenit, ked pribudnu buduce sviecky."""
import numpy as np, pandas as pd
from features import make_features


def synthetic(n=2600, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="h")
    close = 160 + np.cumsum(rng.normal(0, 0.08, n))
    open_ = np.r_[close[0], close[:-1]] + rng.normal(0, 0.01, n)
    high = np.maximum(open_, close) + rng.uniform(0, 0.1, n)
    low = np.minimum(open_, close) - rng.uniform(0, 0.1, n)
    return pd.DataFrame(dict(open=open_, high=high, low=low, close=close,
                             volume=rng.integers(50, 500, n).astype(float),
                             spread_pips=rng.uniform(0.1, 2.0, n)), index=idx)


def test_features_are_causal():
    df = synthetic()
    full, A_full = make_features(df)
    for cut in (1200, 1800, 2300):
        part, A_part = make_features(df.iloc[:cut])
        pd.testing.assert_frame_equal(part, full.iloc[:cut], check_exact=False, rtol=1e-5, atol=1e-6)
        pd.testing.assert_series_equal(A_part, A_full.iloc[:cut])


def test_features_have_no_inf():
    X, _ = make_features(synthetic())
    assert not np.isinf(X.values).any()
    assert X.iloc[-1].notna().all()
