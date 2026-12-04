"""Filtre bias.py: denne indikatory su kauzalne (den d vidi iba dni < d), filter nuluje iba nepovolene smery,
meta modely sa daju natrenovat a predikovat cez train_fold / predict_fold."""
import copy
import numpy as np, pandas as pd
from config import cfg as base_cfg
import bias, engine
from test_features import synthetic


def test_daily_features_causal():
    df = synthetic(24 * 900, seed=5)
    D, DY = bias.daily_table(df)
    full = bias.daily_features(D)
    for cut_day in (400, 650):
        cut = df.index.normalize() < D.index[cut_day]
        D2, _ = bias.daily_table(df[cut])
        part = bias.daily_features(D2)
        for k in full:
            # posledny den casti je rozpracovany az do konca -> porovnavaju sa dni pred nim
            a, b = part[k].iloc[:-1], full[k].iloc[:len(part[k]) - 1]
            pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-6, atol=1e-9)
    assert np.isnan(DY.iloc[-1])                         # posledny den nikdy nie je ciel


def test_daily_today_row_uses_previous_days():
    df = synthetic(24 * 400, seed=6)
    cut = df.index < df.index.normalize()[-1] + pd.Timedelta(hours=2)   # dnes iba 2 sviecky
    D, _ = bias.daily_table(df[cut])
    assert D.index[-1] == df.index.normalize()[-1]       # dnesok je v tabulke aj s 2 svieckami
    F = bias.daily_features(D)["d1"]
    Dfull, _ = bias.daily_table(df)
    Ffull = bias.daily_features(Dfull)["d1"]
    pd.testing.assert_series_equal(F.iloc[-1], Ffull.loc[D.index[-1]], check_exact=False, rtol=1e-6)


def test_apply_blocks_only_disallowed_side():
    c = copy.copy(base_cfg); c.META_FILTER, c.DAILY_BIAS = False, ["d1"]
    idx = pd.date_range("2024-01-01", periods=4000, freq="15min")
    rng = np.random.default_rng(0)
    P = pd.DataFrame({"daily_bias": rng.normal(0.5, 0.05, len(idx))}, index=idx)
    P.iloc[:100, 0] = np.nan
    lv = [pd.Series(rng.choice([-1, 0, 1], len(idx)), index=idx)]
    out = bias.apply(c, P, lv)[0]
    lok, sok = bias.allowed(c, P)
    assert ((out == lv[0]) | (out == 0)).all()
    assert not ((out == 1) & ~lok).any() and not ((out == -1) & ~sok).any()
    assert (out.iloc[:100] == lv[0].iloc[:100]).all()   # bez predpovede filter neblokuje
    c.DAILY_BIAS = []
    assert (bias.apply(c, P, lv)[0] == lv[0]).all()


def test_meta_train_predict():
    c = copy.copy(base_cfg)
    c.__dict__.update(META_FILTER=True, DAILY_BIAS=["d1"], MIN_TRAIN_ROWS=500, MAX_TRAIN_ROWS=5000, MODELS=["lgbm"],
                      N_FEATURES=0, MTF_MODE="off", MODEL_SEEDS=1, TIMEFRAME="H1", HORIZON_BARS=4, EXIT_BARS=12,
                      SL_PIPS=0.0, TP_PIPS=0.0, SL_ATR=2.0, TP_ATR=3.0, DAILY_BIAS_TRAIN_YEARS=5)
    df = synthetic(24 * 500, seed=8)
    X, A, fwd = engine.prepare(c, df, {}, 0.01)
    extra = engine.prepare_extra(c, df, A, 0.01)
    start = pd.Timestamp("2025-03-01")
    fold = engine.train_fold(c, df, X, fwd, start, extra)
    assert set(fold["meta"]) == {"meta_l", "meta_s"}
    m = (df.index >= start) & engine.base_valid(X).values
    P = engine.predict_fold(c, fold, X[m], extra)
    assert P[["meta_l", "meta_s", "daily_bias"]].notna().any().all()


def test_confidence_low_fraction_and_causal():
    c = copy.copy(base_cfg); c.MODELS = ["lgbm"]; c.CONF_LOW_Q = 1 / 3
    idx = pd.date_range("2024-01-01", periods=30000, freq="15min")
    rng = np.random.default_rng(1)
    P = pd.DataFrame({"lgbm": rng.normal(0.5, 0.05, len(idx)), "daily_bias": rng.normal(0.5, 0.05, len(idx))}, index=idx)
    sig = pd.Series(rng.choice([-1, 0, 0, 0, 1], len(idx)), index=idx)
    low = bias.confidence_low(c, P, sig)
    w = c.signal_window
    frac = low[sig != 0].iloc[3 * w:].mean()
    assert 0.25 < frac < 0.42
    assert not low[sig == 0].any()
    cut = 20000
    low2 = bias.confidence_low(c, P.iloc[:cut], sig.iloc[:cut])
    assert (low2 == low.iloc[:cut]).all()               # buduce sviecky nemenia minule rozhodnutia


def test_walk_forward_keeps_extra_with_mtf(monkeypatch):
    """Predikcie MTF nesmu prepisat data filtrov (extra) pre dalsie obdobia."""
    import mtf
    c = copy.copy(base_cfg)
    c.__dict__.update(META_FILTER=True, DAILY_BIAS=[], MIN_TRAIN_ROWS=500, MAX_TRAIN_ROWS=3000, MODELS=["lgbm"],
                      N_FEATURES=0, MTF_MODE="vote", MODEL_SEEDS=1, TIMEFRAME="H1", HORIZON_BARS=4, EXIT_BARS=12,
                      SL_PIPS=0.0, TP_PIPS=0.0, SL_ATR=2.0, TP_ATR=3.0)
    monkeypatch.setattr(mtf, "train_fold", lambda *a, **k: {})
    monkeypatch.setattr(mtf, "predict_fold", lambda cfg, f, M, mask: {"mtf|H1|1|ridge": np.full(int(mask.sum()), 0.5)})
    df = synthetic(24 * 400, seed=9)
    X, A, fwd = engine.prepare(c, df, {}, 0.01)
    extra = engine.prepare_extra(c, df, A, 0.01)
    starts = [pd.Timestamp("2024-10-01"), pd.Timestamp("2024-11-01"), pd.Timestamp("2024-12-01")]
    P, folds = engine.walk_forward(c, df, X, fwd, starts, M={"valid": {}}, extra=extra)
    for s in starts:
        part = P[(P.index >= s) & (P.index < s + pd.DateOffset(months=1))]
        assert part[["meta_l", "meta_s"]].notna().all().all(), s
