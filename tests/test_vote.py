"""Vazene hlasovanie (VOTE_MODE=weighted) a patternove modely (PATTERN_MODELS)."""
import copy
import numpy as np, pandas as pd
from config import cfg as base_cfg
import bias, engine, patterns
from test_features import synthetic


def _P(n=12000, seed=0, models=("lgbm", "lgbm@H4")):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="15min")
    P = pd.DataFrame(index=idx)
    for m in models:
        P[m] = 0.5 + np.cumsum(rng.normal(0, 0.002, n)) * 0.1 + rng.normal(0, 0.03, n)
        P[m + "_ref"] = 0.5
    P["daily_bias"] = 0.5 + rng.normal(0, 0.02, n)
    P["pl_cand2"], P["ps_cand2"] = rng.normal(0.5, 0.05, n), rng.normal(0.5, 0.05, n)
    return P


def _cfg(**kw):
    c = copy.copy(base_cfg)
    c.__dict__.update(MODELS=["lgbm", "lgbm@H4"], MTF_MODE="off", MIN_AGREE=2, SIGNAL_Q=0.6, DAILY_BIAS=[],
                      META_FILTER=False, PATTERN_MODELS=[], VOTE_MODE="count", VOTE_WEIGHTS={}, VOTE_Q={},
                      VOTE_THRESHOLD=2.0, VOTE_VETO=[])
    c.__dict__.update(kw)
    return c


def test_weighted_equals_count_with_unit_weights():
    P = _P()
    c = _cfg()
    cnt = engine.signals(c, P)
    w = _cfg(VOTE_MODE="weighted", VOTE_WEIGHTS={"lgbm": 1, "lgbm@H4": 1}, VOTE_THRESHOLD=2,
             VOTE_VETO=["lgbm", "lgbm@H4"])
    assert (engine.signals(w, P) == cnt).all()
    assert (cnt != 0).sum() > 100
    # aj urovne pyramidovania (rozvrh sprisnuje prahy modelov rovnako)
    c.MAX_POSITIONS = w.MAX_POSITIONS = 3
    c.PYRAMID_Q_SCHEDULE = w.PYRAMID_Q_SCHEDULE = [1, 0.6, 0.36]
    for a, b in zip(engine.level_signals(c, P), engine.level_signals(w, P)):
        assert (a == b).all()


def test_weighted_threshold_and_veto():
    P = _P(seed=3)
    c = _cfg(VOTE_MODE="weighted", DAILY_BIAS=["d1"], PATTERN_MODELS=["cand2"],
             VOTE_WEIGHTS={"lgbm": 0.75, "lgbm@H4": 0.75, "daily": 1.5, "cand2": 0.25},
             VOTE_Q={"lgbm": 0.7, "lgbm@H4": 0.7, "daily": 0.5, "cand2": 0.5}, VOTE_THRESHOLD=1.5, VOTE_VETO=["lgbm"])
    V = engine.voter_votes(c, P)
    assert set(V) == {"lgbm", "lgbm@H4", "daily", "cand2"}
    S = sum(c.VOTE_WEIGHTS[k] * v for k, v in V.items())
    sig = engine.signals(c, P).values
    assert (sig[S >= 1.5 - 1e-9] >= 0).all() and (sig[S <= -1.5 + 1e-9] <= 0).all()
    assert (sig[np.abs(S) < 1.5 - 1e-9] == 0).all()
    assert not ((sig != 0) & (sig * V["lgbm"] < 0)).any()          # veto
    blocked = (np.abs(S) >= 1.5 - 1e-9) & (np.sign(S) * V["lgbm"] < 0)
    assert blocked.any() and (sig[blocked] == 0).all()


def test_weighted_config_checks():
    import pytest
    from config import Config
    import os
    old = dict(os.environ)
    try:
        os.environ.update(VOTE_MODE="weighted", VOTE_WEIGHTS="lgbm:1,neznamy:1", MODELS="lgbm")
        with pytest.raises(ValueError):
            Config()
        os.environ.update(VOTE_WEIGHTS="lgbm:1", VOTE_THRESHOLD="2")
        with pytest.raises(ValueError):                       # prah vacsi nez sucet vah
            Config()
        os.environ.update(VOTE_THRESHOLD="1")
        assert Config().VOTE_WEIGHTS == {"lgbm": 1.0}
    finally:
        os.environ.clear(); os.environ.update(old)


def test_pattern_features_causal():
    df = synthetic(24 * 4 * 120, seed=4)
    df.index = pd.date_range("2024-01-01", periods=len(df), freq="15min")
    _, A = engine.make_features(df)
    full = patterns.make(df, A)
    for cut in (5000, 8000):
        part = patterns.make(df.iloc[:cut], A.iloc[:cut])
        pd.testing.assert_frame_equal(part, full.iloc[:cut], check_exact=False, rtol=1e-5, atol=1e-6)


def test_pattern_models_train_predict():
    c = copy.copy(base_cfg)
    c.__dict__.update(META_FILTER=False, DAILY_BIAS=[], PATTERN_MODELS=["cand2"], MIN_TRAIN_ROWS=500,
                      MAX_TRAIN_ROWS=5000, MODELS=["lgbm"], N_FEATURES=0, MTF_MODE="off", MODEL_SEEDS=1,
                      TIMEFRAME="H1", HORIZON_BARS=4, EXIT_BARS=12, SL_PIPS=0.0, TP_PIPS=0.0, SL_ATR=2.0, TP_ATR=3.0)
    df = synthetic(24 * 500, seed=8)
    X, A, fwd = engine.prepare(c, df, {}, 0.01)
    extra = engine.prepare_extra(c, df, A, 0.01)
    assert "meta_y" in extra and set(extra["pat"]) == {"cand2"}
    start = pd.Timestamp("2025-03-01")
    fold = engine.train_fold(c, df, X, fwd, start, extra)
    assert set(fold["pat"]) == {"pl_cand2", "ps_cand2"}
    m = (df.index >= start) & engine.base_valid(X).values
    P = engine.predict_fold(c, fold, X[m], extra)
    assert P[["pl_cand2", "ps_cand2"]].notna().any().all()


def test_conf_models_subset():
    """CONF_MODELS: model (napr. forest) moze hlasovat bez vplyvu na velkost lotu."""
    import bias
    P = _P(seed=5, models=("lgbm", "lgbm@H4", "forest"))
    sig = pd.Series(np.sign(P["lgbm"] - 0.5).astype(int).values, index=P.index)
    base = _cfg(MODELS=["lgbm", "lgbm@H4"], CONF_LOW_Q=1 / 3)
    sub = _cfg(MODELS=["lgbm", "lgbm@H4", "forest"], CONF_MODELS=["lgbm", "lgbm@H4"], CONF_LOW_Q=1 / 3)
    full = _cfg(MODELS=["lgbm", "lgbm@H4", "forest"], CONF_MODELS=[], CONF_LOW_Q=1 / 3)
    a, b, c = (bias.confidence_low(x, P, sig) for x in (base, sub, full))
    assert (a == b).all() and not (a == c).all()
    import os, pytest
    from config import Config
    old = dict(os.environ)
    try:
        os.environ.update(MODELS="lgbm,lgbm@H4", CONF_MODELS="forest", CONF_LOW_LOT="0.25")
        with pytest.raises(ValueError):
            Config()
        os.environ.update(MODELS="lgbm,lgbm@H4,forest", CONF_MODELS="lgbm,lgbm@H4")
        c1 = Config(); os.environ["CONF_MODELS"] = ""; c2 = Config()
        assert c1.fingerprint() != c2.fingerprint() and c2.CONF_MODELS == []
    finally:
        os.environ.clear(); os.environ.update(old)
