"""Ciel LABEL_MODE=trade (trade_outcomes) musi pocitat obchod rovnako ako simulate - inak sa modely
ucia na inych pravidlach, nez podla akych bot obchoduje."""
import copy
import numpy as np, pandas as pd
import pytest
from config import cfg as base_cfg
import engine
from test_features import synthetic

PIP = 0.01


def make_cfg(**kw):
    c = copy.copy(base_cfg)
    c.__dict__.update(dict(SPREAD_MODE="side", SLIPPAGE_PIPS=0.0, SWAP_LONG_PIPS=0.0, SWAP_SHORT_PIPS=0.0,
                           MAX_SPREAD_PIPS=0.0, TREND_FILTER_EMA_D1=0, MAX_POSITIONS=1, DAILY_TRADE=False,
                           CLOSE_ON_OPPOSITE=False, REVERSE_ON_OPPOSITE=False, HORIZON_BARS=12, EXIT_BARS=0,
                           SL_PIPS=0.0, TP_PIPS=0.0, SL_MIN_ATR=0.0, SL_ATR=2.0, TP_ATR=3.0,
                           ROLLOVER_MODE="close"))
    c.__dict__.update(kw)
    return c


CASES = [
    dict(),
    dict(TP_ATR=0.0, SL_ATR=4.0),
    dict(SL_PIPS=15.0, TP_PIPS=25.0),
    dict(SL_PIPS=5.0, SL_MIN_ATR=2.0, TP_ATR=0.0),     # SL_MIN_ATR musi platit aj pri SL_PIPS
    dict(ROLLOVER_MODE="off", SL_ATR=1.0, TP_ATR=1.5, EXIT_BARS=20),
]


@pytest.mark.parametrize("kw", CASES)
def test_trade_outcomes_match_simulate(kw):
    c = make_cfg(**kw)
    df = synthetic(900, seed=7)
    _, A = engine.make_features(df)
    lo, sh = engine.trade_outcomes(c, df, A, PIP)
    hours = df.index.hour.values
    flat = np.isin(hours, c.flat_hours)
    checked = 0
    for i in range(300, len(df) - c.exit_bars - 2, 3):
        e = i + 1
        if c.ROLLOVER_MODE == "close" and (flat[e] or hours[e] > c.LAST_ENTRY_HOUR):
            continue
        for s, want in ((1, lo[i]), (-1, sh[i])):
            sig = pd.Series(0, index=df.index[i:i + 1]); sig.iloc[0] = s
            tr = engine.simulate(c, df, A, sig, PIP)
            assert len(tr) == 1, (i, s)
            assert tr.net_pips.iloc[0] == pytest.approx(want, abs=1e-6), (i, s, tr.iloc[0].to_dict())
            checked += 1
    assert checked > 100


def test_sl_tp_arrays_match_scalar():
    a = np.array([0.05, 0.2, np.nan, 0.01])
    for kw in CASES:
        c = make_cfg(**kw)
        sd, td = engine.sl_tp_arrays(c, a, PIP)
        for k, x in enumerate(a):
            np.testing.assert_allclose([sd[k], td[k]], [c.sl_dist(x, PIP), c.tp_dist(x, PIP)])


def test_filter_labels_off_is_noop_and_on_removes_small_moves():
    df = synthetic(2600)
    _, A = engine.make_features(df)
    fwd = df.open.shift(-13) - df.open.shift(-1)
    c = make_cfg(LABEL_MIN_ATR=0.0, TRAIN_VOL_MIN_PCT=0.0)
    pd.testing.assert_series_equal(engine.filter_labels(c, fwd, A, PIP), fwd)
    c = make_cfg(LABEL_MIN_ATR=0.5, TRAIN_VOL_MIN_PCT=0.0)
    out = engine.filter_labels(c, fwd, A, PIP)
    kept = out.notna()
    assert (out[kept].abs() >= 0.5 * A[kept]).all() and 0 < kept.sum() < fwd.notna().sum()


def test_fingerprint_changes_when_new_option_on():
    c = make_cfg(LABEL_MIN_ATR=0.0, TRAIN_VOL_MIN_PCT=0.0)
    d = make_cfg(LABEL_MIN_ATR=0.3, TRAIN_VOL_MIN_PCT=0.0)
    assert c.fingerprint() != d.fingerprint()


def test_month_end_block():
    c = make_cfg(SKIP_MONTH_END_DAYS=5)
    t = pd.to_datetime(["2026-11-23 10:00", "2026-11-24 10:00", "2026-11-30 10:00", "2026-12-01 03:00",
                        "2026-12-24 10:00", "2026-12-25 10:00"])
    # november 2026: 30. je pondelok -> poslednych 5 pracovnych dni je 24.-30.11.
    assert list(engine.month_end_blocked(c, t)) == [False, True, True, False, False, True]
    assert engine.entry_blocked(c, t[2]) is not None
    assert engine.month_end_blocked(make_cfg(), t).sum() == 0


def test_month_end_block_in_simulate():
    df = synthetic(3000, seed=3)
    _, A = engine.make_features(df)
    sig = pd.Series(np.where(np.arange(len(df)) % 7 == 0, 1, 0), index=df.index)
    T0 = engine.simulate(make_cfg(), df, A, sig, PIP)
    c = make_cfg(SKIP_MONTH_END_DAYS=5)
    T1 = engine.simulate(c, df, A, sig, PIP)
    assert len(T1) < len(T0)
    assert not engine.month_end_blocked(c, pd.DatetimeIndex(T1.entry_time)).any()
