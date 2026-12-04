"""No look-ahead: signals / stops / features computed on data cut at time T must equal those computed on the
full data for every bar before T (any use of future bars would change them)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "research"))
import common as C, strategies as S, meta as MT

P = {"breakout": dict(N=240, sl=1.0, trail=4.0), "donchian": dict(N=55, M=27, sl=2, trail=3, trend_ema=200),
     "ema_cross": dict(fast=12, slow=48, sl=3, trail=3), "tsmom": dict(L=20, sl=2, hour=9, z=0.5),
     "rsi_revert": dict(n=4, lo=20, sl=2, trend_ema=200), "bb_revert": dict(N=20, k=2, sl=2, adx_max=20),
     "asia_breakout": dict(start=10, sl=1, tp=1, buffer=0.1), "zrev_daily": dict(L=20, k=2, sl=2, vol_hi=0.5)}


def _eq(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.allclose(a, b, equal_nan=True)


def test_strategies_causal():
    df = C.read_bars("H1").iloc[:12000]
    cut = 9000
    for fam, p in P.items():
        full = S.FAMILIES[fam](df, p)
        part = S.FAMILIES[fam](df.iloc[:cut], p)
        for k in ("long_e", "short_e", "exit_l", "exit_s", "sl_d", "tr_d", "tp_d"):
            if k in full and np.ndim(full[k]):
                assert _eq(np.asarray(full[k])[:cut - 1], np.asarray(part[k])[:cut - 1]), (fam, k)


def test_meta_features_causal():
    df = C.read_bars("H1").iloc[:9000]
    cut = 7000
    a, b = MT.feature_matrix(df), MT.feature_matrix(df.iloc[:cut])
    assert _eq(a.values[:cut], b.values[:cut])


if __name__ == "__main__":
    test_strategies_causal(); test_meta_features_causal(); print("causality OK")
