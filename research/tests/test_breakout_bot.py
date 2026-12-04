"""Live decision logic (breakout_bot.Brain.decide) replayed bar by bar with a simulated broker must reproduce
the research backtest (candidate.build_trades) trade for trade - one implementation for live and backtest."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "research"))
import breakout_bot as BB, candidate as K, experiment as X, common as C


def replay(brain, df, i0, i1):
    o, h, l = df.open.values, df.high.values, df.low.values
    spr = np.maximum(df.spread_pips.fillna(0).values, C.SPREAD_FLOOR) * C.PIP
    pos, out, tk = [], [], 0
    for i in range(i0, i1):
        acts = brain.decide(df.index[i], pos, j=i - 1)
        for a in acts:
            if a[0] == "close":
                p = next(p for p in pos if p["ticket"] == a[1]); pos.remove(p)
                out.append((p["entry_time"], df.index[i], p["dir"], p["entry"], o[i]))
            elif a[0] == "sl":
                next(p for p in pos if p["ticket"] == a[1])["sl"] = a[2]
            elif a[0] == "open":
                tk += 1
                pos.append(dict(ticket=tk, dir=a[1], entry_time=df.index[i], entry=o[i], sl=o[i] - a[1] * a[2]))
        for p in list(pos):
            q = spr[i]
            if p["dir"] > 0 and l[i] <= p["sl"]:
                x = min(p["sl"], o[i])
            elif p["dir"] < 0 and h[i] + q >= p["sl"]:
                x = max(p["sl"], o[i] + q) - q
            else:
                continue
            pos.remove(p); out.append((p["entry_time"], df.index[i], p["dir"], p["entry"], x))
    return pd.DataFrame(out, columns=["entry_time", "exit_time", "dir", "entry", "exit"])


def test_live_equals_backtest():
    cand = K.load(ROOT / "research" / "candidates" / "B_breakout_meta_logit.json")
    df = X.dev_data()
    brain = BB.Brain(cand).prepare(df)
    ref = K.build_trades(cand, df, F=brain.F)
    idx = df.index
    fri = np.where((idx >= "2019-01-01") & (idx.dayofweek == 4) & (idx.hour == 21))[0]
    i0, i1 = fri[0], fri[156]                         # ~3 years, starting and ending flat (Friday 21:00)
    got = replay(brain, df, i0, i1)
    ref = ref[(ref.entry_time >= idx[i0]) & (ref.entry_time < idx[i1])].reset_index(drop=True)
    assert len(got) == len(ref) and len(ref) > 50, (len(got), len(ref))
    assert (got.entry_time.values == ref.entry_time.values).all()
    assert (got.exit_time.values == ref.exit_time.values).all()
    assert np.allclose(got.exit.values, ref.exit.values, atol=1e-9)


if __name__ == "__main__":
    test_live_equals_backtest(); print("live == backtest OK")
