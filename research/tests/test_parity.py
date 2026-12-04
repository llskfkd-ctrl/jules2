"""The research backtester must reproduce the original engine.simulate on identical signals (1 position,
ROLLOVER_MODE=close, fixed SL/TP pips, time exit)."""
import os, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "research"))
env = Path(tempfile.mkstemp(suffix=".env")[1])
env.write_text("TIMEFRAME=H1\nSPREAD_PIPS=0\nSLIPPAGE_PIPS=0\nSWAP_LONG_PIPS=0.1\nSWAP_SHORT_PIPS=-1.45\n"
               "MAX_SPREAD_PIPS=0\nSL_PIPS=30\nTP_PIPS=60\nEXIT_BARS=10\nROLLOVER_MODE=close\n")
os.environ["ENV_FILE"] = str(env)
from config import Config
import engine, bt, common as C


def test_parity():
    from dotenv import load_dotenv
    load_dotenv(env, override=True)        # config may already be imported by other tests
    cfg = Config()
    df = C.read_bars("H1").iloc[:20000]
    rng = np.random.default_rng(1)
    s = rng.choice([-1, 0, 0, 0, 0, 0, 0, 0, 1], len(df))
    sig = pd.Series(s, index=df.index)
    A = (df.high - df.low).rolling(14).mean()
    ref = engine.simulate(cfg, df, A, sig, C.PIP)
    hrs = df.index.hour.values
    flat = np.isin(hrs, cfg.flat_hours)
    mine = bt.backtest(df, s > 0, s < 0, sl_d=30 * C.PIP, tp_d=60 * C.PIP, max_hold=cfg.exit_bars,
                       flat_bar=flat, no_entry=hrs > cfg.LAST_ENTRY_HOUR, spread_floor=0.0)
    assert len(ref) == len(mine), (len(ref), len(mine))
    assert (ref.entry_time.values == mine.entry_time.values).all()
    assert (ref.exit_time.values == mine.exit_time.values).all()
    assert np.allclose(ref.gross_pips.values, mine.gross_pips.values, atol=1e-6)
    # net differs only by the commission + slippage that the research cost model adds
    assert np.allclose(ref.net_pips.values - (C.COMMISSION + C.SLIPPAGE), mine.net_pips.values, atol=1e-6)


if __name__ == "__main__":
    test_parity(); print("parity OK")
