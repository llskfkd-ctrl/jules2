"""Run the ORIGINAL bot (engine.run_backtest, unchanged) with a given .env plus overrides and the common cost model.

  python research/run_original.py <env file> <tag> [KEY=VALUE ...]

Writes research/results/orig_<tag>/{trades.csv, signals.csv, meta.json}. Metrics are computed later per split
(research/evaluate.py), so this script itself prints nothing about the test period.
"""
import os, sys, time, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
env_src, tag, overrides = sys.argv[1], sys.argv[2], sys.argv[3:]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "research"))
import common as C

lines = [l for l in Path(env_src).read_text(encoding="utf-8").splitlines()]
# common cost model: spread = max(floor, bar spread) (SPREAD_MODE=side keeps the bot's ask logic for shorts),
# commission + slippage as a per-trade deduction (the bot only knows SLIPPAGE_PIPS)
cost = [f"SPREAD_PIPS={C.SPREAD_FLOOR}", f"SLIPPAGE_PIPS={C.COMMISSION + C.SLIPPAGE}",
        f"SWAP_LONG_PIPS={C.SWAP_LONG}", f"SWAP_SHORT_PIPS={C.SWAP_SHORT}"]
lines += cost + list(overrides)
tmp = Path(tempfile.mkstemp(suffix=".env")[1]); tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
os.environ["ENV_FILE"] = str(tmp)

from config import cfg            # noqa: E402  (reads ENV_FILE)
import engine, main               # noqa: E402

t0 = time.time()
df, pip, source = main.load_data()
res = engine.run_backtest(cfg, df, pip, progress=True, tf_data=main.load_tf_data(df))
out = C.RES / f"orig_{tag}"; out.mkdir(parents=True, exist_ok=True)
tr = res["trades"]; tr["split"] = C.split_of(tr.entry_time)
tr.to_csv(out / "trades.csv", index=False)
res["signals"].to_csv(out / "signals.csv")
res["P"].to_pickle(out / "P.pkl.gz")       # model probabilities (post-training sweeps; gitignored)
C.save_json(out / "meta.json", dict(env=env_src, overrides=overrides, cost=cost, fingerprint=cfg.fingerprint(),
                                    model_seed=cfg.MODEL_SEED, model_seeds=cfg.MODEL_SEEDS, git=C.git_rev(),
                                    data_hash=C.file_hash(cfg.data_file), seconds=round(time.time() - t0),
                                    n_trades=len(tr), timeframe=cfg.TIMEFRAME))
print(f"done {tag}: {len(tr)} trades in {time.time() - t0:.0f}s")
