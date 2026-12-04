"""Shared research settings: data splits, cost model, paths. Single source of truth for every experiment.

SPLITS (chronological, fixed BEFORE any experiment was run, never changed afterwards):
  train : 2017-01-01 .. 2021-12-31   strategy development, parameter search
  val   : 2022-01-01 .. 2023-12-31   model / parameter selection
  test  : 2024-01-01 .. end of data  final out-of-sample, evaluated ONCE after the candidate is frozen
For strategies that only need H1 bars, the public H1 feed (2007-08..2016-12, converted to broker server time)
extends the TRAIN period backwards ("train_ext"). It never touches val or test.

COST MODEL (identical for the original bot and every new strategy), in pips per round-trip trade:
  spread   = max(SPREAD_FLOOR, recorded bar spread)   (recorded spread is the bar minimum and is unreliable)
  + COMMISSION (RoboForex ECN ~ $4.3 per lot round trip ~ 0.6 pip on EURJPY)
  + SLIPPAGE   (0.3 pip round trip; stop orders fill as market orders)
  + swap per night held (broker values from the bot's .env)
"""
import hashlib, json, os, subprocess
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = ROOT / "rawdata"
RES = ROOT / "research" / "results"
RES.mkdir(parents=True, exist_ok=True)
PIP = 0.01

SPLITS = {
    "train_ext": ("2008-01-01", "2016-12-31"),
    "train": ("2017-01-01", "2021-12-31"),
    "val": ("2022-01-01", "2023-12-31"),
    "test": ("2024-01-01", "2030-01-01"),
}
DEV_SPLITS = ("train_ext", "train", "val")      # everything an experiment may look at before freezing

SPREAD_FLOOR = 0.6
COMMISSION = 0.6
SLIPPAGE = 0.3
SWAP_LONG, SWAP_SHORT = 0.1, -1.45              # pips per night (from the bot's recommended .env)


def split_of(t):
    t = pd.DatetimeIndex(t)
    out = np.full(len(t), "", dtype=object)
    for k, (a, b) in SPLITS.items():
        out[(t >= a) & (t <= pd.Timestamp(b) + pd.Timedelta(hours=23, minutes=59))] = k
    return out


def git_rev():
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def file_hash(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def read_bars(tf, symbol="EURJPY"):
    df = pd.read_csv(DATA / f"{symbol}_{tf}.csv", parse_dates=["time"]).set_index("time").sort_index()
    return df[~df.index.duplicated()]


def public_h1(symbol="EURJPY"):
    """Public H1 feed (UTC) -> broker server time (New York + 7h, i.e. EET/EEST like MT5 servers).
    Verified against broker H1 on 2016-12..2023-09: median price difference 0.1 pip, same timestamps."""
    p = pd.read_csv(RAW / "snowguru" / f"{symbol}_H1.csv", sep="\t")
    p.columns = ["time", "open", "high", "low", "close", "volume"]
    t = pd.to_datetime(p.time).dt.tz_localize("UTC").dt.tz_convert("America/New_York").dt.tz_localize(None)
    p.index = pd.DatetimeIndex(t + pd.Timedelta(hours=7), name="time")
    p = p.drop(columns="time")
    return p[~p.index.duplicated()].sort_index()


def h1_extended():
    """Public H1 before the broker data starts, broker H1 afterwards. Public part gets the broker's median spread
    per server hour (only used for cost floor; floor dominates anyway)."""
    b = read_bars("H1")
    p = public_h1()
    p = p[p.index < b.index[0]].copy()
    prof = b.spread_pips.groupby(b.index.hour).median()
    p["spread_pips"] = prof.reindex(p.index.hour).values
    p["src"] = "public"
    b = b.copy(); b["src"] = "broker"
    return pd.concat([p, b])


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
