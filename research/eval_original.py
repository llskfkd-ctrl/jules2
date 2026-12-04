"""Metrics of original-bot runs (research/results/orig_<tag>/trades.csv) per split.
Development splits only unless --final is given (used once, by final_oos.py, after candidates were frozen).
Two views: 'pips' = every position 1 unit (as the bot's equal LOT_SCHEDULE), 'lot' = weighted by lot_mult
(CONF_LOW_LOT=0.25 for low-confidence trades), which is what the live bot actually trades.

  python research/eval_original.py tag1 [tag2 ...] [--final]
"""
import sys
import pandas as pd
sys.path.insert(0, "research")
import common as C, metrics as M, experiment as X


def load(tag, lot=False):
    tr = pd.read_csv(C.RES / f"orig_{tag}" / "trades.csv", parse_dates=["entry_time", "exit_time"])
    if lot:
        tr["net_pips"] = tr.net_pips * tr.lot_mult
    return tr


def summary(tag, splits, lot=False):
    tr = load(tag, lot)
    rg = X.regimes()
    out = {k: M.summarize(tr, *C.SPLITS[k], regimes=rg) for k in splits if k != "train_ext"}
    return out


if __name__ == "__main__":
    final = "--final" in sys.argv
    tags = [a for a in sys.argv[1:] if not a.startswith("--")]
    splits = ("train", "val", "test") if final else ("train", "val")
    pd.set_option("display.width", 250)
    for lot in (False, True):
        rows = {}
        for t in tags:
            for k, v in summary(t, splits, lot).items():
                rows[f"{t} {'lot' if lot else 'pips'} {k}"] = v
        print(M.table(rows, M.COLS + ["pos_years", "pf_long", "pf_short"]).round(2).to_string())
