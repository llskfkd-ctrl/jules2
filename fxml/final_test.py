"""Final test of the frozen variant (fxml/frozen.json), run ONCE after freezing (fxml/DEV_PLAN.md).

Training runs (each pair: walk-forward exactly as in development, pooled with the other two public pairs):
  python -m fxml.wf G2 2024 2026 EURJPY _test USDJPY,GBPJPY
  python -m fxml.wf G2 2014 2022 AUDJPY _pool USDJPY,GBPJPY
  python -m fxml.wf G2 2011 2023 USDJPY _pool EURJPY,GBPJPY
  python -m fxml.wf G2 2011 2023 GBPJPY _pool EURJPY,USDJPY
Then:  python -m fxml.final_test
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research"))
import common as C, metrics as M, robust as R, bt                  # noqa: E402
from fxml import wf, evaluate as EV                               # noqa: E402

FR = json.loads((Path(__file__).resolve().parent / "frozen.json").read_text())


def trades(sym, P):
    df = wf.load(sym)
    le, se = EV.scores(P, tuple(FR["models"]), FR["ens"], FR["q"])
    g = wf.GEOM[FR["geom"]]
    A = wf.atr(df, 14).reindex(P.index).values
    flat, no_entry = wf.masks(P.index)
    return bt.backtest(df.loc[P.index], le, se, sl_d=g["sl"] * A, tp_d=g["tp"] * A, max_hold=g["T"],
                       flat_bar=flat, no_entry=no_entry, spread_floor=wf.FLOOR[sym])


def main():
    out = {}
    show = ("trades", "net_pips", "pf", "sharpe", "max_dd", "t_stat", "pos_months", "avg_cost", "years")
    g = FR["geom"]
    dev = pd.read_pickle(wf.OUT / f"oos_{g}_EURJPY_pool.pkl.gz")
    test = pd.read_pickle(wf.OUT / f"oos_{g}_EURJPY_test.pkl.gz")
    P = pd.concat([dev, test]).sort_index()
    tr = trades("EURJPY", P)
    tr.to_csv(wf.OUT / "final_trades_EURJPY.csv", index=False)
    a, b = "2024-01-01", "2026-12-04 23:59"
    s = M.summarize(tr, a, b); out["EURJPY 2024-2026"] = s
    s["mc"] = R.mc_blocks(M.daily_pnl(tr[tr.entry_time >= a], a, b))
    s["cost+1pip"] = M.summarize(tr.assign(net_pips=tr.net_pips - 1.0), a, b)["net_pips"]
    for sym, (a2, b2) in {"USDJPY": ("2012-01-01", "2023-08-31 23:59"), "GBPJPY": ("2012-01-01", "2023-08-31 23:59"),
                          "AUDJPY": ("2015-01-01", "2022-03-04 23:59")}.items():
        f = wf.OUT / f"oos_{g}_{sym}_pool.pkl.gz"
        if f.exists():
            out[sym] = M.summarize(trades(sym, pd.read_pickle(f)), a2, b2)
    for k, v in out.items():
        print(k, {c: (round(v[c], 2) if isinstance(v.get(c), float) else v.get(c)) for c in show})
    e = out["EURJPY 2024-2026"]
    others = [k for k in ("USDJPY", "GBPJPY", "AUDJPY") if k in out]
    pos = sum(out[k]["net_pips"] > 0 for k in others)
    out["success"] = bool(e["pf"] >= 1.15 and e["t_stat"] >= 1.65 and pos >= 2)
    print(f"MC P(loss) {e['mc']['p_loss']:.1%}, cost +1 pip: {e['cost+1pip']:+.0f} pips; positive other pairs: "
          f"{pos}/{len(others)}; SUCCESS: {out['success']}")
    C.save_json(wf.OUT / "final_test.json", out)


if __name__ == "__main__":
    main()
