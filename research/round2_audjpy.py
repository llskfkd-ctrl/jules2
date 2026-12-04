"""Round 2 part C (research/grid/PREREG4.md): gotobi fade on AUDJPY, a pair not looked at before."""
import sys
import pandas as pd
sys.path.insert(0, "research")
import common as C, metrics as M, families2 as F, round2_families as R2

FLOOR, START, END = 1.0, "2013-01-01", "2022-03-04 23:59"


def load():
    d = pd.read_csv(C.RAW / "ejtrader2" / "AUDJPYh1.csv", parse_dates=["Date"]).set_index("Date")
    d.index.name = "time"
    d = d[["open", "high", "low", "close"]] / 1000.0
    return d[~d.index.duplicated()].sort_index()


if __name__ == "__main__":
    df = load()
    out = {}
    for n in ("b05_gotobi_fade_15", "b01_gotobi_long_7"):
        t = R2.trades(df, F.GRID[n], FLOOR)
        s = M.summarize(t, START, END); out[n] = s
        print(n, {k: round(s[k], 3) if isinstance(s[k], float) else s[k] for k in
                  ("trades", "net_pips", "pf", "sharpe", "t_stat", "max_dd", "pos_years", "years")})
    s = out["b05_gotobi_fade_15"]
    out["primary_confirmed"] = bool(s["pf"] >= 1.10 and s["t_stat"] >= 1.65)
    print("PRIMARY (b05) confirmed:", out["primary_confirmed"])
    # secondary: walk-forward selection among all 18 rules on AUDJPY
    R2.PAIRS["AUDJPY"] = (FLOOR, 2015, END)
    R2.data = lambda sym, syn=False: df
    out["selection"], _ = R2.run_pair("AUDJPY", False)
    C.save_json(C.RES / "round2_audjpy.json", out)
