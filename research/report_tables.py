"""Markdown tables for REPORT.md from stored results (no recomputation of the test period):
results/summary_dev.csv, results/final_oos.json, results/orig_<tag>/trades.csv (dev splits)."""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "research")
import common as C, metrics as M

COLS = ["trades", "net_pips", "pf", "sharpe", "sortino", "max_dd", "calmar", "expectancy", "win_rate", "exposure",
        "pos_months"]


def fmt(v, c):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    if c in ("trades",):
        return f"{int(v)}"
    if c in ("net_pips", "max_dd"):
        return f"{v:+.0f}" if c == "net_pips" else f"{v:.0f}"
    if c in ("win_rate", "exposure", "pos_months", "pos_years"):
        return f"{v:.0%}"
    return f"{v:.2f}"


def md(rows, cols=COLS):
    out = ["| | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for k, r in rows.items():
        out.append(f"| {k} | " + " | ".join(fmt(r.get(c), c) for c in cols) + " |")
    return "\n".join(out)


def original_dev(tags):
    rows = {}
    for t in tags:
        tr = pd.read_csv(C.RES / f"orig_{t}" / "trades.csv", parse_dates=["entry_time", "exit_time"])
        for sp in ("train", "val"):
            rows[f"orig {t} {sp}"] = M.summarize(tr, *C.SPLITS[sp])
    return rows


def final(path=C.RES / "final_oos.json"):
    R = json.loads(open(path, encoding="utf-8").read())
    rows = {k: v["test"] for k, v in R["candidates"].items()}
    rows.update({f"original {k}": v["test"] for k, v in R["baselines"].items()})
    print("### Test period", R["test_period"]); print(md(rows, COLS + ["pos_years"]))
    print("\n### Stress tests on the test period (Sharpe / PF / net pips)")
    for k, v in R["candidates"].items():
        s = " | ".join(f"{lab}: {x['sharpe']:.2f} / {x['pf']:.2f} / {x['net_pips']:+.0f}" for lab, x in v["stress"].items())
        print(f"- {k}: {s}")
    for k, v in R["baselines"].items():
        x = v["cost +1pip"]; print(f"- original {k}: cost +1pip: {x['sharpe']:.2f} / {x['pf']:.2f} / {x['net_pips']:+.0f}")
    print("\n### Monte Carlo on the test period")
    for k, v in list(R["candidates"].items()) + [(f"original {a}", b) for a, b in R["baselines"].items()]:
        t, b = v["mc_trades"], v["mc_blocks"]
        print(f"- {k}: P(loss) trades {t['p_loss']:.1%} / blocks {b['p_loss']:.1%}; Sharpe p5 {b['sharpe_p5']:.2f}, "
              f"median {b['sharpe_p50']:.2f}; max DD p95 {b['dd_p95']:.0f} pips")
    print("\n### Seeds (test Sharpe)")
    for k, v in R["candidates"].items():
        print(f"- {k}: " + ", ".join(f"seed {s}: {x['sharpe']:.2f}" for s, x in v["seeds"].items()))
    print("\n### Years in the test period (net pips)")
    for k, v in rows.items():
        print(f"- {k}: {v.get('years')}")
    print("\n### Regimes in the test period (trades / net / PF)")
    for k, v in rows.items():
        print(f"- {k}: " + ", ".join(f"{r} {v.get(f'{r}_n', 0)} / {v.get(f'{r}_net', 0):+.0f} / {fmt(v.get(f'{r}_pf'), 'pf')}"
                                     for r in ("bull", "bear", "side")))


if __name__ == "__main__":
    if sys.argv[1] == "dev":
        print(md(original_dev(sys.argv[2:])))
    else:
        final()
