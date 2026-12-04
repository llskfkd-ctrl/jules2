"""FINAL out-of-sample evaluation (test period 2024-01-01 .. end of data).

  python research/final_oos.py freeze <candidate.json> [...]   # hash candidates + research code -> frozen/FROZEN.json
  python research/final_oos.py run [--baseline tag ...]         # runs ONCE; refuses if anything changed since freeze
  python research/final_oos.py baseline <tag ...>               # add original-bot baselines later (no candidate re-run)

The run uses the full data (the only script that does), different random seeds (100+) for stochastic parts,
the same cost model, and reports test metrics, cost / delay stress, Monte Carlo and the original bot baseline.
A second run is refused (results would otherwise invite optimisation against the test set)."""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C, metrics as M, candidate as K, meta as MT, robust as R

FROZEN = C.ROOT / "research" / "frozen" / "FROZEN.json"
OUT = C.RES / "final_oos.json"
CODE = ["common.py", "bt.py", "strategies.py", "meta.py", "candidate.py", "metrics.py", "final_oos.py"]
TEST_SEEDS = (101, 102, 103)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def freeze(paths):
    FROZEN.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(time=pd.Timestamp.now().isoformat(), git=C.git_rev(),
               candidates={Path(p).name: dict(path=str(p), sha=sha(p), content=K.load(p)) for p in paths},
               code={c: sha(C.ROOT / "research" / c) for c in CODE},
               data={f: sha(C.DATA / f) for f in ("EURJPY_H1.csv",)})
    FROZEN.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print("frozen:", list(rec["candidates"]))


def check():
    rec = json.loads(FROZEN.read_text(encoding="utf-8"))
    bad = [n for n, c in rec["candidates"].items() if sha(c["path"]) != c["sha"]]
    bad += [c for c, h in rec["code"].items() if sha(C.ROOT / "research" / c) != h]
    bad += [f for f, h in rec["data"].items() if sha(C.DATA / f) != h]
    if bad:
        raise SystemExit(f"changed since freeze: {bad}")
    return rec


def baseline_block(tag, t0, t1, rg):
    """Original bot (fixed trade list from run_original.py, not tuned here) on the test period."""
    tr = pd.read_csv(C.RES / f"orig_{tag}" / "trades.csv", parse_dates=["entry_time", "exit_time"])
    t = tr[tr.entry_time >= t0]
    out = {"test": M.summarize(tr, t0, t1, regimes=rg),
           "mc_trades": R.mc_trades(t.net_pips.values), "mc_blocks": R.mc_blocks(M.daily_pnl(t, t0, t1))}
    trl = tr.copy(); trl["net_pips"] = trl.net_pips * trl.lot_mult
    out["test_lot_weighted"] = M.summarize(trl, t0, t1)
    t2 = tr.copy(); t2["net_pips"] = t2.net_pips - 1.0
    out["cost +1pip"] = M.summarize(t2, t0, t1)
    return out


def add_baselines(tags):
    """Append original-bot baselines that finished after the single candidate run (candidates are not re-run)."""
    res = json.loads(OUT.read_text(encoding="utf-8"))
    df = C.h1_extended()
    t0, t1 = res["test_period"]
    rg = M.regime_series(K.S.daily(df).close)
    for tag in tags:
        res["baselines"][tag] = baseline_block(tag, t0, t1, rg)
    C.save_json(OUT, res)
    print("added baselines:", tags)


def run(baselines):
    if OUT.exists() and "--force" not in sys.argv:
        raise SystemExit(f"{OUT} exists: the final test was already run. Not running it again.")
    rec = check()
    df = C.h1_extended()
    F = MT.feature_matrix(df)
    t0, t1 = C.SPLITS["test"][0], str(df.index[-1])
    rg = M.regime_series(K.S.daily(df).close)
    res = dict(frozen=rec, test_period=[t0, t1], candidates={}, baselines={})
    for name, c in rec["candidates"].items():
        cand = c["content"]
        stoch = [m for m in [cand] + cand.get("members", []) if m.get("meta") and m["meta"]["kind"] != "logit"]
        seeds = TEST_SEEDS if stoch else (TEST_SEEDS[0],)
        per_seed = {}
        for s in seeds:
            tr = K.build_trades(cand, df, seed=s, F=F)
            per_seed[s] = tr
        tr = per_seed[seeds[0]]
        tr.to_csv(C.RES / f"final_trades_{cand['name']}.csv", index=False)
        out = {"test": M.summarize(tr, t0, t1, regimes=rg),
               "all_splits": {k: M.summarize(tr, *C.SPLITS[k]) for k in ("train_ext", "train", "val")},
               "seeds": {s: M.summarize(t, t0, t1) for s, t in per_seed.items()}}
        st = {}
        for lab, kw in (("cost x1.5", dict(cost_mult=1.5)), ("cost x2", dict(cost_mult=2.0)),
                        ("cost +1pip", dict(extra_cost=1.0)), ("delay 1 bar", dict(delay=1))):
            st[lab] = M.summarize(K.build_trades(cand, df, seed=seeds[0], F=F, **kw),
                                  t0, t1)
        out["stress"] = st
        tt = tr[tr.entry_time >= t0]
        out["mc_trades"] = R.mc_trades(tt.net_pips.values)
        out["mc_blocks"] = R.mc_blocks(M.daily_pnl(tt, t0, t1))
        res["candidates"][cand["name"]] = out
    for tag in baselines:
        res["baselines"][tag] = baseline_block(tag, t0, t1, rg)
    C.save_json(OUT, res)
    rows = {f"{k}": v["test"] for k, v in res["candidates"].items()}
    rows.update({f"orig {k}": v["test"] for k, v in res["baselines"].items()})
    pd.set_option("display.width", 250)
    print(M.table(rows, M.COLS + ["pos_years", "pf_long", "pf_short"]).round(2).to_string())


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze(sys.argv[2:])
    elif sys.argv[1] == "run":
        b = sys.argv[sys.argv.index("--baseline") + 1:] if "--baseline" in sys.argv else []
        run([x for x in b if not x.startswith("--")])
    elif sys.argv[1] == "baseline":
        add_baselines(sys.argv[2:])
