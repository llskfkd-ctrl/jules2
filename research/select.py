"""Candidate selection for one family, using DEVELOPMENT data only:
 1. all logged trials of the family (any optimiser), ranked by the FIT objective (2008-2021)
 2. top-K: plateau test = 30 random perturbations of every numeric parameter by +-15% (seeded); a candidate
    must keep its median perturbed objective >= 60 % of its own and >= 0.15 (otherwise it is a spike)
 3. survivors are shown with VALIDATION metrics (2022-2023); val is used for the choice between survivors.

  python research/select.py <family> [K]
"""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "research")
import experiment as X, optimize as O


def load(family):
    rows = []
    for line in open(X.REG, encoding="utf-8"):
        r = json.loads(line)
        if r["family"] != family or r["tag"].startswith(("plateau", "explore")):
            continue
        f, v = r["metrics"]["fit"], r["metrics"]["val"]
        neg = 1 - (f.get("pos_years") or 0)
        obj = -5.0 if (f["trades"] < 150 or f["sharpe"] is None or not np.isfinite(f["sharpe"])) else \
            f["sharpe"] - 0.5 * max(0.0, neg - 0.3)
        rows.append(dict(id=r["id"], tag=r["tag"], params=json.dumps(r["params"], sort_keys=True), obj=obj,
                         fit_sharpe=f["sharpe"], fit_pf=f["pf"], fit_trades=f["trades"], fit_dd=f["max_dd"],
                         val_sharpe=v["sharpe"], val_pf=v["pf"], val_trades=v["trades"], val_net=v["net_pips"],
                         val_dd=v["max_dd"]))
    return pd.DataFrame(rows).drop_duplicates("params")


def perturb(p, rng, rel=0.15):
    q = dict(p)
    for k, v in p.items():
        if isinstance(v, bool) or k in ("hour", "start", "last_entry", "weekend_flat", "long_only", "trend_ema"):
            continue
        if isinstance(v, (int, float)) and v != 0:
            nv = v * (1 + rng.uniform(-rel, rel))
            q[k] = max(1, int(round(nv))) if isinstance(v, int) else float(nv)
    if "M" in q and "N" in q:
        q["M"] = max(2, min(q["M"], q["N"] * 2))
    if "slow" in q:
        q["slow"] = max(q["slow"], q["fast"] + 2)
    return q


def plateau(family, p, n=30, seed=7):
    rng = np.random.default_rng(seed)
    objs, vals = [], []
    for _ in range(n):
        q = perturb(p, rng)
        _, r = X.run(family, q, tag="plateau")
        objs.append(X.objective(r)); vals.append(r["val"]["sharpe"])
    return float(np.median(objs)), float(np.percentile(objs, 10)), float(np.nanmedian(vals))


if __name__ == "__main__":
    fam = sys.argv[1]; K = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    D = load(fam).sort_values("obj", ascending=False)
    print(f"{fam}: {len(D)} unique trials; by optimiser (best fit objective):")
    print(D.groupby(D.tag.str.split("_").str[0])["obj"].agg(["count", "max", "median"]).round(3))
    top = D.head(K).copy()
    res = [plateau(fam, json.loads(p)) for p in top.params]
    top["plat_med"], top["plat_p10"], top["plat_val"] = zip(*res)
    top["robust"] = (top.plat_med >= 0.6 * top.obj) & (top.plat_med >= 0.15)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 140)
    cols = ["tag", "obj", "plat_med", "plat_p10", "robust", "fit_pf", "fit_trades", "fit_dd", "val_sharpe",
            "plat_val", "val_pf", "val_trades", "val_net", "val_dd", "params"]
    print(top[cols].round(3).to_string())
    top.to_csv(f"research/results/select_{fam}.csv", index=False)
