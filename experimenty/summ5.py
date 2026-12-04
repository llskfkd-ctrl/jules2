import pandas as pd, sys
pd.set_option("display.width", 320); pd.set_option("display.max_colwidth", 20)
g = pd.concat([pd.read_csv(f) for f in sys.argv[1:]]); g["config"] = g["config"].fillna("zaklad") if "config" in g else "zaklad"
key = [k for k in ["config", "signal_q", "mtf_q", "sched", "meta", "daily", "pos"] if k in g]
yc = [f"y{y}_c" for y in range(2018, 2026)]
g["tot_c"] = g.dev_pips_c + g.hold_pips_c; g["tot"] = g.dev_pips + g.hold_pips
g["lose"] = g[yc].lt(0).sum(axis=1); g["miny"] = g[yc].min(axis=1)
a = g.groupby(key).agg(seeds=("seed", "nunique"), tot_c_min=("tot_c", "min"), tot_c=("tot_c", "mean"), tot=("tot", "mean"),
    pf_c_min=("dev_pf_c", "min"), hold_pf_c=("hold_pf_c", "mean"), dd_c=("dd_c", "mean"), lose=("lose", "max"),
    miny=("miny", "min"), n=("n", "mean")).reset_index()
a["zisk/prepad"] = a.tot_c / a.dd_c
print("kombinacii:", len(a))
b = a[a.lose == 0].sort_values("tot_c_min", ascending=False)
print(f"bez stratoveho roka 2018-2025 pri vsetkych seedoch (naklad 0.5): {len(b)}")
print(b.head(25).round(3).to_string(index=False))
