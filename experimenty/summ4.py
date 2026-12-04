import pandas as pd, sys
pd.set_option("display.width", 300)
g = pd.concat([pd.read_csv(f"grid4_{t}.csv") for t in sys.argv[1:]])
yc = [f"y{y}_c" for y in range(2018, 2027)]
g["lose"] = g[yc].lt(0).sum(axis=1)
a = g.groupby(["meta", "pos", "daily"], sort=False).agg(dev_pf_c_min=("dev_pf_c", "min"), dev_pf_c=("dev_pf_c", "mean"),
    hold_pf_c=("hold_pf_c", "mean"), hold_pf_c_min=("hold_pf_c", "min"), dev_pips_c=("dev_pips_c", "mean"),
    hold_pips_c=("hold_pips_c", "mean"), dd_c=("dd_c", "mean"), lose=("lose", "max"), n=("n", "mean"),
    **{c: (c, "mean") for c in yc}).reset_index()
for (m, p), x in a.groupby(["meta", "pos"], sort=False):
    print(f"\n### {m}, {p} pozicii | s nakladom 0.5 pip | seedy: {sys.argv[1:]}")
    print(x.drop(columns=["meta", "pos"] + yc).sort_values("dev_pf_c_min", ascending=False).round(3).to_string(index=False))
a.to_csv("grid4_agg_" + "_".join(sys.argv[1:]) + ".csv", index=False)
