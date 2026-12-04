import sys, pandas as pd
R = pd.concat([pd.read_csv(f) for f in sys.argv[1:]])
R["tot"] = R.dev_pips_c + R.hold_pips_c; R["lose"] = R.dev_lose_c + R.hold_lose_c
g = R.groupby("variant", sort=False).agg(min_tot=("tot","min"), mean_tot=("tot","mean"), dev_c=("dev_pips_c","min"), hold_c=("hold_pips_c","min"), dd=("dd_c","max"), lose=("lose","max"), n=("n","mean"))
g["pomer"] = g.min_tot / g.dd
pd.set_option("display.width", 200); print(g.round(2).to_string())
