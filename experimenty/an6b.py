import sys, pandas as pd
pat = sys.argv[1]; seeds = [int(x) for x in sys.argv[2].split(",")]
D = pd.concat([pd.read_csv(f"gs6_{pat}_{s}.csv") for s in seeds])
g = D.groupby("label")
A = pd.DataFrame({"k": g.seed.nunique(), "pips_min": g.pips.min(), "pips_avg": g.pips.mean(), "pf_min": g.pf.min(), "lm_avg": g.lose_m.mean(),
                  "lm_max": g.lose_m.max(), "dd_max": g.dd.max(), "ly_max": g.lose_y.max(), "pfdev_min": g.pf_dev.min(), "pfhold_min": g.pf_hold.min()})
print(A.sort_values(["lm_avg", "pips_min"], ascending=[True, False]).round(3).to_string())
