import sys, glob, json, pandas as pd, numpy as np
pat = sys.argv[1]; seeds = [int(x) for x in sys.argv[2].split(",")]
D = pd.concat([pd.read_csv(f"gs6_{pat}_{s}.csv") for s in seeds])
D = D.drop_duplicates(["seed", "spec"])
g = D.groupby("spec")
A = pd.DataFrame({"label": g.label.first(), "k": g.seed.nunique(), "pips_min": g.pips.min(), "pips_avg": g.pips.mean(),
                  "pf_min": g.pf.min(), "lm_max": g.lose_m.max(), "lm_avg": g.lose_m.mean(), "dd_max": g.dd.max(),
                  "ly_max": g.lose_y.max(), "pfdev_min": g.pf_dev.min(), "pfhold_min": g.pf_hold.min(), "n": g.n.mean(),
                  "worst_m": g.worst_m.min()}).reset_index()
A = A[A.k == len(seeds)]
base = A[A.label == "C"]
print("C:", base.drop(columns="spec").round(3).to_string(index=False))
ok = A[A.pf_min >= 1.2]
print(f"{len(A)} kombinacii, PF>=1.2 na vsetkych seedoch: {len(ok)}")
ok = ok.assign(score=ok.pips_min - 400 * ok.lm_avg)
cols = ["label", "pips_min", "pips_avg", "pf_min", "lm_max", "lm_avg", "dd_max", "ly_max", "pfdev_min", "pfhold_min", "n", "worst_m"]
print("--- podla stratovych mesiacov (priemer), potom pipy ---")
print(ok.sort_values(["lm_avg", "pips_min"], ascending=[True, False])[cols].head(15).round(3).to_string(index=False))
print("--- podla pipov (min) ---")
print(ok.sort_values("pips_min", ascending=False)[cols].head(10).round(3).to_string(index=False))
print("--- Pareto (lm_avg vs pips_min) ---")
s = ok.sort_values(["lm_avg", "pips_min"], ascending=[True, False]); best = -1e9; rows = []
for _, r in s.iterrows():
    if r.pips_min > best: rows.append(r); best = r.pips_min
print(pd.DataFrame(rows)[cols].round(3).to_string(index=False))
if len(sys.argv) > 3:
    for lab in sys.argv[3].split(","):
        print(lab, A[A.label == lab].spec.values[0])
