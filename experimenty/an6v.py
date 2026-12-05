import sys, pandas as pd
pat = sys.argv[1]; seeds = [int(x) for x in sys.argv[2].split(",")]
D = pd.concat([pd.read_csv(f"gs6_{pat}_{s}.csv") for s in seeds])
g = D.groupby("label")
A = pd.DataFrame({"pips_min": g.pips.min(), "pips_avg": g.pips.mean(), "pf_min": g.pf.min(), "lm_avg": g.lose_m.mean(), "lm_max": g.lose_m.max(),
                  "dd_max": g.dd.max(), "ly": g.lose_y.max(), "n": g.n.mean()})
bases = sys.argv[3].split(",")
for b in bases:
    X = A[A.index.str.startswith(b + "|")]
    print("== zaklad", b, A.loc[b].round(3).to_dict() if b in A.index else "")
    ok = X[X.pf_min >= 1.2]
    print(ok.sort_values(["lm_avg", "pips_min"], ascending=[True, False]).head(12).round(3).to_string())
    print(ok.sort_values("pips_min", ascending=False).head(6).round(3).to_string())
for o in A.index:
    if "|" not in o and o not in bases: print(o, A.loc[o].round(3).to_dict())
