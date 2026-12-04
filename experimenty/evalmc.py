"""V1 s meta modelmi z meta_cal.py (0 = bez kalendara, 1 = s kalendarom) namiesto sw5/lw5. python evalmc.py <seed>"""
import sys, os, pickle; W = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, W)
import numpy as np, pandas as pd, v1, sim_exit, eval_lib as L, engine
s = int(sys.argv[1]); G = v1.load(f"P2_b{s}.pkl", s); P0 = G["P"].copy(); out = []
def run(name, P):
    G["P"] = P; c, lv = v1.levels(G)
    T = sim_exit.simulate(c, G["df"], G["A"], lv[0], G["pip"], lv)
    m = L.metrics(T); left = engine.business_days_left(T.entry_time); me = left < 5
    m.update(variant=name, seed=s, me_n=int(me.sum()), me_pips=float((T.net_pips[me] - .5).sum())); out.append(m)
run("V1 povodne sw5/lw5", P0)
for cal in ("0", "1"):
    f = f"{W}/metacal_{s}_{cal}.pkl"
    if not os.path.exists(f): continue
    M = pickle.load(open(f, "rb")).reindex(P0.index)
    P = P0.copy(); P["sw5"], P["lw5"] = M.sw.values, M.lw.values
    run(f"V1 meta {'s kalendarom' if cal == '1' else 'bez kalendara (novy beh)'}", P)
pd.DataFrame(out).to_csv(f"{W}/evalmc_{s}.csv", index=False)
print(pd.DataFrame(out)[["variant", "n", "dev_pips_c", "hold_pips_c", "dd_c", "dev_lose_c", "hold_lose_c", "me_n", "me_pips"]].round(0).to_string())
