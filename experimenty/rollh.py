import sys, os; W = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, W)
import copy, pandas as pd, v1, sim_exit, eval_lib as L
s = int(sys.argv[1]); G = v1.load(f"P2_b{s}.pkl", s); c, lv = v1.levels(G); out = []
for rh, le in [(22, 20), (21, 19), (20, 18), (23, 21), (22, 21), (22, 19), (22, 17)]:
    cc = copy.copy(c); cc.ROLLOVER_CLOSE_HOUR, cc.LAST_ENTRY_HOUR = rh, le
    T = sim_exit.simulate(cc, G["df"], G["A"], lv[0], G["pip"], lv)
    m = L.metrics(T); m.update(variant=f"close {rh} lastentry {le}", seed=s); out.append(m)
pd.DataFrame(out).to_csv(f"{W}/rollh_b{s}.csv", index=False)
