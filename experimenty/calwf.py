"""Walk-forward kalendarny model: pre rok Y sa z obchodov V1 (bez filtra) v rokoch < Y spocita priemerny vysledok
podla poctu prac. dni do konca mesiaca (0..K, a 'zvysok'). Dni s priemerom < -thr (a aspon minN obchodov) sa v roku Y
neobchoduju. Kontrola: rovnaky postup pre den v tyzdni a hodinu vstupu. python calwf.py <seed>"""
import sys, os; W = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, W)
import numpy as np, pandas as pd, v1, sim_exit, eval_lib as L, engine
s = int(sys.argv[1]); G = v1.load(f"P2_b{s}.pkl", s); c, lv = v1.levels(G)
T0 = sim_exit.simulate(c, G["df"], G["A"], lv[0], G["pip"], lv); T0["x"] = T0.net_pips - .5
T0["y"] = T0.entry_time.dt.year
def keyf(kind, times):
    t = pd.DatetimeIndex(times)
    if kind == "mesiac": return np.minimum(engine.business_days_left(t), 10)
    if kind == "den": return t.dayofweek.values
    if kind == "hodina": return t.hour.values
idx = lv[0].index; ent = idx + pd.Timedelta(minutes=15)
out = []
for kind in ("mesiac", "den", "hodina"):
    for thr, minN in ((0, 100), (1, 100), (2, 200)):
        T0["k"] = keyf(kind, T0.entry_time); kk = keyf(kind, ent); yy = ent.year.values
        blk = np.zeros(len(idx), bool); nblk = []
        for Y in range(2018, 2027):
            h = T0[T0.y < Y].groupby("k").x.agg(["mean", "count"])
            bad = h[(h["mean"] < -thr) & (h["count"] >= minN)].index.values
            blk |= (yy == Y) & np.isin(kk, bad); nblk.append(len(bad))
        lvx = [x.where(~blk, 0) for x in lv]
        T = sim_exit.simulate(c, G["df"], G["A"], lvx[0], G["pip"], lvx)
        m = L.metrics(T); m.update(variant=f"{kind} thr{thr} min{minN}", seed=s, blocked=str(nblk)); out.append(m)
m = L.metrics(T0); m.update(variant="V1", seed=s); out.insert(0, m)
pd.DataFrame(out).to_csv(f"{W}/calwf_{s}.csv", index=False)
