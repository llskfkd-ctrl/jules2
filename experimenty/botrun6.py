"""Plny backtest bota (kod v repozitari) s .env suborom; metriky ako gs6 (naklad 0.5 pip, pipy vazene lotom).
python botrun6.py <tag> <env subor> KEY=VAL ..."""
import os, sys, pickle, time
W = os.path.dirname(os.path.abspath(__file__)); os.environ["ENV_FILE"] = os.path.abspath(sys.argv[2])
sys.path.insert(0, os.path.dirname(W)); sys.path.insert(0, W)
import config
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1); os.environ[k] = v
cfg = config.Config(); config.cfg = cfg
import numpy as np, pandas as pd, engine, main, eval_lib as L
main.cfg = cfg
t0 = time.time()
df, pip, _ = main.load_data(); tf = main.load_tf_data(df)
import ckpt; ckpt.patch(f"{W}/ck_bot_{sys.argv[1]}")
res = engine.run_backtest(cfg, df, pip, tf_data=tf, progress=True)
T = res["trades"]
pickle.dump(dict(trades=T, args=sys.argv[2:]), open(f"{W}/bot_{sys.argv[1]}.pkl", "wb"))
w = (T.lot_mult / T.lot_mult.mean()).values
T = T.assign(x=(T.net_pips.values - 0.5) * w).sort_values("exit_time")
T = T[T.entry_time >= "2018"]
mo = T.groupby(T.exit_time.dt.to_period("M")).x.sum().reindex(pd.period_range("2018-01", "2026-11", freq="M"), fill_value=0.0)
yr = T.groupby(T.exit_time.dt.year).x.sum()
print(sys.argv[1], dict(n=len(T), pips=round(T.x.sum()), pf=round(L.pf(T.x), 3), dd=round(L.maxdd(T.x.values)), lose_m=int((mo < 0).sum()),
      lose_y=int((yr < 0).sum()), years={int(k): round(v) for k, v in yr.items()}, fingerprint=cfg.fingerprint()), round(time.time() - t0), "s")
