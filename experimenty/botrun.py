"""Plny backtest bota (kod v repozitari) s nastaveniami z argumentov. python botrun.py <tag> KEY=VAL ..."""
import os, sys, pickle, time
W = os.path.dirname(os.path.abspath(__file__)); os.environ["ENV_FILE"] = f"{W}/base.env"
sys.path.insert(0, "/home/user/jules2")
import config
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1); os.environ[k] = v
cfg = config.Config()
import engine, main
main.cfg = cfg; config.cfg = cfg
sys.path.insert(0, W); import eval_lib as L
t0 = time.time()
df, pip, _ = main.load_data(); tf = main.load_tf_data(df)
import ckpt; ckpt.patch(os.path.dirname(os.path.abspath(__file__)) + "/ck_" + sys.argv[1])
res = engine.run_backtest(cfg, df, pip, tf_data=tf, progress=True)
T = res["trades"]
pickle.dump(dict(trades=T, P=res["P"], args=sys.argv[2:]), open(f"{W}/bot_{sys.argv[1]}.pkl", "wb"))
m = L.metrics(T)
print(sys.argv[1], {k: round(float(v), 3) for k, v in m.items() if k in ("n", "dev_pips_c", "hold_pips_c", "dd_c", "dev_lose_c", "hold_lose_c", "dev_pf_c", "hold_pf_c")}, round(time.time() - t0), "s")
