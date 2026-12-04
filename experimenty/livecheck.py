import os, sys, time
W = os.path.dirname(os.path.abspath(__file__)); os.environ["ENV_FILE"] = f"{W}/base.env"; sys.path.insert(0, "/home/user/jules2")
import config
for kv in "MODEL_SEEDS=3 SIGNAL_Q=0.6 META_FILTER=true DAILY_BIAS=d1,w,m,q,y SKIP_MONTH_END_DAYS=5 CONF_LOW_LOT=0.5".split():
    k, v = kv.split("="); os.environ[k] = v
cfg = config.Config(); config.cfg = cfg
import engine, main, pickle, pandas as pd
main.cfg = cfg
df, pip, _ = main.load_data(); tf = main.load_tf_data(df)
B = pickle.load(open(f"{W}/bot_all2.pkl", "rb")) if False else None
cache = {}
for cut in ("2026-11-18 14:00", "2026-11-26 10:00"):
    d = df[df.index <= cut]; t = {k: v[v.index <= cut] for k, v in tf.items()}
    t0 = time.time(); s = engine.latest_signal(cfg, d, cache, t, pip)
    print(cut, round(time.time() - t0), "s", {k: s[k] for k in ("signal", "raw", "levels", "lot_mult")}, {k: (round(v, 3) if v else v) for k, v in s["probs"].items()},
          "blok:", engine.entry_blocked(cfg, s["time"] + pd.Timedelta(minutes=15)))
