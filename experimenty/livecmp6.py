"""Kontrola live cesty (engine.latest_signal) voci backtestu (seed 0, predikcie z checkpointov plneho behu bota).
python livecmp6.py [env subor] [tag behu botrun6]   (predvolene ../.env.odporucane r6s0)"""
import os, sys, time
W = os.path.dirname(os.path.abspath(__file__)); os.environ["ENV_FILE"] = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else f"{W}/../.env.odporucane")
sys.path.insert(0, os.path.dirname(W)); sys.path.insert(0, W)
import config
cfg = config.Config(); config.cfg = cfg
import engine, main, bias, ckpt, pandas as pd
main.cfg = cfg
df, pip, _ = main.load_data(); tf = main.load_tf_data(df)
orig_wf = engine.walk_forward
ckpt.patch(f"{W}/ck_bot_{sys.argv[2] if len(sys.argv) > 2 else 'r6s0'}")
res = engine.run_backtest(cfg, df, pip, tf_data=tf)
engine.walk_forward = orig_wf
P = res["P"]; _, A = engine.make_features(df)
rank = engine.volatility_rank(cfg, A)
lv = [engine.apply_vol_filter(cfg, x, rank) for x in bias.apply(cfg, P, engine.level_signals(cfg, P))]
low = bias.confidence_low(cfg, P, lv[0])
sel = lv[0][(lv[0].index >= "2026-11-02") & (lv[0].index < "2026-11-20")]
bars = list(sel[sel != 0].index[::5][:6]) + list(sel[sel == 0].index[::900][:2])
cache = {}; ok = 0; n = 0
for b in bars:
    d = df[df.index <= b]
    t = {k: (d if k == cfg.TIMEFRAME else v[v.index + pd.Timedelta(minutes=config.TF_SECONDS[k] // 60) <= b + pd.Timedelta(minutes=15)]) for k, v in tf.items()}
    t0 = time.time()
    try:
        s = engine.latest_signal(cfg, d, cache, t, pip)
    except engine.DataNotReady as ex:
        print(b, "DataNotReady", ex); continue
    bt = [int(x.get(b, 0)) for x in lv]; same = bt == s["levels"] and (s["lot_mult"] < 1) == bool(low.get(b, False))
    ok += same; n += 1
    print(b, round(time.time() - t0), "s | backtest", bt[0], bool(low.get(b)), "| live", s["levels"][0], s["lot_mult"], "OK" if same else "ROZDIEL",
          {k: round(v, 3) for k, v in s["probs"].items() if v is not None and k.startswith(("pl_", "ps_", "daily"))}, flush=True)
print("zhoda", ok, "/", n)
