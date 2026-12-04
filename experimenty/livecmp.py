exec(open("livecheck.py").read().split("cache = {}")[0])
import bias, numpy as np
B = pickle.load(open(f"{W}/bot_v1s0.pkl", "rb")); P = B["P"]
_, A = engine.make_features(df)
rank = engine.volatility_rank(cfg, A)
lv = [engine.apply_vol_filter(cfg, x, rank) for x in bias.apply(cfg, P, engine.level_signals(cfg, P))]
low = bias.confidence_low(cfg, P, lv[0])
sel = lv[0][(lv[0].index >= "2026-11-02") & (lv[0].index < "2026-11-20")]
bars = list(sel[sel != 0].index[::7][:6]) + list(sel[sel == 0].index[::900][:3])
cache = {}; ok = 0
for b in bars:
    d = df[df.index <= b]; t = {k: (d if k == cfg.TIMEFRAME else v[v.index + pd.Timedelta(minutes=config.TF_SECONDS[k] // 60) <= b + pd.Timedelta(minutes=15)]) for k, v in tf.items()}
    try:
        s = engine.latest_signal(cfg, d, cache, t, pip)
    except engine.DataNotReady as ex:
        print(b, 'DataNotReady', ex, {k: str(v.index[-1]) for k, v in t.items()}); continue
    bt = [int(x.get(b, 0)) for x in lv]; same = bt == s["levels"] and (s["lot_mult"] < 1) == bool(low.get(b, False))
    ok += same
    print(b, "backtest", bt, low.get(b), "| live", s["levels"], s["lot_mult"], "OK" if same else "ROZDIEL")
print("zhoda", ok, "/", len(bars))
