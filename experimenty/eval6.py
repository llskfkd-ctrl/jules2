"""Mriezka: SIGNAL_Q, MTF_Q, rozvrh pyramidovania, meta modely, denny filter, pocet pozicii.
python eval5.py <P-subor> <htf-seed> <tag> -> grid5_<tag>.csv"""
import os, sys, copy, pickle, itertools, time
W = os.path.dirname(os.path.abspath(__file__)); os.environ["ENV_FILE"] = f"{W}/base.env"
sys.path.insert(0, "/home/user/jules2")
import numpy as np, pandas as pd
_d = pickle.load(open(f"{W}/{sys.argv[1]}", "rb"))
import config
for kv in _d["overrides"]:                      # nastavenia behu (napr. TIMEFRAME=H1, MODELS=...)
    k, v = kv.split("=", 1); os.environ[k] = v
cfg = config.Config()
import engine, main
import eval_lib as L
pfile, hseed, tag = sys.argv[1], sys.argv[2], sys.argv[3]
df, pip, _ = main.load_data(); _, A = engine.make_features(df); rank = engine.volatility_rank(cfg, A)
d = _d; P, first = d["P"], d["first"]
H = pickle.load(open(f"{W}/htf_{hseed}.pkl", "rb")); day = P.index.normalize()
for k in H: P["h_" + k] = H[k].reindex(day).values
T_ = pd.Series(True, index=P.index)
def agree(r): return (r > 0) | r.isna(), (r < 0) | r.isna()
avg = L.rel(P[[f"h_{k}" for k in ("d1", "w", "m", "q", "y")]].mean(axis=1))
DL, DS = {"-": T_}, {"-": T_}
DL["priemer 5"], DS["priemer 5"] = agree(avg)
dl, ds = zip(*(agree(L.rel(P["h_" + k])) for k in ("d1", "q", "y")))
DL["d1&q&y"], DS["d1&q&y"] = dl[0] & dl[1] & dl[2], ds[0] & ds[1] & ds[2]
SW = {"-": T_, "top30": L.top(P.sw5, .3), "top40": L.top(P.sw5, .4)}
LW = {"-": T_, ">med": L.top(P.lw5, .5), "top70": L.top(P.lw5, .7)}
META = {"-": ("-", "-"), "sw30+lw50": ("top30", ">med"), "sw40+lw70": ("top40", "top70")}
SCHED = {"tvoj 1,.5,1,...": [1, .5, 1, .5, 1, .5, 1], "rovnomerny": [1] * 7, "klesajuci": [1, .8, .6, .5, .4, .35, .3]}
rows = []; t0 = time.time()
SQS = [float(x) for x in os.environ.get("SQS", "0.2,0.3,0.4").split(",")]
MQS = [float(x) for x in os.environ.get("MQS", "0.3,0.45").split(",")]
SCHED = {k: v[:cfg.MAX_POSITIONS] + [v[-1]] * (cfg.MAX_POSITIONS - len(v)) for k, v in SCHED.items()}
for sq, mq, (sn, sc) in itertools.product(SQS, MQS, SCHED.items()):
    c0 = copy.copy(cfg); c0.SIGNAL_Q, c0.MTF_Q, c0.PYRAMID_Q_SCHEDULE = sq, mq, sc
    base = [engine.apply_vol_filter(c0, x, rank) for x in engine.level_signals(c0, P)]
    for (mn, (s_, l_)), db, npos in itertools.product(META.items(), DL, (5, 7)):
        lok = (LW[l_] & DL[db]).fillna(False).values; sok = (SW[s_] & DS[db]).fillna(False).values
        lv = [x.where(~(((x == 1).values & ~lok) | ((x == -1).values & ~sok)), 0).astype(int) for x in base[:npos]]
        c = copy.copy(c0); c.MAX_POSITIONS = npos; c.PYRAMID_Q_SCHEDULE = sc[:npos]
        T = engine.simulate(c, df, A, lv[0][lv[0].index >= first], pip, None, lv)
        rows.append(dict(seed=tag, signal_q=sq, mtf_q=mq, sched=sn, meta=mn, daily=db, pos=npos, **L.metrics(T)))
pd.DataFrame(rows).assign(config=os.environ.get("CONF", "zaklad")).to_csv(f"{W}/grid5_{tag}.csv", index=False)
print(tag, "hotovo", round(time.time() - t0), "s", file=sys.stderr)
