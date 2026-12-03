"""Faza 2: vystupy a filter hodin na vybranych kombinaciach filtrov. python eval3.py P2_b0.pkl -> grid3_<OUT>.csv"""
import os, sys, copy, pickle, itertools, time
W = os.path.dirname(os.path.abspath(__file__)); os.environ["ENV_FILE"] = f"{W}/base.env"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from config import cfg
import engine, main
import eval_lib as L
df, pip, _ = main.load_data()
_, A = engine.make_features(df)
rank = engine.volatility_rank(cfg, A)
CANDS = [("sw5 top30", "lw5>med", "d1_5 suhlas", 5), ("sw5 top40", "lw5>med", "d1_5 suhlas", 5),
         ("sw5 top30", "lw5>med", "d1_5 suhlas", 3), ("-", "-", "-", 7)]
rows = []
for f in sys.argv[1:]:
    t0 = time.time()
    P, first = (lambda d: (d["P"], d["first"]))(pickle.load(open(f"{W}/{f}", "rb")))
    base = [engine.apply_vol_filter(cfg, x, rank) for x in engine.level_signals(cfg, P)]
    ent_hour = pd.Series((P.index + pd.Timedelta(seconds=cfg.tf_seconds)).hour, index=P.index)
    HOURS = {"-": pd.Series(True, index=P.index), "bez 13-17": ~ent_hour.between(13, 17)}
    for (sg, lg, db, npos), (hn, hm), sl, slm, tp, ex in itertools.product(
            CANDS, HOURS.items(), (20, 30, 45), (0, 2, 3), (50, 100, 0), (16, 32, 48)):
        lv = L.gated(P, base, sg, lg, db, npos, extra=hm)
        c = copy.copy(cfg); c.MAX_POSITIONS = npos; c.PYRAMID_Q_SCHEDULE = cfg.PYRAMID_Q_SCHEDULE[:npos]
        c.SL_PIPS, c.SL_MIN_ATR, c.TP_PIPS, c.EXIT_BARS = float(sl), float(slm), float(tp), ex
        T = engine.simulate(c, df, A, lv[0][lv[0].index >= first], pip, None, lv)
        rows.append(dict(seed=f, short=sg, long=lg, daily=db, pos=npos, hours=hn, sl=sl, sl_min_atr=slm, tp=tp,
                         exit=ex, **L.metrics(T)))
    print(f, "hotovo", round(time.time() - t0), "s", file=sys.stderr)
pd.DataFrame(rows).to_csv(f"{W}/grid3_{os.environ.get('OUT', 'x')}.csv", index=False)
