"""Denne 'bias' modely z vyssich casovych ramcov. Kazdy predpoveda smer DNESKA (03:00-21:59 servera) iba z dat
uzavretych pred dnesnym dnom. Walk-forward: mesacne pretrenovanie, okno 5 rokov, ako v bote.
  d1 = predosle dni, w = tyzdne, m = mesiace, q = stvrtroky, y = roky, all = vsetko spolu
python htf_models.py <seed> -> htf_<seed>.pkl (DataFrame: den x model)"""
import os, sys, pickle, time
W = os.path.dirname(os.path.abspath(__file__)); os.environ["ENV_FILE"] = f"{W}/base.env"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import main
from features import wilder, rsi
seed = int(sys.argv[1]); t0 = time.time()
df, pip, _ = main.load_data()
g = df.groupby(df.index.normalize())
D = pd.DataFrame({"open": g.open.first(), "high": g.high.max(), "low": g.low.min(), "close": g.close.last(), "n": g.size()})
D = D[D.n >= 20].drop(columns="n")
hr = df.index.hour; tr = df[(hr >= 3) & (hr <= 21)]; gt = tr.groupby(tr.index.normalize())
DY = (gt.close.last() - gt.open.first()).reindex(D.index)
c, h, l, o = D.close, D.high, D.low, D.open
TR = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
atr = wilder(TR, 14)

def daily_feats():
    f = {}
    for n in (1, 2, 3, 5, 10, 20, 60): f[f"r{n}"] = (c - c.shift(n)) / (atr * np.sqrt(n))
    for n in (10, 20, 50, 100):
        e = c.ewm(span=n, adjust=False, min_periods=n).mean(); f[f"ema{n}"] = (c - e) / atr; f[f"ema{n}_sl"] = e.diff(3) / atr
    f["rng"] = (h - l) / atr; f["body"] = (c - o) / (h - l); f["pos"] = (c - l) / (h - l)
    f["rsi14"] = rsi(c, 14); f["rsi3"] = rsi(c, 3); f["atr_r"] = atr / wilder(TR, 60)
    for n in (5, 20): f[f"hh{n}"] = (c - h.rolling(n).max()) / atr; f[f"ll{n}"] = (c - l.rolling(n).min()) / atr
    return pd.DataFrame(f)                                     # hodnota v den d = data do konca dna d

def period_feats(rule, ks, ema_span, tag):
    """Indikatory obdobia (W/M/Q/Y) platne na konci dna d: uzavrete obdobia + aktualne obdobie do dna d vratane."""
    per = D.index.to_period(rule)
    P = D.groupby(per).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                           ndays=("close", "size"))
    cur = per                                                  # obdobie dna d
    f = {}
    # uzavrete obdobia: k-te predosle obdobie voci dnu d
    prevP = P.shift(1)                                         # pre obdobie p: obdobie p-1
    pp = prevP.reindex(cur)
    pp.index = D.index
    days_per = P.ndays.median()
    for k in ks:
        ck = P.close.shift(k).reindex(cur).values              # uzaver obdobia p-k
        f[f"{tag}_r{k}"] = (pp.close.values - ck) / (atr.values * np.sqrt(days_per * k)) if k > 1 else \
            (pp.close.values - P.open.shift(1).reindex(cur).values) / (atr.values * np.sqrt(days_per))
    f[f"{tag}_lastpos"] = ((pp.close - pp.low) / (pp.high - pp.low)).values
    f[f"{tag}_dhi"] = ((c - pp.high) / atr).values; f[f"{tag}_dlo"] = ((c - pp.low) / atr).values
    # aktualne obdobie do dna d (vratane)
    co = D.open.groupby(per).transform("first"); ch = D.high.groupby(per).cummax(); cl = D.low.groupby(per).cummin()
    f[f"{tag}_todate"] = (c - co) / atr; f[f"{tag}_topos"] = (c - cl) / (ch - cl)
    f[f"{tag}_elapsed"] = pd.Series(D.groupby(per).cumcount().values, index=D.index) / days_per
    if ema_span:
        e = P.close.ewm(span=ema_span, adjust=False, min_periods=ema_span).mean().shift(1).reindex(cur).values
        f[f"{tag}_ema"] = (c.values - e) / atr.values
    return pd.DataFrame(f, index=D.index)

FE = {"d1": daily_feats(), "w": period_feats("W-SUN", (1, 2, 4, 8), 8, "w"), "m": period_feats("M", (1, 2, 3, 6), 6, "m"),
      "q": period_feats("Q", (1, 2, 4), 4, "q"), "y": period_feats("Y", (1,), 0, "y")}
FE["all"] = pd.concat([FE[k] for k in ("d1", "w", "m", "q", "y")], axis=1)
dow = pd.Series(D.index.dayofweek, index=D.index)
for k in FE:
    FE[k] = FE[k].replace([np.inf, -np.inf], np.nan).shift(1)   # den d vidi iba data do konca dna d-1
    FE[k]["dow"] = dow
ok_y = DY.notna() & (DY != 0)

def fit(Xd, yd):
    lg = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000)).fit(Xd, yd)
    gb = [lgb.LGBMClassifier(n_estimators=200, learning_rate=0.02, num_leaves=7, min_child_samples=30, subsample=0.7,
                             subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, random_state=seed * 1000 + k,
                             verbose=-1, n_jobs=1).fit(Xd, yd) for k in range(3)]
    return lambda X: 0.5 * lg.predict_proba(X)[:, 1] + 0.5 * np.mean([m.predict_proba(X)[:, 1] for m in gb], axis=0)

out = pd.DataFrame(index=D.index)
starts = pd.date_range(os.environ.get("EXP_START", "2017-01-01"), D.index[-1] + pd.offsets.MonthBegin(1), freq="MS")
for name, F in FE.items():
    valid = F.notna().all(axis=1)
    p = pd.Series(np.nan, index=D.index)
    for s in starts:
        tr_m = valid & ok_y & (D.index < s) & (D.index >= s - pd.DateOffset(years=5))
        te_m = valid & (D.index >= s) & (D.index < s + pd.DateOffset(months=1))
        if tr_m.sum() < 300 or not te_m.any():
            continue
        pr = fit(F[tr_m].values, (DY[tr_m] > 0).astype(int).values)
        p[te_m] = pr(F[te_m].values)
    out[name] = p
    print(f"{name}: {F.shape[1]} indikatorov, predikcie od {p.first_valid_index():%Y-%m}, pokrytie od 2018: "
          f"{p['2018':].notna().mean():.0%}", file=sys.stderr)
# presnost na dnoch (smer dna), zvlast pred a od 2022
for name in out:
    m = out[name].notna() & ok_y
    for lab, sel in (("pred2022", m & (D.index < "2022")), ("od2022", m & (D.index >= "2022"))):
        hit = ((out[name][sel] > 0.5) == (DY[sel] > 0)).mean()
        print(f"  {name} {lab}: presnost smeru dna {hit:.3f} (dni {int(sel.sum())})", file=sys.stderr)
pickle.dump(out, open(f"{W}/htf_{seed}.pkl", "wb"))
print("hotovo", round(time.time() - t0), "s", file=sys.stderr)
