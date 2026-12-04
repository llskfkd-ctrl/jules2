"""Velkost pozicie (lot) bez zmeny vstupov: vol targeting, equity curve filter, sucet istoty. Pocitane na V1 obchodoch."""
import sys, os; W = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, W)
import numpy as np, pandas as pd
os.environ["ENV_FILE"] = f"{W}/base.env"; sys.path.insert(0, "/home/user/jules2")
import engine, main
df, pip, _ = main.load_data(); X, A = engine.make_features(df)
D = df.close.resample("D").last().dropna()
dvol = D.diff().abs().rolling(20).mean().shift(1)                 # denna volatilita z predoslych dni
dvol_long = D.diff().abs().rolling(250).mean().shift(1)
def maxdd(x):
    e = np.r_[0, np.cumsum(x)]; return float((np.maximum.accumulate(e) - e).max())
res = {}
for s in range(3):
    T = pd.read_pickle(f"{W}/v1trades_b{s}.pkl").sort_values("exit_time").reset_index(drop=True)
    x = T.net_pips.values - 0.5
    day = T.entry_time.dt.normalize()
    v20 = dvol.reindex(day).values; v250 = dvol_long.reindex(day).values
    atr_e = A.values[T.e.values - 1]; atr_med = A.rolling(96 * 60, min_periods=500).median().shift(1).values[T.e.values - 1]
    W_ = {"rovnako": np.ones(len(T))}
    W_["vol D1 20/250"] = np.clip(np.nan_to_num(v250 / v20, nan=1), 0.5, 1.5)
    W_["vol M15 ATR"] = np.clip(np.nan_to_num(atr_med / atr_e, nan=1), 0.5, 1.5)
    W_["vol D1 opacne"] = np.clip(np.nan_to_num(v20 / v250, nan=1), 0.5, 1.5)
    # equity curve: krivka vysledkov uz UZAVRETYCH obchodov pred vstupom
    ex_t = T.exit_time.values; cum = np.r_[0, np.cumsum(x)]
    k = np.searchsorted(ex_t, T.entry_time.values, side="right")      # pocet uzavretych pred vstupom
    eq = cum[k]
    for N in (100, 300):
        ma = pd.Series(cum).rolling(N, min_periods=N // 2).mean().values[k]
        W_[f"equity<MA{N}: 0.5"] = np.where(eq < ma, 0.5, 1.0)
        W_[f"equity>MA{N}: 1.5"] = np.where(eq > ma, 1.5, 1.0)
    W_["sucet <ter: 0.5"] = np.where(T.s_sucet.values < np.nanquantile(T.s_sucet.values[(T.entry_time < "2022").values], 1/3), 0.5, 1.0)
    W_["sucet lin"] = np.clip(np.nan_to_num(T.s_sucet.values / np.nanmean(T.s_sucet.values), nan=1), 0.5, 1.5)
    for k_, w in W_.items():
        w = w / w.mean()                                             # rovnaka priemerna velkost -> porovnatelne
        y = pd.Series(x * w).groupby(T.exit_time.dt.year.values).sum()
        dv = (T.entry_time < "2022").values
        res.setdefault(k_, []).append(((x * w).sum(), (x * w)[dv].sum(), maxdd(x * w), (y < 0).sum(), y.min()))
for k_, r in res.items():
    r = np.array(r)
    print(f"{k_:22s} pipy min {r[:,0].min():7.0f} | pred 2022 min {r[:,1].min():6.0f} | DD max {r[:,2].max():5.0f} | pomer min {(r[:,0]/r[:,2]).min():5.2f} | strat. roky {int(r[:,3].max())} | najhorsi rok {r[:,4].min():5.0f}")
