"""PREREG8 tests of u02 (M15, native indicators, SL/TP 4/6 ATR, SIGNAL_Q 0.025) - see research/grid/PREREG8.md.

  python research/u02_tests.py mc        random-entry Monte Carlo + Deflated Sharpe (part A2, A4)
  python research/u02_tests.py sweep     96 post-training variants on stored probabilities (part B)
  python research/u02_tests.py select    causal yearly walk-forward selection over the sweep (part B)
  python research/u02_tests.py sweep9 / select9   the same over round 4 (PREREG9)

Everything goes through the bot's own engine functions (level_signals, apply_vol_filter, simulate) exactly as
engine.run_backtest calls them; only the stored model probabilities P (run_original.py) are reused.
"""
import itertools, json, os, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "research"))
import common as C, metrics as M                                   # noqa: E402

GRID = json.loads((ROOT / "research/grid/grid6_u02.json").read_text())
U02 = GRID["configs"]["v00_u02_seed0"]
COST = [f"SPREAD_PIPS={C.SPREAD_FLOOR}", f"SLIPPAGE_PIPS={C.COMMISSION + C.SLIPPAGE}",
        f"SWAP_LONG_PIPS={C.SWAP_LONG}", f"SWAP_SHORT_PIPS={C.SWAP_SHORT}"]
BASE_LINES = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines() + COST
tmp = Path(tempfile.mkstemp(suffix=".env")[1]); tmp.write_text("\n".join(BASE_LINES + U02) + "\n")
os.environ["ENV_FILE"] = str(tmp)
import config, engine, main                                       # noqa: E402

OUT = C.RES / "u02_tests"; OUT.mkdir(exist_ok=True)
P20, P2023, P2426 = ("2020-01-01", "2026-12-31 23:59"), ("2020-01-01", "2023-12-31 23:59"), ("2024-01-01", "2026-12-31 23:59")
SHOW = ("trades", "net_pips", "pf", "sharpe", "max_dd", "t_stat")


def make_cfg(over):
    """Config built from .env.example + cost model + overrides (the same lines run_original.py writes)."""
    known = {l.split("=", 1)[0].strip() for src in (GRID["configs"], json.loads(
        (ROOT / "research/grid/grid7_m15.json").read_text())["configs"]) for c in src.values() for l in c}
    for k in known | {"SIGNAL_Q", "MAX_POSITIONS", "VOL_MIN_PCT", "MAX_SPREAD_PIPS"}:
        os.environ.pop(k, None)                 # no setting may leak from the previous variant
    for line in BASE_LINES + list(over):
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1); os.environ[k.strip()] = v.strip()
    return config.Config()


_DATA = {}


def data(cfg):
    if cfg.SYMBOL not in _DATA:
        df, pip, _ = main.read_csv(cfg.data_file), 0.01, None
        _, A = engine.make_features(df, cfg.FEATURES_EXTRA)
        _DATA[cfg.SYMBOL] = (df, pip, A)
    return _DATA[cfg.SYMBOL]


def run_on_P(cfg, P):
    """Tail of engine.run_backtest from the model probabilities onward (identical calls)."""
    df, pip, A = data(cfg)
    rank = engine.volatility_rank(cfg, A)
    levels = [engine.apply_vol_filter(cfg, x, rank) for x in engine.bias.apply(cfg, P, engine.level_signals(cfg, P))]
    sig = levels[0]
    first = engine.period_start(P.index[2 * cfg.signal_window], 1) + pd.DateOffset(months=1)
    sig = sig[sig.index >= first]
    return engine.simulate(cfg, df, A, sig, pip, None, levels, None), sig


def summ(tr, per=P20):
    s = M.summarize(tr, *per)
    return {k: round(float(s[k]), 2) for k in SHOW}


def mc(n=2000, seed=7):
    cfg = make_cfg(U02)
    df, pip, A = data(cfg)
    P = pd.read_pickle(C.RES / "orig_v00_u02_seed0" / "P.pkl.gz")
    tr, sig = run_on_P(cfg, P)
    ref = pd.read_csv(C.RES / "orig_v00_u02_seed0" / "trades.csv", parse_dates=["entry_time"])
    same = len(ref) == len(tr) and np.allclose(ref.net_pips.values, tr.net_pips.values)
    print("re-run of v00 through run_on_P identical to run_original:", same)
    real = summ(tr)
    rank = engine.volatility_rank(cfg, A).reindex(sig.index)
    pos = df.index.get_indexer(sig.index)
    nxt = df.index[np.minimum(pos + 1, len(df) - 1)]
    hours_ok = (nxt.hour <= cfg.LAST_ENTRY_HOUR) & ~np.isin(nxt.hour, cfg.flat_hours)
    cand = np.where(((rank >= cfg.VOL_MIN_PCT) & (rank <= cfg.VOL_MAX_PCT)).values & hours_ok)[0]
    real_idx = np.where((sig.values != 0))[0]
    k = int(np.isin(real_idx, cand).sum())
    rng = np.random.default_rng(seed)
    out = {"a_random_time_dir": [], "b_own_time_random_dir": []}
    for _ in range(n):
        v = np.zeros(len(sig), int); pick = rng.choice(cand, k, replace=False)
        v[pick] = rng.choice([-1, 1], k)
        t, _ = engine.simulate(cfg, df, A, pd.Series(v, index=sig.index), pip, None, [pd.Series(v, index=sig.index)], None), None
        out["a_random_time_dir"].append(summ(t))
        v = np.zeros(len(sig), int); v[real_idx] = rng.choice([-1, 1], len(real_idx))
        t = engine.simulate(cfg, df, A, pd.Series(v, index=sig.index), pip, None, [pd.Series(v, index=sig.index)], None)
        out["b_own_time_random_dir"].append(summ(t))
    res = {"u02_2020_2026": real, "reproduced": bool(same), "n_draws": n, "signals_drawn": k}
    for name, rows in out.items():
        net = np.array([r["net_pips"] for r in rows]); per = np.array([r["net_pips"] / max(r["trades"], 1) for r in rows])
        res[name] = dict(p_net=float((net >= real["net_pips"]).mean()),
                         p_per_trade=float((per >= real["net_pips"] / real["trades"]).mean()),
                         net_p50=float(np.median(net)), net_p95=float(np.percentile(net, 95)),
                         trades_p50=float(np.median([r["trades"] for r in rows])))
        print(name, res[name])
    from grid_select import dsr
    res["dsr_n74"] = dsr(tr, 74, 0.293, *P20)     # sr_std = spread of Sharpe ratios across the 63-config grid (grid_select_round3.json)
    print("u02", real, "DSR(N=74)", round(res["dsr_n74"], 3))
    C.save_json(OUT / "mc.json", res)


VARIANTS = list(itertools.product(("v00_u02_seed0", "w01_M15_sl3tp45"), (0.025, 0.05, 0.075, 0.10), (1, 2, 3),
                                  (0.5, 0.0), (1.0, 2.0)))


def vname(v):
    src, q, mp, vm, ms = v
    return f"{src[:3]}_q{q}_mp{mp}_vol{vm}_spr{ms}"


SOURCES = {**GRID["configs"], **json.loads((ROOT / "research/grid/grid7_m15.json").read_text())["configs"]}
X_SRC = [k for k in SOURCES if k.startswith("x")]
# PREREG9: 12 post-training variants per round-4 source (soft voting allows only MAX_POSITIONS=1)
VARIANTS9 = [v for v in itertools.product(X_SRC, (0.025, 0.05, 0.10), (1, 2), (0.5, 0.0), (1.0,))
             if not ("ENSEMBLE=soft" in SOURCES[v[0]] and v[2] > 1)]


def _one(v):
    src, q, mp, vm, ms = v
    cfg = make_cfg(SOURCES[src] + [f"SIGNAL_Q={q}", f"MAX_POSITIONS={mp}", f"VOL_MIN_PCT={vm}", f"MAX_SPREAD_PIPS={ms}"])
    tr, _ = run_on_P(cfg, pd.read_pickle(C.RES / f"orig_{src}" / "P.pkl.gz"))
    tr["variant"] = vname(v)
    return vname(v), tr


def sweep(variants=VARIANTS, name="sweep", procs=4):
    from multiprocessing import Pool
    rows, trades = {}, []
    with Pool(procs) as pool:
        for k, tr in pool.imap(_one, variants):
            trades.append(tr)
            rows[k] = {"2020-26": summ(tr), "2020-23": summ(tr, P2023), "2024-26": summ(tr, P2426)}
            print(k, rows[k]["2020-26"], flush=True)
    pd.concat(trades).to_csv(OUT / f"{name}_trades.csv.gz", index=False)
    C.save_json(OUT / f"{name}.json", rows)


def select(files=("sweep",), name="select"):
    T = pd.concat([pd.read_csv(OUT / f"{f}_trades.csv.gz", parse_dates=["entry_time", "exit_time"]) for f in files])
    parts, chosen = [], {}
    for Y in range(2020, 2027):
        past = T[(T.entry_time >= "2018-01-01") & (T.entry_time < f"{Y}-01-01")]
        g = past.groupby("variant").net_pips
        st = pd.DataFrame({"net": g.sum(), "n": g.size(),
                           "pf": g.apply(lambda x: x[x > 0].sum() / max(-x[x < 0].sum(), 1e-9))})
        ok = st[(st.pf >= 1.3) & (st.n >= 30)]
        if ok.empty:
            chosen[Y] = None; continue
        best = ok.net.idxmax(); chosen[Y] = best
        cur = T[(T.variant == best) & (T.entry_time >= f"{Y}-01-01") & (T.entry_time < f"{Y + 1}-01-01")]
        parts.append(cur)
    S = pd.concat(parts).sort_values("entry_time")
    res = {"variants": int(T.variant.nunique()), "chosen": chosen, "2020-26": summ(S), "2020-23": summ(S, P2023),
           "2024-26": summ(S, P2426), "years": S.groupby(S.entry_time.dt.year).net_pips.sum().round(1).to_dict()}
    S.to_csv(OUT / f"{name}_trades.csv", index=False)
    print(json.dumps(res, indent=1, default=str))
    C.save_json(OUT / f"{name}.json", res)


if __name__ == "__main__":
    {"mc": mc, "sweep": sweep, "select": select, "sweep9": lambda: sweep(VARIANTS9, "sweep9"),
     "select9": lambda: select(("sweep", "sweep9"), "select9")}[sys.argv[1]]()
