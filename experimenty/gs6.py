"""Kolo 6: vazene hlasovanie modelov. Kazdy hlasujuci model da hlas -1/0/+1, signal = znamienko vazeneho suctu,
ak |sucet| >= prah. Hlasujuci: lgbm (M15), lgbm@H4, MTF regresia, denny model (priemer d1,w,m,q,y), meta model
(long/short), patternove modely (eng, fibx, cand2, fib, engulf, candle, trend).
Metriky (ako kolo 5): naklad 0.5 pip/obchod, pipy od 2018 vazene lotom (normalizovane na priemerny lot 1),
stratove mesiace 2018-01 az 2026-11 (107), PF z vazenych pipov.
python gs6.py <seed> <stage> [args]"""
import sys, os, copy, json, itertools, time, pickle
W = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, W)
import numpy as np, pandas as pd
import v1, engine, bias, mtf as MTF, eval_lib as L

s = int(sys.argv[1]); stage = sys.argv[2] if len(sys.argv) > 2 else "base"
G = v1.load(f"P2_b{s}.pkl", s); P = G["P"]; df, A, pip = G["df"], G["A"], G["pip"]
P["meta_l"], P["meta_s"] = P.lw5, P.sw5
P["daily_bias"] = P[[f"h_{k}" for k in ("d1", "w", "m", "q", "y")]].mean(axis=1)
cfg0 = copy.copy(G["cfg"]); cfg0.MAX_POSITIONS = 7; cfg0.PYRAMID_Q_SCHEDULE = [1] * 7
rank = engine.volatility_rank(cfg0, A)
w = cfg0.signal_window
if os.path.exists(f"{W}/xm_{s}.pkl"):          # dalsie klasifikatory (xmodels.py): lgbm@H1, logit, forest
    XM = pickle.load(open(f"{W}/xm_{s}.pkl", "rb")).reindex(P.index)
    for col in XM.columns:
        if col not in P: P[col] = XM[col].values
GR = ["eng", "fibx", "cand2", "fib", "engulf", "candle", "trend"]
GR = [g for g in GR if os.path.exists(f"{W}/patm_{g}_{s}.pkl")]
for g in GR:
    M = pickle.load(open(f"{W}/patm_{g}_{s}.pkl", "rb")).reindex(P.index)
    P[f"pl_{g}"], P[f"ps_{g}"] = M.pl.values, M.ps.values
rel = lambda x: bias._rel(cfg0, x)
pr = lambda x: rel(x).rolling(w, min_periods=w // 4).rank(pct=True).shift(1)
PR = {}
def prc(col):
    if col not in PR: PR[col] = pr(P[col]).values
    return PR[col]
GFROM, GTO, GSPLIT = (os.environ.get("GS6_FROM", "2018-01"), os.environ.get("GS6_TO", "2026-11"),
                      os.environ.get("GS6_SPLIT", "2022-01"))
MONTHS = pd.period_range(GFROM, GTO, freq="M")
YEARS = range(int(GFROM[:4]), int(GTO[:4]) + 1)
FIRST = G["first"]
BLOCKS = [pd.Timestamp(x) for x in os.environ.get("GS6_BLOCKS", "").split(",") if x]
if BLOCKS: BLOCKS.append((pd.Period(GTO, "M") + 1).start_time)
T_ = np.ones(len(P), bool)

# ---------------- hlasy ----------------
_vc = {}
def vote(name, q):
    """-1/0/+1 hlas modelu 'name' pri prahu q (podiel najsilnejsich nedavnych hodnot)."""
    if name == "lgbm@H4" and name not in P:   # zakladny TF H4: vyssi model je lgbm@D1
        name = [m for m in cfg0.MODELS if "@" in m][0]
    k = (name, q)
    if k in _vc: return _vc[k]
    c = copy.copy(cfg0); c.SIGNAL_Q = q; c.MTF_Q = q
    if name in ("lgbm", "lgbm@H4", "lgbm@H1", "logit", "forest") or name.startswith("lgbm@"):
        v = engine.votes(c, P, name)
    elif name.startswith("dly_"):              # samostatny denny model periody (d1, w, m, q, y)
        r = rel(P["h_" + name[4:]])
        thr = r.abs().rolling(w, min_periods=w // 4).quantile(1 - q).shift(1) if q < 1 else 0
        v = np.where(r.abs() > thr, np.sign(r), 0)
    elif name == "mtf":
        v = MTF.votes(c, P)
    elif name == "daily":                      # q >= 1: vzdy hlasuje podla znamienka (ako filter v bote)
        r = rel(P.daily_bias)
        if q >= 1: v = np.sign(r.fillna(0)).values
        else:
            thr = r.abs().rolling(w, min_periods=w // 4).quantile(1 - q).shift(1)
            v = np.where(r.abs() > thr, np.sign(r), 0)
    else:                                      # meta / patternove modely: long skore vs short skore
        lc, sc = ("meta_l", "meta_s") if name == "meta" else (f"pl_{name}", f"ps_{name}")
        lu, su = prc(lc) > 1 - q, prc(sc) > 1 - q
        v = np.where(lu & ~su, 1, np.where(su & ~lu, -1, 0))
    _vc[k] = np.nan_to_num(np.asarray(v, float))
    return _vc[k]

def weighted_signal(spec):
    """spec: dict(wts={name: (vaha, q)}, thr=prah, veto=[mena], min_n=min. pocet suhlasnych hlasov)."""
    S = np.zeros(len(P)); n_up = np.zeros(len(P)); n_dn = np.zeros(len(P))
    for name, (wt, q) in spec["wts"].items():
        if wt == 0: continue
        v = vote(name, q); S += wt * v; n_up += v > 0; n_dn += v < 0
    sig = np.where(S >= spec["thr"] - 1e-9, 1, np.where(S <= -spec["thr"] + 1e-9, -1, 0))
    if spec.get("min_n"):
        sig = np.where(((sig > 0) & (n_up >= spec["min_n"])) | ((sig < 0) & (n_dn >= spec["min_n"])), sig, 0)
    for name in spec.get("veto", []):          # model, ktory hlasuje proti, obchod zastavi
        wt, q = spec["wts"].get(name, (1, 0.3))
        v = vote(name, q); sig = np.where(sig * v < 0, 0, sig)
    return sig

def gates(spec):
    """Tvrde filtre ako v bote: meta short/long, denny filter (ak 'daily_gate')."""
    lok, sok = T_.copy(), T_.copy()
    if spec.get("meta_s", 1) < 1: sok &= bias._top(cfg0, P.meta_s, spec["meta_s"]).fillna(False).values
    if spec.get("meta_l", 1) < 1: lok &= bias._top(cfg0, P.meta_l, spec["meta_l"]).fillna(False).values
    if spec.get("daily_gate", True):
        r = rel(P.daily_bias); lok &= ((r > 0) | r.isna()).values; sok &= ((r < 0) | r.isna()).values
    for g, q in spec.get("pat_gate", {}).items():   # patternovy model ako filter: neotvarat, ak je proti
        lok &= ~(prc(f"ps_{g}") > 1 - q) | (prc(f"pl_{g}") > 1 - q)
        sok &= ~(prc(f"pl_{g}") > 1 - q) | (prc(f"ps_{g}") > 1 - q)
    return lok, sok

def run(spec, label=None, keep=False):
    sig = weighted_signal(spec)
    lok, sok = gates(spec)
    sig = np.where(((sig > 0) & ~lok) | ((sig < 0) & ~sok), 0, sig)
    c = copy.copy(cfg0); c.SKIP_MONTH_END_DAYS = spec.get("me", 5); c.CONF_LOW_LOT = spec.get("conf", 0.25)
    c.MAX_POSITIONS = spec.get("pos", 7); c.PYRAMID_Q_SCHEDULE = [1] * c.MAX_POSITIONS
    c.CONF_MODELS = spec.get("conf_models", [])                  # modely vo velkosti lotu; [] = MODELS (ako v bote)
    for k, v in spec.get("cfg", {}).items():                     # nastavenia bota: SL/TP/EXIT_BARS/ROLLOVER_MODE/filtre
        setattr(c, k, v)
    if spec.get("every", 1) > 1:              # vstup iba na kazdej n-tej sviecke (napr. M5 -> kazdych 10 minut)
        step = cfg0.tf_seconds // 60 * spec["every"]
        sig = np.where(((P.index.hour * 60 + P.index.minute) % step) == 0, sig, 0)
    x = engine.apply_vol_filter(c, pd.Series(sig.astype(int), index=P.index), rank)
    x = x[x.index >= FIRST]
    lv = [x] * c.MAX_POSITIONS
    low = bias.confidence_low(c, P, x) if c.CONF_LOW_LOT != 1 else None
    T = engine.simulate(c, df, A, x, pip, None, lv, low)
    return metrics(T, spec, label, keep)

def metrics(T, spec=None, label=None, keep=False):
    if len(T) == 0:
        return dict(seed=s, label=label, spec=json.dumps(spec) if spec is not None else None, n=0, pips=0.0, pf=0.0,
                    dd=0.0, lose_m=0, worst_m=0.0, lose_y=0, pips_dev=0.0, pf_dev=0.0, lose_m_dev=0, pips_hold=0.0, pf_hold=0.0)
    wt = (T.lot_mult / T.lot_mult.mean()).values
    xx = (T.net_pips.values - 0.5) * wt
    T = T.assign(x=xx).sort_values("exit_time")
    T = T[(T.entry_time >= GFROM) & (T.exit_time.dt.to_period("M") <= pd.Period(GTO, "M"))]
    mo = T.groupby(T.exit_time.dt.to_period("M")).x.sum().reindex(MONTHS, fill_value=0.0)
    yr = T.groupby(T.exit_time.dt.year).x.sum().reindex(YEARS, fill_value=0.0)
    dv = (T.entry_time < GSPLIT).values
    out = dict(seed=s, label=label, spec=json.dumps(spec) if spec is not None else None, n=len(T),
               pips=float(T.x.sum()), pf=float(L.pf(T.x)), dd=L.maxdd(T.x.values),
               lose_m=int((mo < 0).sum()), worst_m=float(mo.min()), lose_y=int((yr < 0).sum()),
               pips_dev=float(T.x[dv].sum()), pf_dev=float(L.pf(T.x[dv])), lose_m_dev=int((mo[mo.index < pd.Period(GSPLIT, "M")] < 0).sum()),
               pips_hold=float(T.x[~dv].sum()), pf_hold=float(L.pf(T.x[~dv])),
               **{f"y{y}": float(yr[y]) for y in YEARS})
    for i, (b0, b1) in enumerate(zip(BLOCKS[:-1], BLOCKS[1:])):     # bloky obdobia (GS6_BLOCKS)
        xb = T.x[(T.entry_time >= b0) & (T.entry_time < b1)]
        out[f"b{i}_pips"], out[f"b{i}_pf"] = float(xb.sum()), float(L.pf(xb)) if len(xb) else 0.0
    if keep: out["_T"] = T; out["_mo"] = mo
    return out

# ---------------- zaklad = konfiguracia C (.env.odporucane) ----------------
def spec_C(**kw):
    sp = dict(wts={"lgbm": (1, 0.7), "lgbm@H4": (1, 0.7), "mtf": (1, 0.3)}, thr=2, veto=["lgbm", "lgbm@H4", "mtf"],
              meta_s=0.3, meta_l=1.0, daily_gate=True, me=5, conf=0.25, pos=7)
    sp.update(kw); return sp

def rand_spec(rng, with_pat):
    q_core = float(rng.choice([0.5, 0.6, 0.7, 0.8]))
    wts = {"lgbm": (float(rng.choice([0.5, 1, 1.5, 2])), q_core),
           "lgbm@H4": (float(rng.choice([0.5, 1, 1.5, 2])), q_core),
           "mtf": (float(rng.choice([0.5, 1, 1.5, 2])), float(rng.choice([0.2, 0.3, 0.4])))}
    dmode = rng.choice(["gate", "vote", "gate+vote", "none"])
    if "vote" in dmode: wts["daily"] = (float(rng.choice([0.5, 1, 1.5])), float(rng.choice([0.5, 1.0])))
    if rng.random() < 0.5: wts["meta"] = (float(rng.choice([0.5, 1, 1.5])), float(rng.choice([0.3, 0.5])))
    if with_pat:
        for g in GR:
            if rng.random() < 0.45: wts[g] = (float(rng.choice([0.25, 0.5, 1])), float(rng.choice([0.2, 0.3, 0.5])))
    tot = sum(v[0] for v in wts.values())
    thr = float(np.round(rng.uniform(0.3, 0.7) * tot * 2) / 2)
    thr = max(thr, 1.0)
    veto = [n for n in ("lgbm", "lgbm@H4", "mtf") if rng.random() < 0.6]
    return dict(wts=wts, thr=thr, veto=veto, min_n=int(rng.choice([0, 2])), meta_s=float(rng.choice([0.3, 0.5, 1.0])),
                meta_l=float(rng.choice([0.5, 1.0])), daily_gate="gate" in dmode, me=5, conf=0.25, pos=7)

def save(rows, name):
    pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]).to_csv(f"{W}/{name}", index=False)

if __name__ == "__main__":
    t0 = time.time(); rows = []
    if stage == "base":
        rows.append(run(spec_C(), "C"))
        print(rows[-1], file=sys.stderr)
        save(rows, f"gs6_base_{s}.csv")
    elif stage in ("core", "pat"):
        # nahodne hladanie vah: rovnake specifikacie pre vsetky seedy (seed generatora = cislo davky)
        batch = int(sys.argv[3]); n = int(sys.argv[4])
        rng = np.random.default_rng(1000 + batch + (500 if stage == "pat" else 0))
        rows.append(run(spec_C(), "C"))
        for i in range(n):
            sp = rand_spec(rng, stage == "pat")
            rows.append(run(sp, f"{stage}{batch}_{i}"))
            if i % 50 == 0: print(i, round(time.time() - t0), file=sys.stderr, flush=True)
        save(rows, f"gs6_{stage}{batch}_{s}.csv")
    elif stage == "list":
        # zoznam specifikacii z JSON suboru [[label, spec], ...]
        items = json.load(open(sys.argv[3]))
        for lab, sp in items:
            rows.append(run(sp, lab))
        save(rows, f"gs6_{os.path.splitext(os.path.basename(sys.argv[3]))[0]}_{s}.csv")
    print(s, stage, len(rows), "hotovo", round(time.time() - t0), "s", file=sys.stderr)
