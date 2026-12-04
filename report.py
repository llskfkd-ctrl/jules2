"""Mesacna ziskovost v pipoch, PF, suhrn a brana pred realnym uctom."""
import json
from collections import Counter
from datetime import datetime, timezone
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import mtf


def pf(x):
    gain, loss = x[x > 0].sum(), -x[x < 0].sum()
    if loss == 0:
        return float("inf") if gain > 0 else float("nan")
    return float(gain / loss)


def fpf(v):
    return "-" if v != v else ("inf" if v == float("inf") else f"{v:.2f}")


def maxdd(x):
    eq = np.concatenate([[0.0], np.cumsum(x)])
    return float((np.maximum.accumulate(eq) - eq).max())


def floating_drawdown(cfg, df, T, pip):
    """Najvacsi prepad v pipoch vratane OTVORENYCH pozicii (ocenenie na close kazdej sviecky)."""
    if not len(T):
        return 0.0
    n, close = len(df), df.close.values
    realized, floating = np.zeros(n), np.zeros(n)
    for r in T.itertuples():
        a, b = df.index.get_loc(r.entry_time), df.index.get_loc(r.exit_time)
        realized[b] += r.net_pips
        cost = r.gross_pips - r.net_pips
        floating[a:b] += r.dir * (close[a:b] - r.entry) / pip - cost
    eq = np.cumsum(realized) + floating
    peak = np.maximum.accumulate(np.maximum(eq, 0.0))
    return float((peak - eq).max())


def t_stat(T, clustered):
    """Pri viacerych obchodoch naraz nie su obchody nezavisle: prekryvajuce sa rataju ako jedna skupina."""
    x = T.net_pips
    if clustered and len(T):
        S = T.sort_values("entry_time")
        end = S.exit_time.cummax().shift()
        x = S.net_pips.groupby((~(S.entry_time < end)).cumsum()).sum()
    return float(x.mean() / x.std() * np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else 0.0


def table(trades, months, freq="M"):
    key = trades.exit_time.dt.to_period(freq)
    rows = []
    for p in months:
        x = trades.net_pips[key == p]
        rows.append(dict(period=str(p), trades=len(x), pips=round(float(x.sum()), 1), pf=pf(x),
                         win_pct=round(100 * float((x > 0).mean()), 1) if len(x) else float("nan")))
    t = pd.DataFrame(rows)
    t["cum_pips"] = t.pips.cumsum().round(1)
    return t


def show(t):
    print(f"{'obdobie':>8} {'obchody':>8} {'pipy':>9} {'PF':>6} {'uspesnost':>10} {'spolu':>9}")
    for r in t.itertuples():
        win = "-" if r.win_pct != r.win_pct else f"{r.win_pct:.0f} %"
        print(f"{r.period:>8} {r.trades:>8} {r.pips:>+9.1f} {fpf(r.pf):>6} {win:>10} {r.cum_pips:>+9.1f}")


def mtf_report(cfg, df, res):
    """Maju regresie vobec predikcnu silu? AUC na datach mimo treningu: 0.50 = minca."""
    P = res["P"].loc[res["signals"].index[0]:]
    out = dict(mode=cfg.MTF_MODE, auc_horizon={}, auc_timeframe={}, coverage={})

    def auc(p, hours):
        n = mtf.horizon_bars(cfg, hours)
        move = (df.open.shift(-(n + 1)) - df.open.shift(-1)).reindex(p.index)
        ok = p.notna() & move.notna() & (move != 0)
        up = move[ok] > 0
        if up.nunique() < 2 or p[ok].nunique() < 2:
            return 0.5
        return float(roc_auc_score(up, p[ok]))

    print(f"\n--- MTF REGRESIA (rezim {cfg.MTF_MODE}) ---")
    print("AUC podla horizontu (0.50 = nahoda):")
    for h in cfg.REG_HORIZONS_HOURS:
        out["auc_horizon"][f"{h:g}h"] = auc(mtf.combine(cfg, P, horizons=[h]), h)
        print(f"  {h:g} h: {out['auc_horizon'][f'{h:g}h']:.3f}")
    print("podla timeframe (priemerne AUC cez horizonty) a podiel testovanych sviecok, kde TF mal model aj data:")
    for tf in cfg.MTF_TIMEFRAMES:
        cover = float(mtf.combine(cfg, P, tfs=[tf]).notna().mean())
        a = float(np.mean([auc(mtf.combine(cfg, P, tfs=[tf], horizons=[h]), h) for h in cfg.REG_HORIZONS_HOURS]))
        out["coverage"][tf], out["auc_timeframe"][tf] = cover, a
        warn = "   [POZOR: kratka historia]" if cover < 0.9 else ""
        print(f"  {tf}: AUC {a:.3f} | pokrytie {100 * cover:.0f} %{warn}")
    slopes = [v["slope"] for f in res["folds"] for v in f["mtf"].values()]
    if slopes:
        out["muted_share"] = float(np.mean(np.array(slopes) == 0))
        print(f"regresie bez hlasu (na kalibracnom useku nemali kladny vztah): {100 * out['muted_share']:.0f} %")
    return out


def evaluate(cfg, df, res, source, pip=0.01):
    T, sig = res["trades"], res["signals"]
    months = pd.period_range(sig.index[0].to_period("M"), sig.index[-1].to_period("M"), freq="M")
    monthly = table(T, months)
    yearly = table(T, pd.period_range(months[0].asfreq("Y"), months[-1].asfreq("Y"), freq="Y"), "Y")
    x = T.net_pips
    last12 = T[T.exit_time.dt.to_period("M") > months[-1] - 12].net_pips
    hours_in = T.entry_time.dt.hour.isin(cfg.ROLLOVER_HOURS) | T.exit_time.dt.hour.isin(cfg.ROLLOVER_HOURS)
    clean = T.net_pips[~hours_in]
    active = monthly[monthly.trades > 0]
    m = dict(trades=len(T), pips=float(x.sum()), pf=pf(x), avg_pips=float(x.mean()) if len(x) else 0.0,
             win=float((x > 0).mean()) if len(x) else 0.0,
             max_dd=maxdd(T.sort_values("exit_time").net_pips.values),
             max_dd_open=floating_drawdown(cfg, df, T, pip), t_stat=t_stat(T, cfg.MAX_POSITIONS > 1),
             positive_months=float((active.pips > 0).mean()) if len(active) else 0.0,
             months=len(monthly), last12_pips=float(last12.sum()), last12_pf=pf(last12),
             rollover_trades=int(hours_in.sum()), rollover_pips=float(x[hours_in].sum()),
             no_rollover_pf=pf(clean), no_rollover_pips=float(clean.sum()))
    days = pd.DatetimeIndex(df.loc[sig.index[0]:sig.index[-1]].index.normalize().unique())
    days = days[days.dayofweek < 5]
    m["trades_per_day"] = len(T) / len(days)
    m["days_with_trade"] = len(set(T.entry_time.dt.normalize()) & set(days)) / len(days)
    m["forced_trades"], m["forced_pips"] = int(T.forced.sum()), float(x[T.forced].sum())
    checks = [("pocet obchodov", m["trades"], cfg.GATE_MIN_TRADES),
              ("profit factor", m["pf"], cfg.GATE_MIN_PF),
              ("t-statistika", m["t_stat"], cfg.GATE_MIN_T),
              ("podiel ziskovych mesiacov", m["positive_months"], cfg.GATE_MIN_POSITIVE_MONTHS),
              ("PF za poslednych 12 mesiacov", m["last12_pf"], cfg.GATE_MIN_PF_LAST12),
              ("PF bez obchodov okolo rolloveru", m["no_rollover_pf"], cfg.GATE_MIN_PF_NO_ROLLOVER)]
    gate = [dict(name=n, value=float(v), minimum=float(lim), ok=bool(v >= lim)) for n, v, lim in checks]
    passed = all(g["ok"] for g in gate)

    print(f"\n=== {cfg.SYMBOL} {cfg.TIMEFRAME} | {'+'.join(cfg.MODELS)} (zhoda {cfg.MIN_AGREE}) | "
          f"horizont {cfg.HORIZON_BARS} | vystup po {cfg.exit_bars} | {cfg.sltp_text()} ===")
    print(f"Data: {df.index[0]} az {df.index[-1]} ({len(df)} sviecok); test od {sig.index[0]:%Y-%m}")
    print(f"Filter volatility: ATR percentil {cfg.VOL_MIN_PCT}-{cfg.VOL_MAX_PCT}; spread {cfg.SPREAD_PIPS} pip "
          f"({cfg.SPREAD_MODE}), sklz {cfg.SLIPPAGE_PIPS}, swap L/S {cfg.SWAP_LONG_PIPS}/{cfg.SWAP_SHORT_PIPS}")
    print(f"Rollover (hodiny servera {list(cfg.ROLLOVER_HOURS)}): "
          + {"close": f"vstup do {cfg.LAST_ENTRY_HOUR}:59, otvorene obchody sa ZATVARAJU od {cfg.ROLLOVER_CLOSE_HOUR}:00",
             "block": "obchody cez rollover sa NEOTVARAJU",
             "off": "BEZ OCHRANY - vysledok okolo polnoci je skresleny"}[cfg.ROLLOVER_MODE])
    if not cfg.SWAP_LONG_PIPS and not cfg.SWAP_SHORT_PIPS:
        print("[POZOR] Swap je 0 - ak ho broker uctuje, nastav SWAP_LONG_PIPS a SWAP_SHORT_PIPS v .env.")
    print("Prvy a posledny mesiac mozu byt neuplne. Obchod patri do mesiaca, v ktorom bol zatvoreny.\n")
    print("--- MESACNE ---"); show(monthly)
    print("\n--- ROCNE ---"); show(yearly)
    print("\n--- SPOLU (len data, ktore model pri treningu nevidel) ---")
    print(f"obchody {m['trades']} | pipy {m['pips']:+.1f} | PF {fpf(m['pf'])} | priemer {m['avg_pips']:+.2f} pip | "
          f"uspesnost {100 * m['win']:.1f} % | max. prepad {m['max_dd']:.0f} pip | t {m['t_stat']:.2f}")
    print(f"ziskove mesiace {100 * m['positive_months']:.0f} % | poslednych 12 mes.: {m['last12_pips']:+.1f} pip, "
          f"PF {fpf(m['last12_pf'])}")
    print(f"okolo rolloveru (hodiny servera {list(cfg.ROLLOVER_HOURS)}): {m['rollover_trades']} obchodov, "
          f"{m['rollover_pips']:+.1f} pip | BEZ nich: {m['no_rollover_pips']:+.1f} pip, PF {fpf(m['no_rollover_pf'])}")
    since = pd.Timestamp(cfg.REPORT_SINCE)
    R = T[T.entry_time >= since]
    rm = monthly[monthly.period >= str(since.to_period("M"))]
    if len(R) and since > sig.index[0]:
        ra = rm[rm.trades > 0]
        rc = R.net_pips[~hours_in.loc[R.index]]
        m["since"] = dict(start=cfg.REPORT_SINCE, trades=len(R), pips=float(R.net_pips.sum()), pf=pf(R.net_pips),
                          max_dd=maxdd(R.sort_values("exit_time").net_pips.values), positive_months=float((ra.pips > 0).mean()),
                          t_stat=t_stat(R, cfg.MAX_POSITIONS > 1),
                          no_rollover_pips=float(rc.sum()), no_rollover_pf=pf(rc))
        s_ = m["since"]
        print(f"\n--- IBA OD {cfg.REPORT_SINCE} (obdobie mimo povodneho vyberu strategie - pozeraj hlavne sem) ---")
        print(f"obchody {s_['trades']} | pipy {s_['pips']:+.1f} | PF {fpf(s_['pf'])} | max. prepad {s_['max_dd']:.0f} pip | "
              f"t {s_['t_stat']:.2f} | ziskove mesiace {100 * s_['positive_months']:.0f} %")
        print(f"bez obchodov okolo rolloveru: {s_['no_rollover_pips']:+.1f} pip, PF {fpf(s_['no_rollover_pf'])}")
    print(f"\nobchody za obchodny den: {m['trades_per_day']:.2f} | dni so vstupom: {100 * m['days_with_trade']:.0f} %")
    print(f"najvacsi prepad vratane otvorenych pozicii: {m['max_dd_open']:.0f} pip")
    if cfg.MAX_POSITIONS > 1:
        print(f"\n--- PODLA PORADIA OBCHODU (max {cfg.MAX_POSITIONS} naraz, " + (f"rozvrh prisnosti {cfg.PYRAMID_Q_SCHEDULE}" if cfg.PYRAMID_Q_SCHEDULE else f"faktor prisnosti {cfg.PYRAMID_Q_FACTOR}") + ") ---")
        m["by_position"] = {}
        for k in range(1, cfg.MAX_POSITIONS + 1):
            y = T.net_pips[T.position_no == k]
            m["by_position"][k] = dict(trades=len(y), pips=float(y.sum()), pf=pf(y))
            avg = f"{y.mean():+.2f}" if len(y) else "-"
            print(f"  {k}. obchod v rade: {len(y):>5} obchodov | {y.sum():>+9.1f} pip | PF {fpf(pf(y))} | priemer {avg}")
        print("  t-statistika rata prekryvajuce sa obchody ako jednu skupinu.")
    if cfg.DAILY_TRADE:
        reg = x[~T.forced]
        print(f"povinne denne obchody: {m['forced_trades']}, {m['forced_pips']:+.1f} pip, PF {fpf(pf(x[T.forced]))} | "
              f"bezne signaly: {len(reg)}, {reg.sum():+.1f} pip, PF {fpf(pf(reg))}")
    if cfg.MTF_MODE != "off":
        m["mtf"] = mtf_report(cfg, df, res)
    cnt = Counter(c for f in res["folds"] for c in f["cols"])
    print("najcastejsie vybrane indikatory:",
          ", ".join(f"{k} ({100 * v // len(res['folds'])}%)" for k, v in cnt.most_common(12)))
    print("\n--- BRANA PRE REALNY UCET ---")
    for g in gate:
        print(f"  [{'OK ' if g['ok'] else 'NIE'}] {g['name']}: {fpf(g['value'])} (minimum {g['minimum']:g})")
    print("VYSLEDOK:", "PRESLA" if passed else "NEPRESLA - live na realnom ucte bude zablokovany")

    if cfg.LOT_SCHEDULE or cfg.LOT:
        lots = T.position_no.map(cfg.lot_for).astype(float) * (T.lot_mult if "lot_mult" in T else 1.0)
        T = T.assign(lot=lots)
        if cfg.SYMBOL[:3] == "EUR":                       # odhad pre EUR ucet: 1 pip = lot * 100000 * pip / kurz
            T = T.assign(eur=T.net_pips * lots * 100000 * pip / T["exit"])
            ye = T.groupby(T.exit_time.dt.year).eur.sum()
            print(f"\n--- V PENIAZOCH (odhad pre EUR ucet; lot {cfg.LOT_SCHEDULE or cfg.LOT}) ---")
            print("  " + " | ".join(f"{y}: {v:+.0f}" for y, v in ye.items()))
            print(f"  spolu {T.eur.sum():+.0f} EUR | max. prepad {maxdd(T.sort_values('exit_time').eur.values):.0f} EUR "
                  f"| PF {fpf(pf(T.eur))}")
            me = T.groupby(T.exit_time.dt.to_period("M").astype(str)).eur.sum()
            monthly = monthly.assign(eur=monthly.period.astype(str).map(me).fillna(0.0).round(2))
            m["eur_total"] = float(T.eur.sum())

    base = f"{cfg.SYMBOL}_{cfg.TIMEFRAME}"
    monthly.to_csv(cfg.REPORT_DIR / f"monthly_{base}.csv", index=False)
    T.to_csv(cfg.REPORT_DIR / f"trades_{base}.csv", index=False)
    report = dict(created=datetime.now(timezone.utc).isoformat(), fingerprint=cfg.fingerprint(), source=source,
                  data_end=str(df.index[-1]), passed=passed, gate=gate, metrics=m)
    cfg.report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nUlozene do priecinka {cfg.REPORT_DIR}: monthly_{base}.csv, trades_{base}.csv, {cfg.report_file.name}")
    return report


def real_account_allowed(cfg):
    if not cfg.ALLOW_REAL_ACCOUNT:
        return False, "ALLOW_REAL_ACCOUNT nie je true"
    if not cfg.report_file.exists():
        return False, "chyba report - spusti: python main.py all"
    r = json.loads(cfg.report_file.read_text(encoding="utf-8"))
    if r["source"] != "mt5":
        return False, "report nevznikol z dat stiahnutych z MT5"
    if r["fingerprint"] != cfg.fingerprint():
        return False, "nastavenie v .env sa od backtestu zmenilo - spusti backtest znova"
    now = datetime.now(timezone.utc)
    age = (now - datetime.fromisoformat(r["created"])).days
    data_age = (pd.Timestamp(now).tz_localize(None) - pd.Timestamp(r["data_end"])).days
    if max(age, data_age) > cfg.GATE_MAX_REPORT_AGE_DAYS:
        return False, f"report alebo jeho data su starsie ako {cfg.GATE_MAX_REPORT_AGE_DAYS} dni - spusti: python main.py all"
    if not r["passed"]:
        return False, "backtest NEPRESIEL branou"
    return True, "OK"
