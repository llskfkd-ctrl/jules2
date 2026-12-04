"""New EURJPY bot (branch claude/novy-pristup-ml): ML ensemble over pattern / level / statistics features.
Only the MT5 connection, data download and order execution come from the original bot (fxml/mt5io.py).

  python -m fxml.bot backtest           backtest of the frozen settings on data/ (CSV), same code as the research
  python -m fxml.bot signal             decision for the last closed H1 bar from MT5 data (sends nothing)
  python -m fxml.bot live               live loop (orders only with FX_LIVE_ORDERS=true)

Decision path (identical in backtest and live, fxml/evaluate.scores):
  every January Y the five models (logit, LightGBM, ExtraTrees, kNN, MLP; long and short separately) are trained on
  all H1 bars since 2008 up to Y-01-01 (triple-barrier outcomes, last T+2 bars purged). Their probabilities are
  ranked against their own out-of-sample predictions of the two previous years, combined by the vote of
  fxml/frozen.json, and the bar is traded when the vote passes. Exits: stop / target in ATR14 multiples set on the
  order, time exit after T bars, everything closed Friday 21:00 server time.

.env (same MT5_* and SYMBOL as the original bot) plus:
  FX_LIVE_ORDERS=false  FX_RISK_PCT=0.5  FX_MAGIC=28122026  FX_MAX_SPREAD_PIPS=3  FX_ALLOW_REAL=false
"""
import json, logging, os, sys, time, pickle
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "research"))
from fxml import wf, evaluate as EV                                       # noqa: E402

log = logging.getLogger("fxbot")
FROZEN = Path(__file__).resolve().parent / "frozen.json"
CACHE = Path(__file__).resolve().parent / "live"; CACHE.mkdir(exist_ok=True)


def settings():
    s = json.loads(FROZEN.read_text(encoding="utf-8"))
    return SimpleNamespace(**s)


def env_cfg():
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / os.getenv("ENV_FILE", ".env"), override=True)
    except ImportError:
        pass
    g = os.getenv
    return SimpleNamespace(
        MT5_LOGIN=int(g("MT5_LOGIN") or 0), MT5_PASSWORD=g("MT5_PASSWORD", ""), MT5_SERVER=g("MT5_SERVER", ""),
        MT5_TERMINAL_PATH=g("MT5_TERMINAL_PATH", ""), SYMBOL=g("SYMBOL", "EURJPY"), TIMEFRAME="H1",
        MAGIC_NUMBER=int(g("FX_MAGIC", "28122026")), DEVIATION_POINTS=int(g("DEVIATION_POINTS", "20")),
        MANUAL_TICKETS_FILE=ROOT / g("MANUAL_TICKETS_FILE", "manual_tickets.txt"),
        MANUAL_IF_NO_TP=g("MANUAL_IF_NO_TP", "true").lower() == "true", TP_PIPS=0.0, TP_ATR=1.0,
        LIVE_ORDERS=g("FX_LIVE_ORDERS", "false").lower() == "true", RISK_PCT=float(g("FX_RISK_PCT", "0.5")),
        MAX_SPREAD=float(g("FX_MAX_SPREAD_PIPS", "3")), ALLOW_REAL=g("FX_ALLOW_REAL", "false").lower() == "true")


class Brain:
    """Holds the yearly models and produces the decision for the last closed bar."""

    def __init__(self, st, symbol="EURJPY"):
        self.st, self.symbol = st, symbol
        self.T = wf.GEOM[st.geom]["T"]

    def _year_file(self, Y):
        return CACHE / f"models_{self.symbol}_{self.st.geom}_{Y}.pkl"

    def models_for(self, Y, X, RL, RS, elig, idx, pool_data=None):
        f = self._year_file(Y)
        if f.exists():
            return pickle.loads(f.read_bytes())
        extra = []
        for p, dp in (pool_data or {}).items():                  # pooled training rows (frozen.json "pool")
            Xp, Ap, _, nep, RLp, RSp = wf.prepare(dp, p, self.st.geom)
            extra.append((Xp, RLp, RSp, (~nep) & (Ap > 0), dp.index))
        fitted = wf.fit_year(X, RL, RS, elig, idx, Y, self.T, tuple(self.st.models), 2, self.symbol, self.st.geom,
                             extra)
        f.write_bytes(pickle.dumps(fitted))
        return fitted

    def predictions(self, df, pool_data=None):
        """Out-of-sample predictions of every model for the years Y-4 .. Y (Y = year of the last bar)."""
        X, A, flat, no_entry, RL, RS = wf.prepare(df, self.symbol, self.st.geom)
        idx = df.index; elig = (~no_entry) & (A > 0)
        Y = idx[-1].year
        P = pd.DataFrame(index=idx); P["elig"] = elig
        for m in self.st.models:
            P[f"{m}_L"] = np.nan; P[f"{m}_S"] = np.nan
        for y in range(Y - 4, Y + 1):
            te = (idx.year == y) & elig
            if not te.any():
                continue
            fitted = self.models_for(y, X, RL, RS, elig, idx, pool_data)
            for (m, side), mdl in fitted.items():
                P.loc[te, f"{m}_{side}"] = mdl.predict_proba(X.values[te])[:, 1]
        return P[P.index.year >= Y - 4], A

    def decide(self, df, pool_data=None):
        P, A = self.predictions(df, pool_data)
        le, se = EV.scores(P, tuple(self.st.models), self.st.ens, self.st.q)
        d = 1 if le[-1] else (-1 if se[-1] else 0)
        return d, float(A[-1]), P.index[-1]


def cmd_backtest():
    st = settings()
    sym = "EURJPY"
    df = wf.load(sym)
    tag = "_pool" if getattr(st, "pool", None) else ""
    P = pd.read_pickle(wf.OUT / f"oos_{st.geom}_{sym}{tag}.pkl.gz")
    t = wf.OUT / f"oos_{st.geom}_{sym}_test.pkl.gz"           # 2024+ (exists after the final test)
    if t.exists():
        P = pd.concat([P, pd.read_pickle(t)]).sort_index()
    le, se = EV.scores(P, tuple(st.models), st.ens, st.q)
    tr = EV.backtest(df, P, st.geom, le, se)
    import metrics as M
    for lab, (a, b) in list(EV.SPLITS.items()) + [("test", ("2024-01-01", "2026-12-31"))]:
        s = M.summarize(tr, a, b)
        print(lab, {k: round(s[k], 2) for k in ("trades", "net_pips", "pf", "sharpe", "max_dd", "t_stat")})
    tr.to_csv(CACHE / "backtest_trades.csv", index=False)


class Live:
    def __init__(self, cfg, conn, st):
        self.cfg, self.conn, self.st = cfg, conn, st
        self.brain = Brain(st, cfg.SYMBOL)
        g = wf.GEOM[st.geom]; self.sl, self.tp, self.T = g["sl"], g["tp"], g["T"]
        self.last_bar = None

    def history(self, symbol=None):
        """Broker H1 history; before the broker's first bar the public H1 used in the research is prepended
        (data/EURJPY_H1_pre2016.csv, rawdata/snowguru/<PAIR>_H1.csv) so training matches the backtest."""
        sym = symbol or self.cfg.SYMBOL
        df = self.conn.history(years=20, symbol=symbol)
        if df.index[0] > pd.Timestamp("2009-01-01"):
            old = ROOT / "data" / "EURJPY_H1_pre2016.csv"
            pre = None
            if sym == "EURJPY" and old.exists():
                pre = pd.read_csv(old, parse_dates=["time"]).set_index("time")
            elif (ROOT / "rawdata" / "snowguru" / f"{sym}_H1.csv").exists():
                import common as C
                pre = C.public_h1(sym)
            if pre is not None:
                df = pd.concat([pre[pre.index < df.index[0]], df])
        return df

    def pool_data(self):
        """Other pairs for pooled training - only needed when a new year's models must be trained."""
        Y = self.conn.forming_bar_time().year
        if all(self.brain._year_file(y).exists() for y in range(Y - 4, Y + 1)):
            return None
        return {p: self.history(p) for p in getattr(self.st, "pool", [])}

    def step(self, orders):
        forming = self.conn.forming_bar_time()
        if forming == self.last_bar:
            return
        df = self.history()
        flat, no_entry = wf.masks(pd.DatetimeIndex([forming]))
        mine = self.conn.my_positions()
        for p in mine:                                           # time exit / weekend
            held = int((df.index >= pd.to_datetime(int(p.time), unit="s").floor("h")).sum())
            if flat[0] or held >= self.T:
                if orders:
                    self.conn.close(p, "time-exit" if not flat[0] else "weekend")
                else:
                    log.info("would close %s (held %d bars)", p.ticket, held)
        d, a, t = self.brain.decide(df, self.pool_data())
        log.info("bar %s decision %s ATR %.3f", t, {1: "LONG", -1: "SHORT", 0: "none"}[d], a)
        self.last_bar = forming
        if d == 0 or flat[0] or no_entry[0] or self.conn.my_positions():
            return
        tick, pip = self.conn.tick(), self.conn.pip_size()
        if (tick.ask - tick.bid) / pip > self.cfg.MAX_SPREAD:
            log.info("spread %.1f pips > max - no entry", (tick.ask - tick.bid) / pip); return
        risk = self.conn.account().equity * self.cfg.RISK_PCT / 100
        vol = self.conn.volume_for_risk(self.sl * a, risk)
        if not orders or vol <= 0:
            log.info("signal only: %s %.2f lots, SL %.3f TP %.3f", "BUY" if d > 0 else "SELL", vol, self.sl * a,
                     self.tp * a)
            return
        self.conn.open("buy" if d > 0 else "sell", vol, self.sl * a, self.tp * a, comment="fxml")


def cmd_live(signal_only=False):
    from fxml.mt5io import MT5Connector
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(ROOT / "fxbot.log")])
    cfg, st = env_cfg(), settings()
    conn = MT5Connector(cfg)
    if not conn.connect():
        raise SystemExit("MT5 connection failed")
    try:
        if cfg.LIVE_ORDERS and not conn.is_demo() and not cfg.ALLOW_REAL:
            raise SystemExit("Real account: FX_ALLOW_REAL=true only after a demo period.")
        L = Live(cfg, conn, st)
        if signal_only:
            L.step(orders=False); return
        while True:
            try:
                if conn.ensure_connected():
                    L.step(orders=cfg.LIVE_ORDERS)
            except KeyboardInterrupt:
                raise
            except Exception:
                log.exception("error in loop - continuing")
            time.sleep(15)
    finally:
        conn.shutdown()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"backtest": cmd_backtest, "signal": lambda: cmd_live(True), "live": cmd_live}.get(cmd, lambda: print(__doc__))()
