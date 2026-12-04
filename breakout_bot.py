"""EURJPY research-candidate bot (MT5): default = portfolio E (see research/REPORT.md).

  python breakout_bot.py backtest   backtest of the candidate on data/ (+ data/EURJPY_H1_pre2016.csv if present)
  python breakout_bot.py signal     current decisions from MT5 data, sends nothing
  python breakout_bot.py live       live loop (orders only with BRK_LIVE_ORDERS=true)

The original bot (main.py, engine.py, live.py, ...) is untouched; this is a separate strategy with its own magic
numbers. Backtest and live share ONE decision path (Brain.decide over the backtester's per-bar arrays);
research/tests/test_breakout_bot.py replays it bar by bar and checks it reproduces the backtest trade for trade.

Portfolio E = 50/50 risk split of two independent H1 strategies (closed H1 bid bars, broker server time):
 B  multi-day breakout + ML filter
    entry  : H1 close above the highest high of the previous 240 bars -> long at next open (below lowest low ->
             short); only when flat; no entries 22:00-01:59 and Friday from 19:00
    filter : logistic regression, retrained each January 1 on all past trades of the rule closed before that date;
             trade only if P(win) >= median of its own training predictions
    stop   : 1.0 x ATR14(H1) of the signal bar; trailing 4.0 x that ATR from the best price since entry
    exit   : stop, or the open of the Friday 21:00 bar
 D  Tokyo-range breakout (intraday)
    range  : high/low of 03:00-10:59 server; trade only if range <= 2.0 x ATR14(H1)
    entry  : first H1 close 11:00-15:00 beyond range high/low +- 0.5 x ATR -> trade at next open
    stop / target : 2.0 x ATR / 2.0 x range; everything closed at 22:00 server
Size: weight x BRK_RISK_PCT % of equity at the initial stop.

Environment (.env): MT5_* and SYMBOL as for the original bot, plus
  BRK_LIVE_ORDERS=false  BRK_RISK_PCT=0.5  BRK_MAGIC=28112027 (members use +0, +1)  BRK_MAX_SPREAD_PIPS=3
  BRK_CANDIDATE=research/candidates/E_portfolio_B_D.json  BRK_ALLOW_REAL=false
"""
import json, logging, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "research"))
import common as C, strategies as S, meta as MT, candidate as K   # noqa: E402

log = logging.getLogger("breakout")
CAND_PATH = Path(os.getenv("BRK_CANDIDATE", ROOT / "research" / "candidates" / "E_portfolio_B_D.json"))
EPS = 0.05 * C.PIP


class Brain:
    """Pure decision logic for ONE (non-portfolio) candidate, driven by the same per-bar arrays as the research
    backtester (strategies.FAMILIES[...]): entries, stop / take-profit / trailing distances, flat and no-entry
    bars, signal exits. prepare(df) where df's LAST row may be the bar that is opening now (only its time is
    used); decide(i, positions) returns the actions at the open of bar i, using closed bars < i only."""

    def __init__(self, cand):
        self.cand, self.p, self.m = cand, cand["params"], cand.get("meta")
        self._models = {}

    def prepare(self, df):
        self.df = df
        self.spec = S.FAMILIES[self.cand["family"]](df, self.p)
        n = len(df)
        z = np.zeros(n, bool)
        self.exit_l = np.asarray(self.spec.get("exit_l", z), bool)
        self.exit_s = np.asarray(self.spec.get("exit_s", z), bool)
        self.tp_d = np.broadcast_to(np.asarray(self.spec.get("tp_d", 0.0), float), (n,))
        self.tr_d = np.broadcast_to(np.asarray(self.spec.get("tr_d", 0.0), float), (n,))
        self.max_hold = int(self.spec.get("max_hold", 0))
        if self.m:
            self.F = MT.feature_matrix(df)
            self.base, self.X0, self.y0 = MT.training_set(df, self.spec, self.F)
        return self

    def model(self, year):
        if year not in self._models:
            self._models[year] = MT.year_model(self.m["kind"], self.base, self.X0, self.y0,
                                               pd.Timestamp(f"{year}-01-01"), self.m["q"], self.m.get("seeds", 5),
                                               0, self.m.get("min_trades", 250))
        return self._models[year]

    def signal(self, j):
        """Direction of the rule at closed bar j (0 = none), P(win) of the ML filter (None = no model), pass."""
        s = 1 if self.spec["long_e"][j] else (-1 if self.spec["short_e"][j] else 0)
        if not s or not self.m:
            return s, None, bool(s)
        t = self.df.index[j]
        if t.year < self.m.get("first_year", 2012):
            return s, None, True
        ym = self.model(t.year)
        if ym is None:
            return s, None, True
        ms, thr = ym
        p = float(MT.predict(ms, np.r_[self.F.values[j], s][None, :])[0])
        return s, p, p >= thr

    def decide(self, i, positions):
        """positions = [dict(ticket, dir, entry_time, sl)]. Actions: ("close", ticket) | ("sl", ticket, price) |
        ("open", dir, sl_dist, tp_dist, info)."""
        j = i - 1
        sp = self.spec
        if sp["flat_bar"][i]:
            return [("close", p["ticket"]) for p in positions]
        acts, still = [], []
        for p in positions:
            e = int(self.df.index.searchsorted(p["entry_time"]))
            if (p["dir"] > 0 and self.exit_l[j]) or (p["dir"] < 0 and self.exit_s[j]) or \
                    (self.max_hold and i - e >= self.max_hold):
                acts.append(("close", p["ticket"])); continue
            still.append(p)
            trd = self.tr_d[e - 1] if e >= 1 else 0.0
            if trd > 0 and e <= j:                         # trailing stop from closed bars since entry
                if p["dir"] > 0:
                    ns = self.df.high.values[e:j + 1].max() - trd
                    if ns > p["sl"] + EPS:
                        acts.append(("sl", p["ticket"], ns))
                else:
                    ns = self.df.low.values[e:j + 1].min() + trd
                    if ns < p["sl"] - EPS:
                        acts.append(("sl", p["ticket"], ns))
        if still or sp["no_entry"][i]:
            return acts
        s, prob, ok = self.signal(j)
        sl = sp["sl_d"][j]
        if s and ok and sl == sl:
            acts.append(("open", s, float(sl), float(self.tp_d[j]), dict(prob=prob, bar=str(self.df.index[j]))))
        return acts


def members(cand):
    """[(member candidate, weight)] - a single strategy is a portfolio of one."""
    return list(zip(cand["members"], cand["weights"])) if cand.get("members") else [(cand, 1.0)]


# ------------------------------------------------------------------ data
def load_history(df_broker):
    """Broker H1 bars, prefixed with data/EURJPY_H1_pre2016.csv (public feed, server time) if present -
    the research backtest trained the filter on 2007+ history."""
    pre = C.DATA / "EURJPY_H1_pre2016.csv"
    if not pre.exists():                                  # compressed copy shipped with the repository
        pre = C.ROOT / "research" / "data" / "EURJPY_H1_pre2016.csv.gz"
    if pre.exists():
        p = pd.read_csv(pre, parse_dates=["time"]).set_index("time")
        p = p[p.index < df_broker.index[0]]
        df_broker = pd.concat([p, df_broker])
    if "spread_pips" not in df_broker:
        df_broker["spread_pips"] = np.nan
    return df_broker


# ------------------------------------------------------------------ commands
def cmd_backtest():
    import metrics as M
    cand = K.load(CAND_PATH)
    df = load_history(C.read_bars("H1"))
    F = MT.feature_matrix(df) if K.needs_features(cand) else None
    tr = K.build_trades(cand, df, F=F)
    rows = {k: M.summarize(tr, *C.SPLITS[k]) for k in C.SPLITS}
    rs = K.risk_scaled(tr, float(os.getenv("BRK_RISK_PCT", 0.5)))
    rows.update({f"{k} (% equity)": M.summarize(rs, *C.SPLITS[k]) for k in C.SPLITS})
    pd.set_option("display.width", 200)
    print(M.table(rows).round(2).to_string())
    tr.to_csv(C.RES / f"breakout_bot_trades.csv", index=False)


class Live:
    """One MT5 loop for all members of the candidate; member k trades with magic BRK_MAGIC + k and risks
    weight x BRK_RISK_PCT % of equity at its initial stop."""

    def __init__(self, cfg, conn):
        import MetaTrader5 as mt5
        self.mt5, self.cfg, self.conn = mt5, cfg, conn
        self.cand = K.load(CAND_PATH)
        self.magic = int(os.getenv("BRK_MAGIC", 28112027))
        self.risk = float(os.getenv("BRK_RISK_PCT", 0.5)) / 100
        self.orders = os.getenv("BRK_LIVE_ORDERS", "false").lower() in ("1", "true", "yes", "ano")
        self.max_spread = float(os.getenv("BRK_MAX_SPREAD_PIPS", 3.0))
        self.members = [(Brain(m), w, self.magic + k) for k, (m, w) in enumerate(members(self.cand))]
        self.done = None

    def positions(self, magic):
        ps = self.mt5.positions_get(symbol=self.cfg.SYMBOL)
        if ps is None:
            raise RuntimeError(f"positions_get: {self.mt5.last_error()}")
        return [dict(ticket=p.ticket, dir=1 if p.type == self.mt5.POSITION_TYPE_BUY else -1,
                     entry_time=pd.to_datetime(int(p.time), unit="s").floor("h"), sl=p.sl, raw=p)
                for p in ps if p.magic == magic]

    def modify_sl(self, pos, sl, magic):
        info = self.conn.symbol()
        req = {"action": self.mt5.TRADE_ACTION_SLTP, "symbol": self.cfg.SYMBOL, "position": pos["ticket"],
               "sl": round(sl, info.digits), "tp": pos["raw"].tp, "magic": magic}
        res = self.mt5.order_send(req)
        ok = res is not None and res.retcode == self.mt5.TRADE_RETCODE_DONE
        log.info("SL %s -> %.3f: %s", pos["ticket"], sl, "OK" if ok else f"{getattr(res, 'retcode', None)}")
        return ok

    def step(self):
        now = self.conn.forming_bar_time()
        if self.done == now:
            return
        closed = load_history(self.conn.history(30, timeframe="H1"))
        latest = self.conn.closed_bars(1, "H1").index[-1]
        if closed.index[-1] != latest:
            log.warning("history ends %s but MT5 has closed bar %s - waiting for data", closed.index[-1], latest)
            return
        last = closed.iloc[[-1]].copy(); last.index = pd.DatetimeIndex([now])
        last[["open", "high", "low"]] = last.close.values[0]          # placeholder: only its time is used
        df = pd.concat([closed, last])
        tick = self.conn.tick(); spread = (tick.ask - tick.bid) / self.conn.pip_size()
        for brain, w, magic in self.members:
            brain.prepare(df)
            pos = self.positions(magic)
            for a in brain.decide(len(df) - 1, pos):
                log.info("[%s] action %s", brain.cand["name"], a)
                if not self.orders:
                    continue
                if a[0] == "close":
                    self.conn.close(next(p for p in pos if p["ticket"] == a[1])["raw"], "brk-exit")
                elif a[0] == "sl":
                    self.modify_sl(next(p for p in pos if p["ticket"] == a[1]), a[2], magic)
                elif a[0] == "open":
                    if spread > self.max_spread:
                        log.warning("spread %.1f pip > %.1f - entry skipped", spread, self.max_spread); continue
                    vol = self.conn.volume_for_risk(a[2], self.conn.account().equity * self.risk * w)
                    if vol <= 0:
                        log.warning("volume 0 (risk below min lot) - entry skipped"); continue
                    self.conn.cfg.MAGIC_NUMBER = magic                # connector stamps cfg.MAGIC_NUMBER
                    self.conn.open("buy" if a[1] > 0 else "sell", vol, a[2], a[3], "brk")
        self.done = now

    def run(self):
        if self.orders and not self.conn.is_demo() and os.getenv("BRK_ALLOW_REAL", "false").lower() != "true":
            raise SystemExit("Real account: set BRK_ALLOW_REAL=true only after a demo period.")
        log.info("bot %s on %s, orders %s, risk %.2f %%", self.cand["name"], self.cfg.SYMBOL, self.orders,
                 self.risk * 100)
        while True:
            try:
                if self.conn.ensure_connected():
                    self.step()
            except KeyboardInterrupt:
                raise
            except Exception:
                log.exception("error in loop - continuing")
            time.sleep(10)


def cmd_live(signal_only=False):
    from config import cfg
    from mt5_connector import MT5Connector
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(ROOT / "breakout.log")])
    conn = MT5Connector(cfg)
    if not conn.connect():
        raise SystemExit("MT5 connection failed")
    try:
        L = Live(cfg, conn)
        if signal_only:
            L.orders = False; L.step()
        else:
            L.run()
    finally:
        conn.shutdown()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "backtest":
        cmd_backtest()
    elif cmd == "signal":
        cmd_live(signal_only=True)
    elif cmd == "live":
        cmd_live()
    else:
        print(__doc__)
