"""EURJPY H1 breakout + ML meta-filter bot (the frozen research candidate, see research/REPORT.md).

  python breakout_bot.py backtest   backtest of the candidate on data/ (+ data/EURJPY_H1_pre2016.csv if present)
  python breakout_bot.py signal     current decision from MT5 data, sends nothing
  python breakout_bot.py live       live loop (orders only with BRK_LIVE_ORDERS=true)

The original bot (main.py, engine.py, live.py, ...) is untouched; this is a separate, simpler strategy with
its own magic number. Backtest and live share ONE decision function (Brain.decide); tests/test_breakout_bot.py
replays it bar by bar on history and checks that it reproduces the backtest trade for trade.

Rules (all on closed H1 bid bars, broker server time):
  entry  : H1 close above the highest high of the previous N=240 bars -> long at the next open (below the lowest
           low -> short); only when flat; no entries 22:00-01:59 and Friday from 19:00
  filter : logistic-regression meta model (retrained every January 1 on all past trades of the rule that closed
           before that date) must give P(win) >= median of its own training predictions
  stop   : initial 1.0 x ATR14(H1) of the signal bar; trailing stop 4.0 x that ATR from the best price since
           entry (only tightens, moved once per closed bar); no take-profit
  exit   : stop, or close at the open of the Friday 21:00 bar (no weekend exposure)
  size   : BRK_RISK_PCT % of equity at the initial stop (default 0.5 %)

Environment (.env): MT5_* and SYMBOL as for the original bot, plus
  BRK_LIVE_ORDERS=false  BRK_RISK_PCT=0.5  BRK_MAGIC=28112027  BRK_MAX_SPREAD_PIPS=3
  BRK_CANDIDATE=research/candidates/B_breakout_meta_logit.json
"""
import json, logging, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "research"))
import common as C, strategies as S, meta as MT, candidate as K   # noqa: E402

log = logging.getLogger("breakout")
CAND_PATH = Path(os.getenv("BRK_CANDIDATE", ROOT / "research" / "candidates" / "B_breakout_meta_logit.json"))
EPS = 0.05 * C.PIP


def flags(t):
    """(flat, no_entry) for a bar starting at server time t - same rules as strategies.frames()."""
    h, dow = t.hour, t.dayofweek
    flat = dow == 4 and h >= 21
    no_entry = h in S.ROLL_HOURS or (dow == 4 and h >= 19) or flat
    return flat, no_entry


class Brain:
    """Pure decision logic. prepare() on closed bars, decide() for the bar that is opening now."""

    def __init__(self, cand):
        self.cand, self.p, self.m = cand, cand["params"], cand.get("meta")
        self._models = {}

    def prepare(self, df):
        self.df = df
        self.spec = S.FAMILIES[self.cand["family"]](df, self.p)
        self.A = S.atr(df, 14).values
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
        """Direction of the rule at closed bar j (0 = none), P(win) of the filter (None = no model) and pass."""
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

    def decide(self, now, positions, j=None):
        """now = open time of the bar that is starting; positions = [dict(ticket, dir, entry_time, sl)].
        j = index of the last CLOSED bar (default: last row). Returns a list of actions:
          ("close", ticket) | ("sl", ticket, new_sl) | ("open", dir, sl_dist, info)"""
        j = len(self.df) - 1 if j is None else j
        flat, no_entry = flags(now)
        acts = []
        if flat:
            return [("close", p["ticket"]) for p in positions]
        for p in positions:                                  # trailing stop from closed bars since entry
            e = self.df.index.searchsorted(p["entry_time"])
            if e > j:
                continue
            trd = self.p["trail"] * self.A[e - 1]
            if p["dir"] > 0:
                ns = self.df.high.values[e:j + 1].max() - trd
                if ns > p["sl"] + EPS:
                    acts.append(("sl", p["ticket"], ns))
            else:
                ns = self.df.low.values[e:j + 1].min() + trd
                if ns < p["sl"] - EPS:
                    acts.append(("sl", p["ticket"], ns))
        if positions or no_entry:
            return acts
        if self.df.index[j] + pd.Timedelta(hours=1) != now:   # last closed bar must be the previous hour
            return acts
        s, prob, ok = self.signal(j)
        if s and ok and self.A[j] == self.A[j]:
            acts.append(("open", s, self.p["sl"] * self.A[j], dict(prob=prob, bar=str(self.df.index[j]))))
        return acts


# ------------------------------------------------------------------ data
def load_history(df_broker):
    """Broker H1 bars, prefixed with data/EURJPY_H1_pre2016.csv (public feed, server time) if present -
    the research backtest trained the filter on 2007+ history."""
    pre = C.DATA / "EURJPY_H1_pre2016.csv"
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
    F = MT.feature_matrix(df) if cand.get("meta") else None
    tr = K.build_trades(cand, df, F=F)
    rows = {k: M.summarize(tr, *C.SPLITS[k]) for k in C.SPLITS}
    rs = K.risk_scaled(tr, float(os.getenv("BRK_RISK_PCT", 0.5)))
    rows.update({f"{k} (% equity)": M.summarize(rs, *C.SPLITS[k]) for k in C.SPLITS})
    pd.set_option("display.width", 200)
    print(M.table(rows).round(2).to_string())
    tr.to_csv(C.RES / f"breakout_bot_trades.csv", index=False)


class Live:
    def __init__(self, cfg, conn):
        import MetaTrader5 as mt5
        self.mt5, self.cfg, self.conn = mt5, cfg, conn
        self.cand = K.load(CAND_PATH)
        self.magic = int(os.getenv("BRK_MAGIC", 28112027))
        self.risk = float(os.getenv("BRK_RISK_PCT", 0.5)) / 100
        self.orders = os.getenv("BRK_LIVE_ORDERS", "false").lower() in ("1", "true", "yes", "ano")
        self.max_spread = float(os.getenv("BRK_MAX_SPREAD_PIPS", 3.0))
        self.done = None
        self.brain = None

    def positions(self):
        ps = self.mt5.positions_get(symbol=self.cfg.SYMBOL)
        if ps is None:
            raise RuntimeError(f"positions_get: {self.mt5.last_error()}")
        out = []
        for p in ps:
            if p.magic != self.magic:
                continue
            out.append(dict(ticket=p.ticket, dir=1 if p.type == self.mt5.POSITION_TYPE_BUY else -1,
                            entry_time=pd.to_datetime(int(p.time), unit="s").floor("h"), sl=p.sl, raw=p))
        return out

    def modify_sl(self, ticket, sl):
        info = self.conn.symbol()
        req = {"action": self.mt5.TRADE_ACTION_SLTP, "symbol": self.cfg.SYMBOL, "position": ticket,
               "sl": round(sl, info.digits), "tp": 0.0, "magic": self.magic}
        res = self.mt5.order_send(req)
        ok = res is not None and res.retcode == self.mt5.TRADE_RETCODE_DONE
        log.info("SL %s -> %.3f: %s", ticket, sl, "OK" if ok else f"{getattr(res, 'retcode', None)}")
        return ok

    def step(self):
        now = self.conn.forming_bar_time()
        if self.done == now:
            return
        df = load_history(self.conn.history(30, timeframe="H1"))
        if df.index[-1] + pd.Timedelta(hours=1) != now:
            log.warning("last closed bar %s, forming %s - waiting for data", df.index[-1], now)
            return
        self.brain = (self.brain or Brain(self.cand)).prepare(df)
        acts = self.brain.decide(now, self.positions())
        tick = self.conn.tick(); spread = (tick.ask - tick.bid) / self.conn.pip_size()
        for a in acts:
            log.info("action %s", a)
            if not self.orders:
                continue
            if a[0] == "close":
                p = next(x for x in self.positions() if x["ticket"] == a[1])
                self.conn.close(p["raw"], "brk-weekend")
            elif a[0] == "sl":
                self.modify_sl(a[1], a[2])
            elif a[0] == "open":
                if spread > self.max_spread:
                    log.warning("spread %.1f pip > %.1f - entry skipped", spread, self.max_spread); continue
                eq = self.conn.account().equity
                vol = self.conn.volume_for_risk(a[2], eq * self.risk)
                if vol <= 0:
                    log.warning("volume 0 (risk too small for min lot) - entry skipped"); continue
                self.conn.cfg.MAGIC_NUMBER = self.magic          # connector stamps orders with cfg.MAGIC_NUMBER
                self.conn.open("buy" if a[1] > 0 else "sell", vol, a[2], 0.0, "brk")
        self.done = now

    def run(self):
        if self.orders and not self.conn.is_demo() and os.getenv("BRK_ALLOW_REAL", "false").lower() != "true":
            raise SystemExit("Real account: set BRK_ALLOW_REAL=true only after a demo period.")
        log.info("breakout bot %s, orders %s, risk %.2f %%", self.cfg.SYMBOL, self.orders, self.risk * 100)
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
