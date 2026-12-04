"""MT5 connection, history download and order execution - taken over unchanged from the original bot
(mt5_connector.py); only the config import was replaced so the new bot is self-contained."""
import logging
import math
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
TF_SECONDS = {"M1": 60, "M5": 300, "M15": 900, "M30": 1800, "H1": 3600, "H4": 14400, "D1": 86400}

try:
    import MetaTrader5 as mt5
except ImportError:          # mimo Windows (napr. backtest z CSV)
    mt5 = None

log = logging.getLogger("mt5")


def _require():
    if mt5 is None:
        raise RuntimeError("Balik MetaTrader5 nie je dostupny (bezi len na Windows s nainstalovanym terminalom).")


class MT5Connector:
    def __init__(self, cfg):
        _require()
        self.cfg = cfg
        self.tf = getattr(mt5, f"TIMEFRAME_{cfg.TIMEFRAME}")
        self._manual_seen = set()

    # ---------- pripojenie ----------
    def connect(self) -> bool:
        c = self.cfg
        ok = mt5.initialize(path=c.MT5_TERMINAL_PATH) if c.MT5_TERMINAL_PATH else mt5.initialize()
        if not ok:
            log.error("initialize() zlyhalo: %s", mt5.last_error())
            return False
        if c.MT5_LOGIN:
            if not mt5.login(login=c.MT5_LOGIN, password=c.MT5_PASSWORD, server=c.MT5_SERVER):
                log.error("login() zlyhal: %s", mt5.last_error())
                return False
        if not mt5.symbol_select(c.SYMBOL, True):
            log.error("Symbol %s sa neda vybrat", c.SYMBOL)
            return False
        acc = mt5.account_info()
        log.info("Pripojene | ucet %s | %s | balance %.2f %s | demo=%s",
                 acc.login, acc.server, acc.balance, acc.currency, self.is_demo())
        return True

    def ensure_connected(self, attempts: int = 3) -> bool:
        if mt5.terminal_info() is not None and mt5.account_info() is not None:
            return True
        log.warning("Spojenie s MT5 stratene, pokus o reconnect...")
        for i in range(1, attempts + 1):
            try:
                mt5.shutdown()
            except Exception:
                pass
            time.sleep(2 * i)            # backoff - broker odmieta prilis rychly re-init
            if self.connect():
                log.info("Reconnect OK (pokus %d)", i)
                return True
        log.error("Reconnect zlyhal po %d pokusoch", attempts)
        return False

    def shutdown(self):
        mt5.shutdown()

    def is_demo(self) -> bool:
        acc = mt5.account_info()
        return acc is not None and acc.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO

    # ---------- data ----------
    def symbol(self):
        return mt5.symbol_info(self.cfg.SYMBOL)

    def tick(self):
        return mt5.symbol_info_tick(self.cfg.SYMBOL)

    def pip_size(self) -> float:
        i = self.symbol()
        return i.point * 10 if i.digits in (3, 5) else i.point

    def _to_df(self, rates) -> pd.DataFrame:
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")          # cas SERVERA brokera
        df = df.set_index("time")
        out = df[["open", "high", "low", "close"]].astype(float)
        out["volume"] = df["tick_volume"].astype(float)
        out["spread_pips"] = df["spread"].astype(float) * self.symbol().point / self.pip_size()
        return out

    @staticmethod
    def _tf_const(name):
        return getattr(mt5, f"TIMEFRAME_{name}")

    def history(self, years: float, bars_per_request: int = 20000, timeframe: str | None = None,
                max_bars: int = 0, symbol: str | None = None) -> pd.DataFrame:
        """Historia po blokoch od dneska do minulosti. Vrati iba UZAVRETE sviecky.
        symbol: iny symbol nez SYMBOL (novy bot: dalsie pary pre trenovanie)."""
        sym = symbol or self.cfg.SYMBOL
        if symbol:
            mt5.symbol_select(symbol, True)
        name = timeframe or self.cfg.TIMEFRAME
        tf, sec = self._tf_const(name), TF_SECONDS[name]
        end = datetime.now(timezone.utc) + timedelta(days=1)       # rezerva: cas servera byva pred UTC
        start = end - timedelta(days=365.25 * years)
        chunk = timedelta(seconds=sec * bars_per_request)
        parts, cur_end, misses = [], end, 0
        while cur_end > start:
            cur_start = max(cur_end - chunk, start)
            r = mt5.copy_rates_range(sym, tf, cur_start, cur_end)
            if r is not None and len(r):
                parts.append(self._to_df(r))
                misses = 0
                if max_bars and sum(map(len, parts)) >= max_bars:
                    break
            else:
                misses += 1
                if parts and misses >= 2:                          # zaciatok historie u brokera
                    break
            cur_end = cur_start
        if not parts:                                              # zalozna cesta
            r = mt5.copy_rates_from_pos(sym, tf, 0, mt5.terminal_info().maxbars)
            if r is None or not len(r):
                raise RuntimeError(f"Ziadne data pre {sym} {name}: {mt5.last_error()}. "
                                   "Otvor v MT5 graf symbolu, nechaj dotiahnut historiu a v "
                                   "Nastroje > Moznosti > Grafy nastav 'Max. sviecok v grafe' na Unlimited.")
            parts = [self._to_df(r)]
        df = pd.concat(parts)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        forming = self.forming_bar_time(name)
        df = df[df.index < forming]                                # bezaca sviecka prec
        if max_bars:
            df = df.iloc[-max_bars:]
        log.info("Stiahnutych %d sviecok %s %s (%s az %s)", len(df), sym, name,
                 df.index[0], df.index[-1])
        return df

    def closed_bars(self, n: int, timeframe: str | None = None) -> pd.DataFrame:
        tf = self._tf_const(timeframe) if timeframe else self.tf
        r = mt5.copy_rates_from_pos(self.cfg.SYMBOL, tf, 1, n)   # pos=1 vynecha beziacu sviecku
        if r is None or not len(r):
            raise RuntimeError(f"copy_rates_from_pos: {mt5.last_error()}")
        return self._to_df(r)

    def forming_bar_time(self, timeframe: str | None = None) -> pd.Timestamp:
        tf = self._tf_const(timeframe) if timeframe else self.tf
        r = mt5.copy_rates_from_pos(self.cfg.SYMBOL, tf, 0, 1)
        if r is None or not len(r):
            raise RuntimeError(f"copy_rates_from_pos: {mt5.last_error()}")
        return pd.to_datetime(int(r[0]["time"]), unit="s")

    # ---------- ucet / pozicie ----------
    def account(self):
        return mt5.account_info()

    def is_hedging(self) -> bool:
        return mt5.account_info().margin_mode == mt5.ACCOUNT_MARGIN_MODE_RETAIL_HEDGING

    @staticmethod
    def position_side(pos) -> str:
        return "buy" if pos.type == mt5.POSITION_TYPE_BUY else "sell"

    def all_positions(self):
        pos = mt5.positions_get(symbol=self.cfg.SYMBOL)
        if pos is None:                      # chyba != ziadne pozicie; inak hrozi duplicitny obchod
            raise RuntimeError(f"positions_get zlyhalo: {mt5.last_error()}")
        return list(pos)

    def manual_tickets(self) -> set:
        f = self.cfg.MANUAL_TICKETS_FILE
        if not f.exists():
            return set()
        out = set()
        for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.split("#")[0].strip()
            if line.isdigit():
                out.add(int(line))
        return out

    def is_manual(self, p, listed=None) -> bool:
        """Obchod bota, ktory si pouzivatel prevzal: zmazany TP v aplikacii alebo ticket v subore."""
        listed = self.manual_tickets() if listed is None else listed
        bot_sets_tp = bool(self.cfg.TP_PIPS or self.cfg.TP_ATR)
        manual = p.ticket in listed or (self.cfg.MANUAL_IF_NO_TP and bot_sets_tp and not p.tp)
        if manual and p.ticket not in self._manual_seen:
            self._manual_seen.add(p.ticket)
            log.warning("Obchod %s je MANUALNY (zmazany TP alebo v %s) - bot ho uz neriadi.",
                        p.ticket, self.cfg.MANUAL_TICKETS_FILE.name)
        return manual

    def my_positions(self, include_manual: bool = False):
        mine = [p for p in self.all_positions() if p.magic == self.cfg.MAGIC_NUMBER]
        if include_manual:
            return mine
        listed = self.manual_tickets()
        return [p for p in mine if not self.is_manual(p, listed)]

    def today_closed_pnl(self, server_now: pd.Timestamp) -> float:
        start = server_now.normalize().tz_localize("UTC").to_pydatetime()
        deals = mt5.history_deals_get(start, start + timedelta(days=2))
        if deals is None:
            raise RuntimeError(f"history_deals_get zlyhalo: {mt5.last_error()}")
        return sum(d.profit + d.swap + d.commission for d in deals
                   if d.magic == self.cfg.MAGIC_NUMBER and d.entry == mt5.DEAL_ENTRY_OUT)

    def entered_today(self, server_now: pd.Timestamp) -> bool:
        """Bol dnes (den servera) otvoreny obchod tymto botom? Cita sa z MT5, takze prezije restart."""
        today = server_now.normalize()
        if any(pd.to_datetime(int(p.time), unit="s") >= today for p in self.my_positions()):
            return True
        start = today.tz_localize("UTC").to_pydatetime()
        deals = mt5.history_deals_get(start, start + timedelta(days=2))
        if deals is None:
            raise RuntimeError(f"history_deals_get zlyhalo: {mt5.last_error()}")
        return any(d.magic == self.cfg.MAGIC_NUMBER and d.symbol == self.cfg.SYMBOL and d.entry == mt5.DEAL_ENTRY_IN
                   and pd.to_datetime(int(d.time), unit="s") >= today for d in deals)

    def entered_since(self, since: pd.Timestamp) -> bool:
        """Otvoril tento bot obchod od casu 'since' (cas servera)? Cita sa z MT5, takze prezije restart."""
        if any(pd.to_datetime(int(p.time), unit="s") >= since for p in self.my_positions()):
            return True
        start = since.normalize().tz_localize("UTC").to_pydatetime()
        deals = mt5.history_deals_get(start, start + timedelta(days=2))
        if deals is None:
            raise RuntimeError(f"history_deals_get zlyhalo: {mt5.last_error()}")
        return any(d.magic == self.cfg.MAGIC_NUMBER and d.symbol == self.cfg.SYMBOL and d.entry == mt5.DEAL_ENTRY_IN
                   and pd.to_datetime(int(d.time), unit="s") >= since for d in deals)

    def last_entry(self, since: pd.Timestamp):
        """Posledny vstup tohto bota od casu 'since' (cas servera): (cas, "buy"/"sell") alebo None.
        Cita sa z historie MT5, takze plati aj po restarte a aj ked ten obchod uz skoncil na SL/TP."""
        start = since.normalize().tz_localize("UTC").to_pydatetime()
        end = self.forming_bar_time().normalize().tz_localize("UTC").to_pydatetime() + timedelta(days=2)
        deals = mt5.history_deals_get(start, end)
        if deals is None:
            raise RuntimeError(f"history_deals_get zlyhalo: {mt5.last_error()}")
        mine = [d for d in deals if d.magic == self.cfg.MAGIC_NUMBER and d.symbol == self.cfg.SYMBOL
                and d.entry == mt5.DEAL_ENTRY_IN]
        if not mine:
            return None
        d = max(mine, key=lambda d: d.time)
        return pd.to_datetime(int(d.time), unit="s"), "buy" if d.type == mt5.DEAL_TYPE_BUY else "sell"

    # ---------- objednavky ----------
    def _filling(self, info):
        # filling_mode je bitova maska: 1 = FOK, 2 = IOC
        if info.filling_mode & 1:
            return mt5.ORDER_FILLING_FOK
        if info.filling_mode & 2:
            return mt5.ORDER_FILLING_IOC
        return mt5.ORDER_FILLING_RETURN

    def volume_for_risk(self, sl_distance: float, risk_money: float) -> float:
        info = self.symbol()
        tick_val = info.trade_tick_value_loss or info.trade_tick_value
        loss_per_lot = sl_distance / info.trade_tick_size * tick_val
        if loss_per_lot <= 0:
            return 0.0
        return self.normalize_volume(risk_money / loss_per_lot)

    def normalize_volume(self, vol: float) -> float:
        info = self.symbol()
        vol = math.floor(vol / info.volume_step + 1e-9) * info.volume_step
        if vol < info.volume_min:
            return 0.0                       # radsej neobchodovat nez prekrocit riziko
        return round(min(vol, info.volume_max), 8)

    def open(self, side: str, volume: float, sl_dist: float, tp_dist: float, comment: str = "fxbot"):
        """SL/TP sa meraju od BID ceny - presne ako v backteste (sviecky su bid). 0 = bez urovne."""
        info, tick = self.symbol(), self.tick()
        s = 1 if side == "buy" else -1
        min_dist = (info.trade_stops_level + 2) * info.point + (tick.ask - tick.bid)
        sl = round(tick.bid - s * max(sl_dist, min_dist), info.digits) if sl_dist else 0.0
        tp = round(tick.bid + s * max(tp_dist, min_dist), info.digits) if tp_dist else 0.0
        req = {"action": mt5.TRADE_ACTION_DEAL, "symbol": self.cfg.SYMBOL, "volume": volume,
               "type": mt5.ORDER_TYPE_BUY if s > 0 else mt5.ORDER_TYPE_SELL,
               "price": tick.ask if s > 0 else tick.bid, "sl": sl, "tp": tp,
               "deviation": self.cfg.DEVIATION_POINTS, "magic": self.cfg.MAGIC_NUMBER,
               "comment": comment[:31], "type_time": mt5.ORDER_TIME_GTC, "type_filling": self._filling(info)}
        res = mt5.order_send(req)
        if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
            log.error("order_send zlyhal: %s %s | %s", getattr(res, "retcode", None),
                      getattr(res, "comment", ""), mt5.last_error())
            return None
        log.info("OTVORENE %s %.2f @ %.3f SL %.3f TP %.3f (ticket %s)", side.upper(), volume, res.price,
                 sl, tp, res.order)
        return res

    def close(self, pos, comment: str = "time-exit"):
        info, tick = self.symbol(), self.tick()
        is_buy = pos.type == mt5.POSITION_TYPE_BUY
        req = {"action": mt5.TRADE_ACTION_DEAL, "symbol": pos.symbol, "volume": pos.volume,
               "type": mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY, "position": pos.ticket,
               "price": tick.bid if is_buy else tick.ask, "deviation": self.cfg.DEVIATION_POINTS,
               "magic": self.cfg.MAGIC_NUMBER, "comment": comment[:31],
               "type_time": mt5.ORDER_TIME_GTC, "type_filling": self._filling(info)}
        res = mt5.order_send(req)
        ok = res is not None and res.retcode == mt5.TRADE_RETCODE_DONE
        log.info("ZATVORENIE ticket %s (%s): %s", pos.ticket, comment,
                 "OK" if ok else f"{getattr(res, 'retcode', None)} {mt5.last_error()}")
        return ok
