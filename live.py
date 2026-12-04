"""Live smycka. Rovnaka logika ako backtest: vstup na zaciatku novej sviecky, vystup SL/TP alebo po H svieckach."""
import logging, time
import pandas as pd
import engine
from report import real_account_allowed

log = logging.getLogger("live")


class Trader:
    def __init__(self, cfg, conn):
        self.cfg, self.conn = cfg, conn
        self.df = None
        self.cache = {}          # natrenovane modely podla obdobia
        self.done_bar = None     # sviecka, pre ktoru je rozhodnutie o vstupe uzavrete
        self.sig = None
        self.tf_data = {}        # data dalsich timeframov pre MTF regresiu
        self.stale = False
        self.dry_day = None      # den posledneho vstupu v rezime nasucho

    def check_account(self):
        if self.cfg.MAX_POSITIONS > 1:
            if not self.conn.is_hedging():
                log.warning("Netting ucet: MAX_POSITIONS sa obmedzuje na 1. Pre viac obchodov treba hedging ucet.")
            log.warning("Az %d obchodov rovnakym smerom: pri zasahu vsetkych SL je riziko priblizne "
                        "%d-nasobok rizika jedneho obchodu.", self.cfg.MAX_POSITIONS, self.cfg.MAX_POSITIONS)
        if not self.cfg.LIVE_ORDERS:
            log.warning("LIVE_ORDERS=false: ziadne prikazy sa neposielaju, iba sa vypisuju signaly.")
            return
        if self.conn.is_demo():
            log.info("DEMO ucet - prikazy povolene.")
            return
        ok, why = real_account_allowed(self.cfg)
        if not ok:
            raise SystemExit(f"REALNY UCET ZABLOKOVANY: {why}")
        log.warning("REALNY UCET - brana presla, posielaju sa skutocne prikazy.")

    # ---------- data ----------
    def _refresh(self, df, timeframe, max_bars=0):
        # rovnako dlha historia ako v backteste: kratsia by jemne zmenila indikatory a tym aj model
        if df is not None:
            new = self.conn.closed_bars(5000, timeframe)
            if new.index[0] <= df.index[-1]:           # prekryv -> ziadna diera
                return pd.concat([df[df.index < new.index[0]], new])
        return self.conn.history(self.cfg.HISTORY_YEARS, timeframe=timeframe, max_bars=max_bars)

    def update_data(self):
        self.df = self._refresh(self.df, self.cfg.TIMEFRAME)
        tfs = (self.cfg.MTF_TIMEFRAMES if self.cfg.MTF_MODE != "off" else []) + self.cfg.model_timeframes
        for tf in dict.fromkeys(tfs):
            self.tf_data[tf] = (self.df if tf == self.cfg.TIMEFRAME else
                                self._refresh(self.tf_data.get(tf), tf, self.cfg.MTF_MAX_BARS))
        self.stale = False

    # ---------- vystupy ----------
    def bars_held(self, pos, forming):
        """Kolko sviecok ubehlo od vstupnej sviecky (vstupna = 0)."""
        opened = pd.to_datetime(int(pos.time), unit="s")
        times = self.df.index.append(pd.DatetimeIndex([forming]))
        entry_i = times.searchsorted(opened, side="right") - 1
        return len(times) - 1 - entry_i

    def manage_exits(self, forming):
        flat = forming.hour in self.cfg.flat_hours and self.cfg.ROLLOVER_MODE == "close"
        for p in self.conn.my_positions():
            if flat:
                if self.cfg.LIVE_ORDERS:
                    self.conn.close(p, "pred-rolloverom")
                continue
            held = self.bars_held(p, forming)
            if held >= self.cfg.exit_bars:
                if self.cfg.LIVE_ORDERS:
                    self.conn.close(p, "time-exit")    # pri neuspechu sa zopakuje v dalsom cykle

    def reversing(self):
        return self.cfg.REVERSE_ON_OPPOSITE and self.conn.is_hedging()

    def manage_reversal(self, forming) -> bool:
        """Zavrie pozicie opacne k poslednemu vstupu, ak ten prebehol na skorsej sviecke.
        Vrati False, ked sa niektoru zavriet nepodarilo (vtedy sa v tomto cykle nevstupuje)."""
        if not self.reversing() or not self.cfg.LIVE_ORDERS:
            return True
        mine = self.conn.my_positions()
        if not mine:
            return True
        oldest = pd.to_datetime(min(int(p.time) for p in mine), unit="s")
        last = self.conn.last_entry(oldest)
        if last is None or last[0] >= forming:       # opacny vstup je na tejto sviecke -> este pockat
            return True
        done = True
        for p in mine:
            if self.conn.position_side(p) != last[1] and pd.to_datetime(int(p.time), unit="s") < last[0]:
                done = bool(self.conn.close(p, "reverse")) and done
        return done

    # ---------- vstup ----------
    def max_positions(self):
        # netting ucet zlucuje obchody do jednej pozicie (spolocne SL/TP a cas) -> iba 1
        return self.cfg.MAX_POSITIONS if self.conn.is_hedging() else 1

    def block_reason(self, s, direction, forced, mine):
        if not mine:
            return None
        if forced:
            return "Povinny denny obchod sa nepridava k otvorenej pozicii."
        side = "buy" if direction > 0 else "sell"
        same = [p for p in mine if self.conn.position_side(p) == side]
        if len(same) < len(mine) and not self.reversing():
            return f"Signal {side.upper()}, ale je otvorena pozicia opacnym smerom - nevstupujem."
        mine = same                                  # limit a prisnost sa rataju len v smere signalu
        if not mine:
            return None
        if len(mine) >= self.max_positions():
            return f"Dosiahnuty maximalny pocet otvorenych obchodov ({self.max_positions()})."
        if s["levels"][len(mine)] != direction:
            return f"Signal je na {len(mine) + 1}. obchod {side.upper()} prislaby."
        return None

    def try_entry(self, forming):
        c = self.cfg
        if self.done_bar == forming:
            return
        tick = self.conn.tick()
        lag = (pd.to_datetime(int(tick.time), unit="s") - forming).total_seconds()
        if lag < 0:
            return                                     # este neprisiel tick novej sviecky
        if self.sig is None or self.sig["bar"] != forming:
            try:
                s = engine.latest_signal(c, self.df, self.cache, self.tf_data, self.conn.pip_size())
            except engine.DataNotReady as e:
                self.stale = True                      # v dalsom cykle data stiahne znova
                log.warning("%s", e)
                if lag > c.MAX_ENTRY_DELAY_SEC:
                    self.done_bar = forming
                return
            s["bar"] = forming
            self.sig = s
            for old in sorted(self.cache)[:-24]:
                del self.cache[old]
            log.info("Sviecka %s | close %.3f | %s | ATR percentil %.2f | signal %s%s", s["time"], s["close"],
                     " ".join(f"{k}=" + ("-" if v is None else f"{v:.3f}") for k, v in s["probs"].items()), s["vol_rank"],
                     {1: "BUY", -1: "SELL", 0: "ziadny"}[s["signal"]],
                     " (zablokovany filtrom volatility)" if s["raw"] and not s["signal"] else "")
            if s["mtf_p"] is not None:
                log.info("MTF regresia P(rast) spolu %.3f | %s", s["mtf_p"],
                         " ".join(f"{h:g}h={v:.3f}" for h, v in s["mtf_horizons"].items()))
            tick = self.conn.tick()                    # trening mohol trvat dlhsie
            lag = (pd.to_datetime(int(tick.time), unit="s") - forming).total_seconds()
        s = self.sig
        direction, forced = s["signal"], False
        if direction == 0 and c.DAILY_TRADE and s["fallback"] and engine.daily_hour_ok(c, forming):
            entered = (self.conn.entered_today(forming) if c.LIVE_ORDERS else self.dry_day == forming.date())
            if not entered:
                direction, forced = s["fallback"], True
        if direction == 0:
            self.done_bar = forming
            return
        if c.CLOSE_ON_OPPOSITE and not forced:
            side_now = "buy" if direction > 0 else "sell"
            for p in self.conn.my_positions():
                if self.conn.position_side(p) != side_now:
                    log.info("Opacny signal %s - zatvaram poziciu %s.", side_now.upper(), p.ticket)
                    if c.LIVE_ORDERS:
                        self.conn.close(p, "opacny-signal")   # pri neuspechu ju block_reason nizsie zachyti
        why = engine.entry_blocked(c, forming)
        if not why and c.TREND_FILTER_EMA_D1:
            z = float(engine.d1_trend_z(c, self.df).iloc[-1])
            if engine.trend_blocks(c, z, direction):
                why = f"proti silnemu dennemu trendu (z={z:+.2f}, hranica {c.TREND_FILTER_Z:g})"
        if why:
            log.info("Signal %s, ale %s - nevstupujem.", "BUY" if direction > 0 else "SELL", why)
            self.done_bar = forming
            return
        if lag > c.MAX_ENTRY_DELAY_SEC:
            log.info("Neskoro na vstup (%.0f s po otvoreni sviecky, limit %d s) - preskakujem.", lag,
                     c.MAX_ENTRY_DELAY_SEC)
            self.done_bar = forming
            return
        if c.LIVE_ORDERS and self.conn.entered_since(forming):
            log.info("Na tejto sviecke uz vstup prebehol (napr. pred restartom) - druhy neotvaram.")
            self.done_bar = forming
            return
        mine = self.conn.my_positions()
        reason = self.block_reason(s, direction, forced, mine)
        if reason:
            log.info(reason)
            self.done_bar = forming
            return
        if not self.conn.is_hedging() and self.conn.all_positions():
            log.warning("Netting ucet a na symbole je cudzia pozicia - nevstupujem.")
            self.done_bar = forming
            return
        pip = self.conn.pip_size()
        spread = (tick.ask - tick.bid) / pip
        if c.MAX_SPREAD_PIPS and spread > c.MAX_SPREAD_PIPS + 1e-9:
            return                                     # skusa znova, kym neuplynie MAX_ENTRY_DELAY_SEC
        side = "buy" if direction > 0 else "sell"
        if forced:
            log.info("Povinny denny obchod: %s", side.upper())
        sl, tp = c.sl_dist(s["atr"], pip), c.tp_dist(s["atr"], pip)
        if not c.LIVE_ORDERS:
            log.info("[NASUCHO] %s | SL %.1f pip | TP %.1f pip | spread %.1f pip", side.upper(), sl / pip,
                     tp / pip, spread)
            self.done_bar, self.dry_day = forming, forming.date()
            return
        acc = self.conn.account()
        server_now = pd.to_datetime(int(tick.time), unit="s")
        # dnesne uzavrete obchody + aktualna strata otvorenych pozicii bota
        floating = sum(getattr(p, "profit", 0.0) + getattr(p, "swap", 0.0) for p in mine)
        if self.conn.today_closed_pnl(server_now) + min(floating, 0.0) <= -c.MAX_DAILY_LOSS * acc.balance:
            log.warning("Dosiahnuta denna strata %.1f %% - dnes uz nevstupujem.", 100 * c.MAX_DAILY_LOSS)
            self.done_bar = forming
            return
        side_now = "buy" if direction > 0 else "sell"
        k = 1 + sum(1 for p in mine if self.conn.position_side(p) == side_now)   # poradie obchodu v smere
        mult = 1.0 if forced else s.get("lot_mult", 1.0)          # nizka istota modelov -> mensi lot
        if c.lot_for(k):
            volume = self.conn.normalize_volume(c.lot_for(k) * mult)
        elif sl:
            volume = self.conn.volume_for_risk(sl, c.RISK_PER_TRADE * mult * acc.equity)
        else:
            volume = 0.0
        if volume <= 0:
            log.warning("Objem vysiel 0 (maly ucet na dane riziko, alebo bez SL a bez LOT) - nevstupujem.")
            self.done_bar = forming
            return
        # jeden pokus na sviecku: pri nejasnom vysledku prikazu radsej vynechat nez otvorit dvakrat
        self.done_bar = forming
        log.info("%d. obchod v smere %s, lot %.2f%s", k, side.upper(), volume,
                 " (nizka istota modelov)" if mult != 1 else "")
        self.conn.open(side, volume, sl, tp, "fxbot-daily" if forced else "fxbot")

    def step(self):
        forming = self.conn.forming_bar_time()
        if self.df is None or self.stale or self.df.index[-1] < self.conn.closed_bars(1).index[-1]:
            self.update_data()
        self.manage_exits(forming)                      # najprv vystup, potom vstup (ako v backteste)
        if self.manage_reversal(forming):
            self.try_entry(forming)

    def run(self):
        self.check_account()
        if not (self.cfg.SL_PIPS or self.cfg.SL_ATR) and self.cfg.LIVE_ORDERS:
            raise SystemExit("SL_PIPS=0 aj SL_ATR=0: live bez stop lossu nie je povoleny.")
        log.info("Start live %s %s. Ukoncenie: Ctrl+C (otvorene pozicie ostanu so SL/TP, casovy vystup "
                 "ale funguje len ked bot bezi).", self.cfg.SYMBOL, self.cfg.TIMEFRAME)
        while True:
            try:
                if self.conn.ensure_connected():
                    if self.cfg.LIVE_ORDERS and not self.conn.is_demo():
                        ok, why = real_account_allowed(self.cfg)
                        if not ok:                      # report zostarol: nove vstupy stop, vystupy dalej
                            log.error("Brana: %s - nove vstupy zastavene.", why)
                            forming = self.conn.forming_bar_time()
                            self.update_data(); self.manage_exits(forming)
                            self.manage_reversal(forming)
                            time.sleep(max(60, self.cfg.POLL_SEC))
                            continue
                    self.step()
            except KeyboardInterrupt:
                raise
            except Exception:
                log.exception("Chyba v cykle - pokracujem")
                time.sleep(10)
            time.sleep(self.cfg.POLL_SEC)
