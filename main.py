"""Pouzitie:
  python main.py fetch      stiahne z MT5 data pre SYMBOL a TIMEFRAME z .env
  python main.py backtest   natrenuje modely a otestuje ich po mesiacoch (walk-forward)
  python main.py all        fetch + backtest
  python main.py signal     signal pre poslednu uzavretu sviecku (nic neobchoduje)
  python main.py live       live obchodovanie
"""
import json, logging, sys
import pandas as pd
from config import cfg
import engine, report
from mt5_connector import MT5Connector


def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(cfg.LOG_FILE, encoding="utf-8")])


def connect():
    conn = MT5Connector(cfg)
    if not conn.connect():
        raise SystemExit("Nepodarilo sa pripojit k MT5.")
    return conn


def extra_timeframes():
    return cfg.data_timeframes


def download(conn):
    """Zakladny TF a (ak je zapnuta MTF regresia) vsetky dalsie timeframy."""
    df = conn.history(cfg.HISTORY_YEARS)
    others = {tf: conn.history(cfg.HISTORY_YEARS, timeframe=tf, max_bars=cfg.MTF_MAX_BARS)
              for tf in extra_timeframes()}
    return df, others


def fetch():
    conn = connect()
    try:
        df, others = download(conn)
        pip = conn.pip_size()
        info = conn.symbol()
    finally:
        conn.shutdown()
    for tf, d in {cfg.TIMEFRAME: df, **others}.items():
        d.to_csv(cfg.tf_file(tf))
        cfg.tf_file(tf).with_suffix(".json").write_text(json.dumps(dict(
            pip=pip, source="mt5", server=cfg.MT5_SERVER, swap_long_raw=info.swap_long,
            swap_short_raw=info.swap_short, swap_mode=int(info.swap_mode))), encoding="utf-8")
        print(f"Ulozene: {cfg.tf_file(tf)} ({len(d)} sviecok, {d.index[0]} az {d.index[-1]})")
    if info.swap_long or info.swap_short:
        print(f"[POZOR] Broker uvadza swap long {info.swap_long}, short {info.swap_short} (rezim {info.swap_mode}). "
              "Ak ho platis, nastav SWAP_LONG_PIPS a SWAP_SHORT_PIPS v .env.")
        if int(info.swap_mode) == 1:                  # SYMBOL_SWAP_MODE_POINTS
            k = info.point / pip
            print(f"         V pipoch: SWAP_LONG_PIPS={info.swap_long * k:g}  SWAP_SHORT_PIPS={info.swap_short * k:g}")


def read_csv(path):
    if not path.exists():
        raise SystemExit(f"Chybaju data {path} - spusti: python main.py fetch")
    df = pd.read_csv(path, parse_dates=["time"]).set_index("time").sort_index()
    return df[~df.index.duplicated()]


def load_data():
    df = read_csv(cfg.data_file)
    meta_file = cfg.data_file.with_suffix(".json")
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
    pip = meta.get("pip", 0.01 if "JPY" in cfg.SYMBOL else 0.0001)
    return df, pip, meta.get("source", "csv")


def load_tf_data(df):
    tfs = (cfg.MTF_TIMEFRAMES if cfg.MTF_MODE != "off" else []) + cfg.model_timeframes
    if not tfs:
        return None
    return {tf: df if tf == cfg.TIMEFRAME else read_csv(cfg.tf_file(tf)) for tf in dict.fromkeys(tfs)}


def backtest():
    if not cfg.TESTED_PRESET:
        print(f"[UPOZORNENIE] Pre {cfg.TIMEFRAME} nie je odskusana predvolba (pouziva sa H1).")
    df, pip, source = load_data()
    res = engine.run_backtest(cfg, df, pip, progress=True, tf_data=load_tf_data(df))
    report.evaluate(cfg, df, res, source, pip)


def signal_once():
    conn = connect()
    try:
        df, others = download(conn)
        s = engine.latest_signal(cfg, df, {}, {cfg.TIMEFRAME: df, **others}, conn.pip_size())
        pip = conn.pip_size()
    finally:
        conn.shutdown()
    print(f"Sviecka {s['time']} (cas servera), close {s['close']:.3f}")
    print("Pravdepodobnost rastu:", {k: (None if v is None else round(v, 3)) for k, v in s["probs"].items()})
    if s["mtf_p"] is not None:
        print(f"MTF regresia P(rast) spolu: {s['mtf_p']:.3f}; podla horizontu:",
              {f"{h:g}h": round(v, 3) for h, v in s["mtf_horizons"].items()})
    print(f"ATR percentil {s['vol_rank']:.2f}")
    print("SIGNAL:", {1: "BUY", -1: "SELL", 0: "ZIADNY OBCHOD"}[s["signal"]])
    entry_bar = s["time"] + pd.Timedelta(seconds=cfg.tf_seconds)
    why = engine.entry_blocked(cfg, entry_bar) if s["signal"] else None
    if why:
        print(f"  -> live by NEVSTUPIL: {why}")
    if cfg.DAILY_TRADE and not s["signal"] and s["fallback"]:
        print(f"Smer povinneho obchodu (ak dnes este nebol vstup a je {cfg.DAILY_ENTRY_HOUR}:00-21:59):",
              "BUY" if s["fallback"] > 0 else "SELL")
    if s["signal"] or s["fallback"]:
        print(f"SL {cfg.sl_dist(s['atr'], pip) / pip:.1f} pip, TP {cfg.tp_dist(s['atr'], pip) / pip:.1f} pip (0 = bez TP)")


def live():
    from live import Trader
    conn = connect()
    try:
        Trader(cfg, conn).run()
    except KeyboardInterrupt:
        print("\nUkoncene pouzivatelom.")
    finally:
        conn.shutdown()


if __name__ == "__main__":
    commands = dict(fetch=fetch, backtest=backtest, all=lambda: (fetch(), backtest()), signal=signal_once, live=live)
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        print(__doc__); sys.exit(1)
    setup_logging()
    commands[sys.argv[1]]()
