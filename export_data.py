"""Export historie z MT5 do CSV (iba cita data, nic neobchoduje).

  python export_data.py                     vsetky predvolene timeframy
  python export_data.py H1 M15              iba vybrane timeframy
  python export_data.py M1 --years 5        vlastny pocet rokov pre vypisane timeframy

Vystup: export/<SYMBOL>_<TF>.zip (v nom CSV a info o symbole; ziadne prihlasovacie udaje).
Cas je cas SERVERA brokera. Symbol a pripojenie sa citaju z .env."""
import argparse, io, json, logging, zipfile
from config import cfg, BASE_DIR, TF_SECONDS
from mt5_connector import MT5Connector

# predvoleny pocet rokov; kratsie TF maju velke subory a broker pre ne obvykle ma kratsiu historiu
YEARS = {"H1": 30, "M30": 30, "M15": 30, "M5": 10, "M1": 3}


def main():
    ap = argparse.ArgumentParser(description="Export historie z MT5 do CSV")
    ap.add_argument("timeframes", nargs="*", help="napr. H1 M15 (bez zadania: " + " ".join(YEARS) + ")")
    ap.add_argument("--years", type=float, help="pocet rokov historie")
    args = ap.parse_args()
    tfs = [t.upper() for t in args.timeframes] or list(YEARS)
    bad = [t for t in tfs if t not in TF_SECONDS]
    if bad:
        raise SystemExit(f"Neznamy timeframe: {bad}; povolene: {list(TF_SECONDS)}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    conn = MT5Connector(cfg)
    if not conn.connect():
        raise SystemExit("Nepodarilo sa pripojit k MT5.")
    out = BASE_DIR / "export"
    out.mkdir(exist_ok=True)
    summary = []
    try:
        info, pip = conn.symbol(), conn.pip_size()
        for tf in tfs:
            years = args.years or YEARS.get(tf, 30)
            try:
                df = conn.history(years, timeframe=tf)
            except Exception as e:                    # jeden zlyhany TF nezastavi ostatne
                summary.append(f"{tf:4} CHYBA: {e}")
                continue
            name = f"{cfg.SYMBOL}_{tf}"
            meta = dict(symbol=cfg.SYMBOL, timeframe=tf, source="mt5", server=getattr(conn.account(), "server", ""),
                        pip=pip, digits=info.digits, swap_long_raw=info.swap_long, swap_short_raw=info.swap_short,
                        swap_mode=int(info.swap_mode), bars=len(df), start=str(df.index[0]), end=str(df.index[-1]))
            path = out / f"{name}.zip"
            tmp = path.with_suffix(".zip.part")          # pri chybe neostane polovicny zip s platnym menom
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
                # CSV ide rovno do zipu (M1 za par rokov ma stovky MB - netreba ho drzat cely v pamati)
                with z.open(f"{name}.csv", "w", force_zip64=True) as raw, \
                        io.TextIOWrapper(raw, encoding="utf-8", newline="") as fh:
                    df.to_csv(fh)
                z.writestr(f"{name}.json", json.dumps(meta, indent=1))
            tmp.replace(path)
            got = (df.index[-1] - df.index[0]).days / 365.25
            note = f"  <- menej ako pozadovanych {years:g} rokov" if got < years - 0.5 else ""
            summary.append(f"{tf:4} {len(df):9d} sviecok  {df.index[0]} az {df.index[-1]}  "
                           f"{path.stat().st_size / 1e6:6.1f} MB{note}")
    finally:
        conn.shutdown()
    print(f"\nHotovo, subory su v priecinku {out}")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
