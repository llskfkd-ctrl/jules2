"""Kontrola robustnosti nastavenia z .env: backtest s roznymi seedmi modelov, zvlast vyvojove a kontrolne obdobie.

  python robustness.py            3 seedy (MODEL_SEED 0, 1, 2)
  python robustness.py 5          5 seedov

Preco: lgbm/forest/mlp su nahodne. Pri teste M15 dal ten isty .env s inym seedom od 2022 PF 1.19 az 1.34.
Zmena v .env je zlepsenie, iba ak je lepsia pri VACSINE seedov a hlavne v obdobi PRED REPORT_SINCE.
Obdobie od REPORT_SINCE pouzi az na konecnu kontrolu - ak podla neho ladis, prestava byt nezavisle.
Nic neuklada do reports/ (brana pre realny ucet sa nemeni)."""
import copy, sys
import pandas as pd
from config import cfg
import engine, main, report


def stats(T, clustered):
    x = T.net_pips
    if not len(x):
        return "obchody     0"
    return (f"obchody {len(x):5d} | pipy {x.sum():+8.0f} | PF {report.fpf(report.pf(x)):>5} | "
            f"t {report.t_stat(T, clustered):5.2f} | max. prepad {report.maxdd(T.sort_values('exit_time').net_pips.values):5.0f}")


def main_():
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    df, pip, _ = main.load_data()
    tf_data = main.load_tf_data(df)
    since = pd.Timestamp(cfg.REPORT_SINCE)
    rows = []
    for s in range(k):
        c = copy.copy(cfg)
        c.MODEL_SEED = cfg.MODEL_SEED + s
        print(f"\nMODEL_SEED={c.MODEL_SEED} (MODEL_SEEDS={c.MODEL_SEEDS})")
        T = engine.run_backtest(c, df, pip, progress=True, tf_data=tf_data)["trades"]
        dev, hold = T[T.entry_time < since], T[T.entry_time >= since]
        cl = c.MAX_POSITIONS > 1
        print(f"  pred {cfg.REPORT_SINCE}: {stats(dev, cl)}")
        print(f"  od   {cfg.REPORT_SINCE}: {stats(hold, cl)}")
        rows.append((report.pf(dev.net_pips), report.pf(hold.net_pips)))
    d, h = zip(*rows)
    print(f"\nPF pred {cfg.REPORT_SINCE}: min {min(d):.3f} / max {max(d):.3f}"
          f" | od {cfg.REPORT_SINCE}: min {min(h):.3f} / max {max(h):.3f}")
    print("Rozdiel medzi dvoma nastaveniami .env, ktory je mensi nez toto rozpatie, je pravdepodobne nahoda.")


if __name__ == "__main__":
    main_()
