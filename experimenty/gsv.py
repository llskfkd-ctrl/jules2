"""Validacia vybranych konfiguracii na inom seede. python gsv.py <seed>"""
import sys, os; W = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, W)
import pandas as pd, gs
C = {"V1 (sucasne)": (0.6, 0.3, "tvoj", 7, 0.3, 0.5, True, "-", 5, 0.5),
     "A: V1 + istota 0.25": (0.6, 0.3, "tvoj", 7, 0.3, 0.5, True, "-", 5, 0.25),
     "B: SQ0.7 rovnomerny + 0.25": (0.7, 0.3, "rovnomerny", 7, 0.3, 0.5, True, "-", 5, 0.25),
     "C: B + long bez meta": (0.7, 0.3, "rovnomerny", 7, 0.3, 1.0, True, "-", 5, 0.25),
     "D: B + koniec mes. 6": (0.7, 0.3, "rovnomerny", 7, 0.3, 0.5, True, "-", 6, 0.25),
     "E: SQ0.6 MQ0.4 rovnomerny + 0.25": (0.6, 0.4, "rovnomerny", 7, 0.3, 0.5, True, "-", 5, 0.25)}
rows = [dict(config=k, **gs.run(*v)) for k, v in C.items()]
pd.DataFrame(rows).to_csv(f"{W}/gsv_{gs.s}.csv", index=False); print(gs.s, "hotovo", file=sys.stderr)
