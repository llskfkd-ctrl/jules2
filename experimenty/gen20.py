"""Zoznam specifikacii pre 20-rocny test (kolo 7): hlasovanie x vystupy x trendovy filter.
python gen20.py <intraday|swing> <EXIT_BARS zakladu> <SL_PIPS> <TP_PIPS> -> s20_<rodina>.json"""
import sys, json, itertools
fam, eb, sl0, tp0 = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
common = dict(min_n=0, meta_s=0.3, meta_l=1.0, daily_gate=True, me=5, conf=0.25, pos=7)
V = {
 "dot": dict(wts={"lgbm": [1, 0.7], "lgbm@H4": [1, 0.7], "mtf": [1, 0.3]}, thr=2, veto=["lgbm", "lgbm@H4", "mtf"]),
 "C": dict(wts={"lgbm": [0.75, 0.7], "lgbm@H4": [0.75, 0.7], "mtf": [1.5, 0.4], "daily": [1.5, 0.5]}, thr=3, veto=["mtf"]),
 "A": dict(wts={"lgbm": [0.75, 0.7], "lgbm@H4": [0.75, 0.7], "mtf": [1.5, 0.4], "daily": [1.5, 0.5], "cand2": [0.25, 0.5]}, thr=3, veto=["mtf"]),
 "AF": dict(wts={"lgbm": [0.75, 0.7], "lgbm@H4": [0.75, 0.7], "mtf": [1.5, 0.4], "daily": [1.5, 0.5], "cand2": [0.25, 0.5],
                 "forest": [0.25, 0.7]}, thr=3.125, veto=["mtf"]),
}
X = {"fix": dict(SL_PIPS=sl0, TP_PIPS=tp0)}
for a, b in ((0.5, 0.5), (1.5, 1.5), (1, 2)):
    X[f"fix{a:g}x{b:g}"] = dict(SL_PIPS=sl0 * a, TP_PIPS=tp0 * b)
for sa, ta in itertools.product((1.5, 2.5, 4), (0, 3, 6)):
    X[f"atr{sa:g}/{ta:g}"] = dict(SL_PIPS=0.0, TP_PIPS=0.0, SL_ATR=sa, TP_ATR=ta, SL_MIN_ATR=0.0)
E_ = {"e1": eb, "e0.5": max(1, eb // 2), "e2": eb * 2} if fam == "swing" else {"e1": eb, "e0.67": max(1, eb * 2 // 3), "e1.5": eb * 3 // 2}
Z = {"z1.5": 1.5, "z1": 1.0, "zoff": 99.0}
out = []
for (vn, v), (xn, x), (en, e), (zn, z) in itertools.product(V.items(), X.items(), E_.items(), Z.items()):
    if en != "e1" and not xn.startswith(("fix", "atr2.5")): continue
    if zn != "z1.5" and xn not in ("fix", "atr2.5/3", "atr2.5/0"): continue
    sp = dict(v, **common); sp["cfg"] = dict(x, EXIT_BARS=e, TREND_FILTER_Z=z)
    out.append([f"{vn}|{xn}|{en}|{zn}", sp])
json.dump(out, open(f"s20_{fam}.json", "w")); print(len(out))
