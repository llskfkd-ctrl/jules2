"""Kopia engine.simulate s moznostou predcasneho vystupu.
exit_fn(e, s, entry, i, k_last) -> k (vystup na open k, e < k <= k_last) alebo None.
rule: dict(be=ATR na posun SL na vstup, be_lock=ATR zisku zamknuteho, trail=ATR trailing) - z udajov do k-1."""
import numpy as np, pandas as pd
import engine
from engine import d1_trend_z, trend_blocks, daily_hour_ok, swap_nights

OPEN_EXITS = ("cas", "otoc", "roll", "opak", "model")

def simulate(cfg, df, A, sig, pip, levels, exit_fn=None, rule=None, block_slot=False):
    o, h, l = df.open.values, df.high.values, df.low.values
    spr = df.spread_pips.values if "spread_pips" in df else np.zeros(len(df))
    a, H, n = A.values, cfg.exit_bars, len(df)
    side = cfg.SPREAD_MODE == "side"
    ask_add = spr * pip if side else np.zeros(n)
    hours = df.index.hour.values
    tz = d1_trend_z(cfg, df).values if cfg.TREND_FILTER_EMA_D1 else None
    flat = np.isin(hours, cfg.flat_hours)
    close_mode = cfg.ROLLOVER_MODE == "close"
    pos = df.index.get_indexer(sig.index)
    lv = [x.reindex(sig.index).fillna(0).values for x in (levels or [])]
    rule = rule or {}
    be, be_lock, trail = rule.get("be"), rule.get("be_lock", 0.0), rule.get("trail")
    trades, book = [], []
    sv = sig.values
    for t in np.where(sv != 0)[0]:
        i, s = pos[t], sv[t]
        e = i + 1
        if e >= n:
            continue
        book = [p for p in book if (p.get("jb", p["j"]) > e if p["reason"] in OPEN_EXITS else p["j"] >= e)]
        if cfg.CLOSE_ON_OPPOSITE:
            for p in book:
                if p["dir"] != s and (p["j"] > e or (p["j"] == e and p["reason"] not in ("cas", "roll", "model"))):
                    p.update(x=o[e], j=e, reason="opak")
            book = [p for p in book if p["dir"] == s]
        opposite = [p for p in book if p["dir"] != s]
        same = len(book) - len(opposite)
        if same >= cfg.MAX_POSITIONS or (opposite and not cfg.REVERSE_ON_OPPOSITE):
            continue
        if same and lv[same][t] != s:
            continue
        if cfg.MAX_SPREAD_PIPS and spr[e] > cfg.MAX_SPREAD_PIPS:
            continue
        if close_mode:
            if flat[e] or hours[e] > cfg.LAST_ENTRY_HOUR:
                continue
        elif flat[e:min(e + H + 1, n)].any():
            continue
        if tz is not None and trend_blocks(cfg, tz[i], s):
            continue
        entry, x, j, reason = o[e], None, None, None
        sd, td = cfg.sl_dist(a[i], pip), cfg.tp_dist(a[i], pip)
        SL = entry - s * sd if sd else None
        TP = entry + s * td if td else None
        best = entry
        for k in range(e, min(e + H, n)):
            if k > e and (be is not None or trail is not None):   # uprava SL z uzavretej sviecky k-1
                best = max(best, h[k - 1]) if s > 0 else min(best, l[k - 1])
                fav = s * (best - entry)
                if be is not None and fav >= be * a[i]:
                    nsl = entry + s * be_lock * a[i]
                    SL = nsl if SL is None else (max(SL, nsl) if s > 0 else min(SL, nsl))
                if trail is not None:
                    nsl = best - s * trail * a[i]
                    if fav >= trail * a[i]:
                        SL = nsl if SL is None else (max(SL, nsl) if s > 0 else min(SL, nsl))
            if close_mode and k > e and flat[k]:
                x, j, reason = o[k], k, "roll"
                break
            q = ask_add[k]
            if SL is not None and ((s > 0 and l[k] <= SL) or (s < 0 and h[k] + q >= SL)):
                x, j, reason = (min(SL, o[k]) if s > 0 else max(SL, o[k] + q) - q), k, "SL"
                break
            if TP is not None and ((s > 0 and h[k] >= TP) or (s < 0 and l[k] + q <= TP)):
                x, j, reason = (TP if s > 0 else TP - q), k, "TP"
                break
        if x is None:
            if e + H >= n:
                j, reason = n, "cas"
            else:
                x, j, reason = o[e + H], e + H, "cas"
        if exit_fn is not None and x is not None:
            # posledna sviecka, na ktorej open sa este da rozhodnut: pri SL/TP aj sviecka j, inak j-1
            k_last = j if reason in ("SL", "TP") else j - 1
            if k_last > e:
                k = exit_fn(e, s, entry, i, k_last)
                if k is not None:
                    jb = j if block_slot else k
                    x, j, reason = o[k], k, "model"
        c = e + 1
        if opposite and c < n:
            for p in opposite:
                if p["j"] > c or (p["j"] == c and p["reason"] not in ("cas", "roll", "model")):
                    p.update(x=o[c], j=c, reason="otoc")
        rec = {"dir": int(s), "e": e, "j": j, "entry": entry, "x": x, "reason": reason, "no": same + 1}
        if reason == "model": rec["jb"] = jb
        book.append(rec); trades.append(rec)
    rows = []
    for p in trades:
        if p["x"] is None:
            continue
        e, j, s = p["e"], p["j"], p["dir"]
        gross = s * (p["x"] - p["entry"]) / pip
        if cfg.SPREAD_MODE == "side":
            spread = max(cfg.SPREAD_PIPS, spr[e] if s > 0 else spr[min(j, n - 1)])
        elif cfg.SPREAD_MODE == "mt5":
            spread = max(cfg.SPREAD_PIPS, spr[e])
        else:
            spread = cfg.SPREAD_PIPS
        swap = swap_nights(df.index[e], df.index[j]) * (cfg.SWAP_LONG_PIPS if s > 0 else cfg.SWAP_SHORT_PIPS)
        rows.append((df.index[e], df.index[j], s, p["entry"], p["x"], p["reason"], gross,
                     gross - spread - cfg.SLIPPAGE_PIPS + swap, False, p["no"], e, j))
    return pd.DataFrame(rows, columns=["entry_time", "exit_time", "dir", "entry", "exit", "reason",
                                       "gross_pips", "net_pips", "forced", "position_no", "e", "j"])
