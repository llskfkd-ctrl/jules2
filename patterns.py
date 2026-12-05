"""Patternove indikatory pre patternove modely (PATTERN_MODELS). Iba z uzavretych sviecok; vyssie TF (H1, H4, D1)
sa poskladaju z M15 a na sviecke t sa pouzije posledna sviecka TF uzavreta do konca sviecky t.
Kopia experimenty/patfeat2.py (kolo 6), aby backtest aj live pocitali to iste.
Skupiny (stlpce podla prefixu skupiny):
  eng   = engulfing v kontexte (velkost voci ATR, po sérii proti smeru, pri extreme rozpatia, objem) na M15/H1/H4/D1
  fibx  = Fibonacci: retracement + extenzie (1.272/1.618), zlata zona 0.618-0.65, zhoda urovni z viacerych swingov a TF
  engulf = jednoduchy engulfing, harami, outside bar na M15/H1/H4/D1 (kolo 5)
  cand2 = dalsie sviecky: hammer/shooting star v trende, marubozu, tweezer, piercing/dark cloud, kicker,
          three soldiers/crows, morning/evening star, belt hold, 3 inside up/down na M15/H1/H4/D1
Vsetky hodnoty su so znamienkom smeru (+1 rastovy pattern, -1 klesajuci), aby ich model vedel pouzit pre long aj short."""
import numpy as np, pandas as pd

FIB_R = np.array([0.236, 0.382, 0.5, 0.618, 0.786])
FIB_E = np.array([1.272, 1.618])


def _ctx(o, h, l, c, n=10):
    """Pomocne: ATR(14) z danych sviecok, poloha v rozpati n sviecok, predosly pohyb (n sviecok) v ATR."""
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    a = tr.rolling(14).mean()
    pos = (c - l.rolling(n).min()) / (h.rolling(n).max() - l.rolling(n).min()).replace(0, np.nan)
    prior = (c.shift(1) - c.shift(n + 1)) / a
    return a, pos, prior


def _age(d, idx):
    """Pocet sviecok od posledneho patternu (max 20)."""
    k = np.arange(len(d), dtype=float)
    last = pd.Series(np.where(d != 0, k, np.nan), index=idx).ffill().values
    return np.clip(np.nan_to_num(k - last, nan=20), 0, 20)


def eng(o, h, l, c, v, tag):
    a, pos, prior = _ctx(o, h, l, c)
    body = c - o; pb = body.shift(1); po, pc = o.shift(1), c.shift(1)
    bull = (body > 0) & (pb < 0) & (c >= po) & (o <= pc)
    bear = (body < 0) & (pb > 0) & (c <= po) & (o >= pc)
    d = np.where(bull, 1, np.where(bear, -1, 0)).astype(float)
    f = {f"eng_{tag}": d,
         f"eng_{tag}_size": d * (body.abs() / a).values,                       # sila tela voci ATR
         f"eng_{tag}_ratio": d * (body.abs() / pb.abs().replace(0, np.nan)).clip(upper=5).values,
         f"eng_{tag}_rev": d * (-prior).values,                                 # > 0: obrat po pohybe proti smeru
         f"eng_{tag}_ext": d * np.where(d > 0, 1 - pos, pos),                   # pri minime (bull) / maxime (bear)
         f"eng_{tag}_vol": d * (v / v.rolling(20).mean()).values,
         f"eng_{tag}_age": _age(d, c.index),
         f"eng_{tag}_last": pd.Series(np.where(d != 0, d, np.nan), index=c.index).ffill().fillna(0).values}
    return pd.DataFrame(f, index=c.index)


def _swing(h, l, n):
    hh, ll = h.rolling(n).max(), l.rolling(n).min()
    ih = h.rolling(n).apply(np.argmax, raw=True); il = l.rolling(n).apply(np.argmin, raw=True)
    return hh, ll, np.where(ih > il, 1.0, -1.0)


def fib_levels(h, l, n):
    """Ceny retracement a extenznych urovni poslednych n sviecok, smer swingu (+1 rastovy)."""
    hh, ll, up = _swing(h, l, n)
    rng = (hh - ll).values
    R = np.where(up[:, None] > 0, hh.values[:, None] - FIB_R * rng[:, None], ll.values[:, None] + FIB_R * rng[:, None])
    E = np.where(up[:, None] > 0, ll.values[:, None] + FIB_E * rng[:, None], hh.values[:, None] - FIB_E * rng[:, None])
    return R, E, up, rng


def fibx(h, l, c, a, tag, ns):
    f = {}
    allR = []
    for n in ns:
        R, E, up, rng = fib_levels(h, l, n)
        allR.append(R)
        cv = c.values
        ret = np.where(up > 0, (h.rolling(n).max().values - cv) / rng, (cv - l.rolling(n).min().values) / rng)
        gz = (ret >= 0.6) & (ret <= 0.67)                                    # zlata zona
        f[f"fibx_{tag}{n}_gz"] = np.where(gz, up, 0)
        f[f"fibx_{tag}{n}_ret"] = ret * up
        dE = np.abs((cv[:, None] - E) / a.values[:, None])
        f[f"fibx_{tag}{n}_ext"] = np.where(np.isnan(dE).all(axis=1), np.nan, np.fmin(dE[:, 0], dE[:, 1])) * up       # blizkost k extenzii (cielu swingu)
        # odraz od urovne: predosla sviecka sa dotkla urovne a uzavrela v smere swingu
        touch_up = np.any((l.values[:, None] <= R) & (cv[:, None] > R), axis=1)
        touch_dn = np.any((h.values[:, None] >= R) & (cv[:, None] < R), axis=1)
        f[f"fibx_{tag}{n}_bounce"] = np.where((up > 0) & touch_up, 1, np.where((up < 0) & touch_dn, -1, 0))
    return pd.DataFrame(f, index=c.index), allR


def engulf(o, h, l, c, tag):
    """Jednoduche engulfing / harami / outside bar (kolo 5, experimenty/patfeat.py, skupina engulf)."""
    body = c - o
    pb, pc, po = body.shift(1), c.shift(1), o.shift(1)
    f = {f"eg_{tag}_engulf": np.where((body > 0) & (pb < 0) & (c >= po) & (o <= pc), 1,
                                      np.where((body < 0) & (pb > 0) & (c <= po) & (o >= pc), -1, 0)),
         f"eg_{tag}_harami": np.where((body > 0) & (pb < 0) & (c < po) & (o > pc), 1,
                                      np.where((body < 0) & (pb > 0) & (c > po) & (o < pc), -1, 0)),
         f"eg_{tag}_outside": ((h > h.shift(1)) & (l < l.shift(1))).astype(float)}
    return pd.DataFrame(f, index=c.index)


def cand2(o, h, l, c, tag):
    a, pos, prior = _ctx(o, h, l, c)
    body = c - o; ab = body.abs(); rng = (h - l).replace(0, np.nan)
    lw, uw = np.minimum(c, o) - l, h - np.maximum(c, o)
    pb, po, pc, ph, pl = body.shift(1), o.shift(1), c.shift(1), h.shift(1), l.shift(1)
    down_before, up_before = prior < -1.0, prior > 1.0
    f = {}
    f[f"c2_{tag}_hammer"] = np.where((lw > 2 * ab) & (uw < ab) & down_before, 1,
                             np.where((uw > 2 * ab) & (lw < ab) & up_before, -1, 0))
    f[f"c2_{tag}_maru"] = np.where((ab > 0.9 * rng) & (ab > a), np.sign(body), 0)
    tol = 0.05 * a
    f[f"c2_{tag}_tweezer"] = np.where(((l - pl).abs() < tol) & (pb < 0) & (body > 0), 1,
                              np.where(((h - ph).abs() < tol) & (pb > 0) & (body < 0), -1, 0))
    mid = (po + pc) / 2
    f[f"c2_{tag}_pierce"] = np.where((pb < 0) & (body > 0) & (o < pc) & (c > mid) & (c < po), 1,
                             np.where((pb > 0) & (body < 0) & (o > pc) & (c < mid) & (c > po), -1, 0))
    f[f"c2_{tag}_kicker"] = np.where((pb < 0) & (body > 0) & (o > po), 1, np.where((pb > 0) & (body < 0) & (o < po), -1, 0))
    b2 = body.shift(2)
    f[f"c2_{tag}_soldiers"] = np.where((body > 0) & (pb > 0) & (b2 > 0) & (ab > 0.6 * rng) & (c > pc), 1,
                               np.where((body < 0) & (pb < 0) & (b2 < 0) & (ab > 0.6 * rng) & (c < pc), -1, 0))
    ab1, rng1 = ab.shift(1), rng.shift(1)
    f[f"c2_{tag}_mstar"] = np.where((b2 < 0) & (b2.abs() > 0.6 * a) & (ab1 < 0.3 * rng1) & (body > 0) & (c > (o.shift(2) + c.shift(2)) / 2), 1,
                            np.where((b2 > 0) & (b2.abs() > 0.6 * a) & (ab1 < 0.3 * rng1) & (body < 0) & (c < (o.shift(2) + c.shift(2)) / 2), -1, 0))
    f[f"c2_{tag}_belt"] = np.where((body > 0) & (lw < 0.05 * rng) & (ab > 0.7 * rng) & down_before, 1,
                           np.where((body < 0) & (uw < 0.05 * rng) & (ab > 0.7 * rng) & up_before, -1, 0))
    har = np.where((pb < 0) & (body > 0) & (c < po) & (o > pc), 1, np.where((pb > 0) & (body < 0) & (c > po) & (o < pc), -1, 0))
    har_s = pd.Series(har, index=c.index).shift(1).fillna(0)
    f[f"c2_{tag}_3inside"] = np.where((har_s > 0) & (c > o.shift(2)), 1, np.where((har_s < 0) & (c < o.shift(2)), -1, 0))
    # suhrn: posledny signal a jeho vek
    S = sum(pd.Series(np.asarray(v, float), index=c.index) for v in f.values())
    f[f"c2_{tag}_sum"] = S.values
    f[f"c2_{tag}_sum3"] = S.rolling(3).sum().values
    f[f"c2_{tag}_pos"] = pos.values
    return pd.DataFrame(f, index=c.index)


GROUPS = ("eng", "fibx", "cand2", "engulf")


def make(df, A, groups=GROUPS, base_sec=900):
    """Indikatory skupin 'groups' na indexe df (zakladny TF s dlzkou sviecky base_sec)."""
    o, h, l, c = df.open, df.high, df.low, df.close
    v = df.volume if "volume" in df else pd.Series(1.0, index=df.index)
    parts = []
    dec = df.index + pd.Timedelta(seconds=base_sec)    # cas rozhodnutia = koniec sviecky
    TFs = [("m15", None, None), ("h1", "1h", 3600), ("h4", "4h", 14400), ("d1", "1D", 86400)]
    confl = []
    for tag, rule, sec in TFs:
        if rule is None:
            R, idx = df, None
        else:
            R = df.resample(rule, label="left", closed="left").agg(
                {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
            R.index = R.index + pd.Timedelta(seconds=sec)
        Ra = (R.high - R.low).rolling(14).mean()
        F = []
        if "eng" in groups:
            F.append(eng(R.open, R.high, R.low, R.close, R.volume, tag))
        if "cand2" in groups:
            F.append(cand2(R.open, R.high, R.low, R.close, tag))
        if "engulf" in groups:
            F.append(engulf(R.open, R.high, R.low, R.close, tag))
        if "fibx" in groups:
            ns = {"m15": (48, 96, 288), "h1": (48, 120), "h4": (30, 90), "d1": (20, 60)}[tag]
            FX, allR = fibx(R.high, R.low, R.close, Ra, tag, ns)
            F.append(FX)
            confl.append((tag, R.index, np.concatenate(allR, axis=1)))
        F = pd.concat(F, axis=1)
        if rule is not None:
            F = F.reindex(F.index.union(dec)).ffill().reindex(dec); F.index = df.index
        parts.append(F)
    if "fibx" in groups:
        # zhoda Fibonacciho urovni zo vsetkych TF: pocet urovni do 0.3 ATR(M15) od ceny
        cnt = np.zeros(len(df))
        for tag, idx, L in confl:
            Ls = pd.DataFrame(L, index=idx)
            if tag != "m15":
                Ls = Ls.reindex(Ls.index.union(dec)).ffill().reindex(dec)
            Ls = Ls.values
            cnt += np.nansum(np.abs(c.values[:, None] - Ls) < 0.3 * A.values[:, None], axis=1)
        parts.append(pd.DataFrame({"fibx_confl": cnt}, index=df.index))
    return pd.concat(parts, axis=1).replace([np.inf, -np.inf], np.nan).astype("float32")
