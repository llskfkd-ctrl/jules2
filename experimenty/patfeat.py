"""Patternove indikatory (iba z uzavretych sviecok): Fibonacci, sviečkove patterny na M15/H1/H4, prierazy."""
import numpy as np, pandas as pd
FIB = np.array([0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0])

def candles(o, h, l, c, tag):
    body = c - o; rng = (h - l).replace(0, np.nan); ab = body.abs()
    pb, pc, po = body.shift(1), c.shift(1), o.shift(1)
    lw, uw = np.minimum(c, o) - l, h - np.maximum(c, o)
    f = {}
    f[f"{tag}_engulf"] = np.where((body > 0) & (pb < 0) & (c >= po) & (o <= pc), 1, np.where((body < 0) & (pb > 0) & (c <= po) & (o >= pc), -1, 0))
    f[f"{tag}_harami"] = np.where((body > 0) & (pb < 0) & (c < po) & (o > pc), 1, np.where((body < 0) & (pb > 0) & (c > po) & (o < pc), -1, 0))
    f[f"{tag}_pin"] = np.where((lw > 2 * ab) & (lw > 0.6 * rng), 1, np.where((uw > 2 * ab) & (uw > 0.6 * rng), -1, 0))
    f[f"{tag}_doji"] = (ab < 0.1 * rng).astype(float)
    f[f"{tag}_inside"] = ((h < h.shift(1)) & (l > l.shift(1))).astype(float)
    f[f"{tag}_outside"] = ((h > h.shift(1)) & (l < l.shift(1))).astype(float)
    b2 = body.shift(2); ab1 = ab.shift(1); rng1 = rng.shift(1)
    f[f"{tag}_star"] = np.where((b2 < 0) & (ab1 < 0.3 * rng1) & (body > 0) & (c > (o.shift(2) + c.shift(2)) / 2), 1,
                        np.where((b2 > 0) & (ab1 < 0.3 * rng1) & (body < 0) & (c < (o.shift(2) + c.shift(2)) / 2), -1, 0))
    f[f"{tag}_three"] = np.where((body > 0) & (pb > 0) & (b2 > 0) & (c > pc) & (pc > c.shift(2)), 1,
                         np.where((body < 0) & (pb < 0) & (b2 < 0) & (c < pc) & (pc < c.shift(2)), -1, 0))
    sgn = np.sign(body).fillna(0); grp = (sgn != sgn.shift()).cumsum()
    f[f"{tag}_streak"] = (sgn.groupby(grp).cumcount() + 1).clip(upper=8) * sgn
    f[f"{tag}_bodypos"] = body / rng
    return pd.DataFrame(f, index=c.index)

def fib(h, l, c, n, atr, tag):
    """Swing z poslednych n sviecok: smer (max po min = rastovy swing), poloha ceny v retracemente,
    vzdialenost k najblizsej Fibonacciho urovni v ATR a ktora uroven to je."""
    hh, ll = h.rolling(n).max(), l.rolling(n).min()
    ih = h.rolling(n).apply(np.argmax, raw=True); il = l.rolling(n).apply(np.argmin, raw=True)
    up = (ih > il).astype(float) * 2 - 1                       # +1: najprv minimum, potom maximum
    rng = (hh - ll).replace(0, np.nan)
    # retracement od konca swingu: pre rastovy swing 0 = maximum, 1 = minimum
    ret = np.where(up > 0, (hh - c) / rng, (c - ll) / rng)
    lv_price_up = hh.values[:, None] - FIB[None, :] * rng.values[:, None]
    lv_price_dn = ll.values[:, None] + FIB[None, :] * rng.values[:, None]
    lvp = np.where((up.values > 0)[:, None], lv_price_up, lv_price_dn)
    d = (c.values[:, None] - lvp) / atr.values[:, None]
    k = np.nanargmin(np.where(np.isnan(d), np.inf, np.abs(d)), axis=1)
    f = {f"{tag}_dir": up.values, f"{tag}_ret": ret, f"{tag}_near": FIB[k],
         f"{tag}_dist": d[np.arange(len(d)), k], f"{tag}_size": rng.values / atr.values,
         f"{tag}_age": np.minimum(ih, il).values / n}
    return pd.DataFrame(f, index=c.index)

def resample_closed(df, rule, sec, base_sec=900):
    """Sviecky vyssieho TF zarovnane na M15: hodnota na M15 sviecke t = posledna UZAVRETA sviecka TF k casu t+15min."""
    R = df.resample(rule, label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    R.index = R.index + pd.Timedelta(seconds=sec)              # cas uzavretia
    return R

def make(df, A):
    o, h, l, c = df.open, df.high, df.low, df.close
    parts = [candles(o, h, l, c, "m15")]
    for n in (48, 96, 288):
        parts.append(fib(h, l, c, n, A, f"fib{n}"))
    for n in (20, 96):
        hh, ll = h.shift(1).rolling(n).max(), l.shift(1).rolling(n).min()
        parts.append(pd.DataFrame({f"brk{n}": np.where(c > hh, 1, np.where(c < ll, -1, 0)), f"rpos{n}": (c - ll) / (hh - ll)}, index=df.index))
    parts.append(pd.DataFrame({"round": (c - (c * 2).round() / 2) / A, "squeeze": (h.rolling(8).max() - l.rolling(8).min()) / A}, index=df.index))
    dec = df.index + pd.Timedelta(minutes=15)                  # cas rozhodnutia (uzavretie M15 sviecky)
    for rule, sec, tag, fibn in (("1h", 3600, "h1", 48), ("4h", 14400, "h4", 30), ("1D", 86400, "d1", 20)):
        R = resample_closed(df, rule, sec)
        Ra = (R.high - R.low).rolling(14).mean()
        F = pd.concat([candles(R.open, R.high, R.low, R.close, tag), fib(R.high, R.low, R.close, fibn, Ra, f"{tag}fib")], axis=1)
        F = F.reindex(F.index.union(dec)).ffill().reindex(dec)  # posledna uzavreta sviecka TF
        F.index = df.index
        parts.append(F)
    X = pd.concat(parts, axis=1).replace([np.inf, -np.inf], np.nan).astype("float32")
    return X
