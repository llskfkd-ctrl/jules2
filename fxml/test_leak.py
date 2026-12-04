"""Look-ahead test: features of bar t must not change when bars after t are removed or altered.
  python -m fxml.test_leak"""
import sys, time
import numpy as np, pandas as pd
sys.path.insert(0, "research")
import common as C
from fxml.features import make_features


def main():
    df = C.h1_extended()[["open", "high", "low", "close"]]
    df = df[(df.index >= "2015-01-01") & (df.index < "2018-01-01")]
    t0 = time.time(); X = make_features(df); print(X.shape, f"{time.time() - t0:.1f}s")
    rng = np.random.default_rng(0)
    bad = set()
    for cut in rng.integers(2000, len(df) - 10, 12):
        part = df.iloc[:cut + 1].copy()
        # also perturb the future: drop it (truncation) and, separately, scramble it
        Xp = make_features(part)
        fut = df.copy(); fut.iloc[cut + 1:, :] = fut.iloc[cut + 1:, :].values[::-1]
        Xf = make_features(fut)
        for other in (Xp, Xf):
            a = X.iloc[:cut + 1].values; b = other.iloc[:cut + 1].values
            diff = ~((np.abs(a - b) <= 1e-4 * (1 + np.abs(a))) | (np.isnan(a) & np.isnan(b)))
            for j in np.where(diff.any(axis=0))[0]:
                bad.add(X.columns[j])
    print("features with look-ahead:", sorted(bad) or "none")
    print("NaN share (after warm-up 500 bars):", X.iloc[500:].isna().mean().sort_values().tail(5).round(3).to_dict())
    return not bad


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
