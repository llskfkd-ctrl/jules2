import numpy as np
import pytest

models = pytest.importorskip("models")
pytest.importorskip("lightgbm")


def data(n=2000):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 6))
    return X, (X[:, 0] + rng.normal(size=n) > 0).astype(int)


def test_default_build_is_unchanged_and_seed_bag_averages():
    X, y = data()
    one = models.build("lgbm", len(X)).fit(X, y).predict_proba(X)
    again = models.build("lgbm", len(X), 1, 0).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(one, again)
    bag = models.build("lgbm", len(X), 3, 0)
    assert isinstance(bag, models.SeedBag) and len(bag.models) == 3
    p = bag.fit(X, y).predict_proba(X)
    np.testing.assert_allclose(p, np.mean([m.predict_proba(X) for m in bag.models], axis=0))
    np.testing.assert_allclose(p.sum(1), 1)
    shifted = models.build("lgbm", len(X), 1, 1).fit(X, y).predict_proba(X)
    assert not np.allclose(one, shifted)
