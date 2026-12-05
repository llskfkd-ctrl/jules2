"""ML modely a vyber indikatorov. Vsetko sa uci iba na treningovom okne."""
import warnings
import numpy as np, lightgbm as lgb
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message="X does not have valid feature names")


def select_features(X, y, k=20, seed=0):
    """1) dolezitost na vnutornej validacii (permutacia + gain) 2) vyhodenie silno korelovanych."""
    n = len(X); cut = int(n * 0.75)
    m = lgb.LGBMClassifier(n_estimators=120, learning_rate=0.02, num_leaves=15,
                           min_child_samples=max(20, min(500, n // 60)), subsample=0.7, subsample_freq=1,
                           colsample_bytree=0.7, reg_lambda=5, random_state=seed, verbose=-1, n_jobs=1)
    m.fit(X.iloc[:cut - 200], y[:cut - 200])
    Xv = X.iloc[cut:].copy(); yv = y[cut:]

    def ll(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return -np.mean(yv * np.log(p) + (1 - yv) * np.log(1 - p))

    base = ll(m.predict_proba(Xv)[:, 1]); rng = np.random.default_rng(seed); imp = []
    for c in X.columns:
        keep = Xv[c].values.copy(); vals = []
        for _ in range(2):
            Xv[c] = rng.permutation(keep); vals.append(ll(m.predict_proba(Xv)[:, 1]) - base)
        Xv[c] = keep; imp.append(np.mean(vals))
    gain = m.booster_.feature_importance("gain")
    import pandas as pd
    score = pd.Series(imp, index=X.columns).rank() + pd.Series(gain, index=X.columns).rank()
    corr = X.iloc[::5].corr().abs(); chosen = []
    for c in score.sort_values(ascending=False, kind="stable").index:
        if all(corr.loc[c, s] < 0.9 for s in chosen):
            chosen.append(c)
        if len(chosen) == k:
            break
    return chosen


class SeedBag:
    """Priemer predikcii rovnakeho modelu s roznymi seedmi. lgbm/forest/mlp su nahodne (subsample, colsample,
    inicializacia) a jeden seed vie zmenit vysledok backtestu viac nez vacsina nastaveni v .env."""

    def __init__(self, models):
        self.models = models

    def fit(self, X, y):
        for m in self.models:
            m.fit(X, y)
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)


def build(name, n, seeds=1, seed=0):
    """seeds = pocet modelov v priemere (SeedBag), seed = posun seedov (0 = povodne pevne seedy)."""
    if seeds > 1 and name != "logit":                  # logit je deterministicky, priemer nema zmysel
        return SeedBag([_build(name, n, seed * 1000 + k * 7919) for k in range(seeds)])
    return _build(name, n, seed * 1000)


def _build(name, n, off=0):
    if name == "logit":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))
    if name == "lgbm":
        return lgb.LGBMClassifier(n_estimators=250, learning_rate=0.01, num_leaves=15,
                                  min_child_samples=max(30, min(1000, n // 30)), subsample=0.7, subsample_freq=1,
                                  colsample_bytree=0.7, reg_lambda=10, random_state=1 + off, verbose=-1, n_jobs=1)
    if name == "forest":
        return ExtraTreesClassifier(n_estimators=200, max_depth=8, min_samples_leaf=max(30, min(300, n // 100)),
                                    max_features=0.4, max_samples=0.5, bootstrap=True, random_state=2 + off, n_jobs=-1)
    if name == "mlp":
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), alpha=0.1, batch_size=512,
                                                             learning_rate_init=5e-4, max_iter=25, random_state=3 + off))
    # dalsie modely (12/2026, research/grid): predvolby bota ich nepouzivaju
    if name == "hgb":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.03, max_leaf_nodes=15,
                                              min_samples_leaf=max(50, min(1000, n // 30)), l2_regularization=10.0,
                                              early_stopping=False, random_state=5 + off)
    if name == "rf":
        return RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=max(30, min(300, n // 100)),
                                      max_features=0.3, max_samples=0.5, bootstrap=True, random_state=6 + off,
                                      n_jobs=1)
    if name == "nb":
        return make_pipeline(StandardScaler(), GaussianNB())
    # dalsie modely (kolo 2, research/grid/PREREG2.md)
    if name == "lda":
        return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    if name == "logit_l1":
        return make_pipeline(StandardScaler(), LogisticRegression(l1_ratio=1.0, C=0.02, solver="liblinear",
                                                                  max_iter=2000))
    # projekcie (kolo 4, research/grid/PREREG9.md): indikatory premietnute do malo hlavnych komponentov (PCA)
    if name == "pca_logit":
        return make_pipeline(StandardScaler(), PCA(8, random_state=7 + off), LogisticRegression(C=0.1, max_iter=2000))
    if name == "knn":           # podobne minule stavy trhu v 10-rozmernom PCA priestore
        return make_pipeline(StandardScaler(), PCA(10, random_state=8 + off),
                             KNeighborsClassifier(n_neighbors=max(50, min(400, n // 100)), n_jobs=1))
    raise ValueError(name)
