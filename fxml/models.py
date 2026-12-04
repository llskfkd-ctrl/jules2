"""Model zoo of the new bot. Every model is a binary classifier with predict_proba; all handle missing values
(median imputation for the sklearn models, native for LightGBM)."""
import warnings
import numpy as np, lightgbm as lgb
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore", category=UserWarning)
MODELS = ("logit", "lgbm", "et", "knn", "mlp")


def build(name, seed=0, n_jobs=2):
    if name == "logit":         # linear, strongly regularised
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=0.01, max_iter=3000))
    if name == "lgbm":          # gradient boosting, shallow and slow
        return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.02, num_leaves=15, min_child_samples=300,
                                  subsample=0.7, subsample_freq=1, colsample_bytree=0.5, reg_lambda=20,
                                  random_state=11 + seed, verbose=-1, n_jobs=n_jobs)
    if name == "et":            # extremely randomised trees
        return make_pipeline(SimpleImputer(strategy="median"),
                             ExtraTreesClassifier(n_estimators=200, min_samples_leaf=200, max_features=0.3,
                                                  max_samples=0.5, bootstrap=True, random_state=12 + seed,
                                                  n_jobs=n_jobs))
    if name == "knn":           # nearest neighbours in a 15-dim PCA space (similar past market states)
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), PCA(15, random_state=13 + seed),
                             KNeighborsClassifier(n_neighbors=300, weights="uniform", n_jobs=n_jobs))
    if name == "mlp":           # small neural network
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-2, batch_size=512,
                                           learning_rate_init=1e-3, max_iter=30, early_stopping=True,
                                           validation_fraction=0.1, n_iter_no_change=5, random_state=14 + seed))
    raise ValueError(name)
