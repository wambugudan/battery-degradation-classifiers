"""Classifier definitions. IN_CLASS: assumed taught in class. LITERATURE: from the research literature."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, Matern, ConstantKernel as CK
from xgboost import XGBClassifier
from common import SEED, GROUP_SIZE


class FrankHallOrdinal(BaseEstimator, ClassifierMixin):
    """Ordinal classifier of Frank & Hall (2001): K-1 binary models for P(y > k), combined into class probabilities."""
    def __init__(self, C=1.0, seed=SEED):
        self.C, self.seed = C, seed

    def fit(self, X, y):
        self.classes_ = np.sort(np.unique(y))
        self.models_ = []
        for k in self.classes_[:-1]:
            m = LogisticRegression(C=self.C, max_iter=2000, random_state=self.seed)
            self.models_.append(m.fit(X, (y > k).astype(int)))
        return self

    def predict_proba(self, X):
        gt = np.column_stack([m.predict_proba(X)[:, 1] for m in self.models_])   # P(y>k)
        gt = np.minimum.accumulate(gt, axis=1)                                     # enforce monotonic
        P = np.empty((len(X), len(self.classes_)))
        P[:, 0] = 1 - gt[:, 0]
        for j in range(1, len(self.classes_) - 1):
            P[:, j] = gt[:, j - 1] - gt[:, j]
        P[:, -1] = gt[:, -1]
        return np.clip(P, 0, 1) / np.clip(P, 0, 1).sum(1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


def sc(est):
    return Pipeline([("scale", StandardScaler()), ("clf", est)])

# name -> (estimator, param grid, group)
ALL_MODELS = {
    # ---- taught in class (assumption: edit if your course covered a different set) ----
    "k-NN": (sc(KNeighborsClassifier()), {"clf__n_neighbors": [3, 5, 9, 15], "clf__weights": ["uniform", "distance"]}, "class"),
    "Logistic regression": (sc(LogisticRegression(max_iter=5000, random_state=SEED)), {"clf__C": [0.01, 0.1, 1, 10, 100]}, "class"),
    "Decision tree": (DecisionTreeClassifier(random_state=SEED), {"max_depth": [2, 3, 4, 6, None], "min_samples_leaf": [1, 5, 10]}, "class"),
    "SVM (RBF)": (sc(SVC(kernel="rbf", random_state=SEED)), {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.01, 0.1]}, "class"),
    # ---- from the research literature ----
    "Random forest": (RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1), {"max_depth": [3, 6, None], "min_samples_leaf": [1, 3, 8], "max_features": ["sqrt", 0.5]}, "lit"),
    "XGBoost": (XGBClassifier(n_estimators=150, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=1, verbosity=0),
                {"max_depth": [2, 3, 5], "learning_rate": [0.05, 0.2], "reg_lambda": [1, 10]}, "lit"),
    "Gaussian process": (sc(GaussianProcessClassifier(random_state=SEED)),
                         {"clf__kernel": [CK(1.0) * RBF(3.0), CK(1.0) * Matern(3.0, nu=1.5)]}, "lit"),
    "Ordinal (Frank-Hall)": (sc(FrankHallOrdinal()), {"clf__C": [0.01, 0.1, 1, 10, 100]}, "lit"),
}


# The brief asks for 2 x GROUP_SIZE classifiers, half from class and half from the literature.
# Group of two -> 4 models. The other four above are kept only so a larger group can switch them on.
KEEP = ["Logistic regression", "Decision tree", "Random forest", "Gaussian process"]
assert len(KEEP) == 2 * GROUP_SIZE and sum(ALL_MODELS[k][2] == "class" for k in KEEP) == GROUP_SIZE
MODELS = {k: ALL_MODELS[k] for k in KEEP}
