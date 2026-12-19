"""The eight classifiers of Version B and their search spaces."""
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from lightgbm import LGBMClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
from config import SEED

def scaled(m): return make_pipeline(StandardScaler(), m)

CLASSIFIERS = [
    # name, family, estimator, grid   (family: "course" = taught in COEN 480, "paper" = from the literature)
    ("Naive Bayes", "course", scaled(GaussianNB()), {"gaussiannb__var_smoothing": [1e-9, 1e-6, 1e-3]}),
    ("k-NN", "course", scaled(KNeighborsClassifier()), {"kneighborsclassifier__n_neighbors": [5, 11, 21], "kneighborsclassifier__weights": ["uniform", "distance"]}),
    ("Decision tree", "course", DecisionTreeClassifier(class_weight="balanced", random_state=SEED), {"max_depth": [2, 3, 5], "min_samples_leaf": [5, 15]}),
    ("MLP", "course", scaled(MLPClassifier(max_iter=3000, early_stopping=False, random_state=SEED)),
     {"mlpclassifier__hidden_layer_sizes": [(16,), (32, 16)], "mlpclassifier__alpha": [1e-3, 1e-1, 1.0]}),
    ("Elastic-net logistic", "paper", scaled(LogisticRegression(solver="saga", class_weight="balanced", max_iter=20000, random_state=SEED)),
     {"logisticregression__C": [0.05, 0.5, 5], "logisticregression__l1_ratio": [0.2, 0.5, 0.8]}),
    ("Extra-Trees", "paper", ExtraTreesClassifier(n_estimators=400, class_weight="balanced", random_state=SEED, n_jobs=1),
     {"min_samples_leaf": [2, 6, 12], "max_features": ["sqrt", 0.6]}),
    ("LightGBM", "paper", LGBMClassifier(n_estimators=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, is_unbalance=True, random_state=SEED, verbose=-1, n_jobs=1),
     {"num_leaves": [4, 8, 16], "learning_rate": [0.03, 0.1], "min_child_samples": [10, 25]}),
    ("Balanced random forest", "paper", BalancedRandomForestClassifier(n_estimators=400, sampling_strategy="all", replacement=True, bootstrap=False, random_state=SEED, n_jobs=1),
     {"min_samples_leaf": [1, 5, 10], "max_features": ["sqrt", 0.6]}),
]
