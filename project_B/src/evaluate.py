"""B2. Split by cell, tune on training cells, score the held-out pair once, then stress-test on every pair of cells."""
import itertools, json, warnings
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut
from sklearn.metrics import (matthews_corrcoef, recall_score, precision_score, balanced_accuracy_score,
                             roc_auc_score, confusion_matrix, make_scorer)
from sklearn.inspection import permutation_importance
from config import *
from classifiers import CLASSIFIERS
warnings.filterwarnings("ignore")

tab = pd.read_csv(DATA / "model_table.csv")
MCC = make_scorer(matthews_corrcoef)

def score(y, pred, prob):
    return {"MCC": matthews_corrcoef(y, pred), "recall_EoL": recall_score(y, pred, zero_division=0),
            "precision_EoL": precision_score(y, pred, zero_division=0), "bal_acc": balanced_accuracy_score(y, pred),
            "ROC_AUC": roc_auc_score(y, prob) if len(set(y)) == 2 else np.nan,
            "missed_EoL": int(((y == 1) & (pred == 0)).sum()), "false_alarms": int(((y == 0) & (pred == 1)).sum())}

# ---- held-out pair: seeded draw among pairs with at least 20 positives in the pair and both classes in each cell
cells = sorted(tab.cell.unique())
pos = tab.groupby("cell").y.sum()
ok = [p for p in itertools.combinations(cells, N_TEST) if all(pos[c] > 0 for c in p) and pos[list(p)].sum() >= 20]
test_cells = [int(c) for c in ok[np.random.default_rng(SEED).integers(len(ok))]]
train = tab[~tab.cell.isin(test_cells)]; test = tab[tab.cell.isin(test_cells)]
split = {"seed": SEED, "test_cells": test_cells, "train_cells": [int(c) for c in cells if c not in test_cells],
         "eligible_pairs": len(ok), "train_rows": len(train), "test_rows": len(test),
         "train_pos": int(train.y.sum()), "test_pos": int(test.y.sum())}
json.dump(split, open(RES / "split.json", "w"), indent=2); print(split)

rows, tuned, test_prob = [], {}, {}
for name, fam, est, grid in CLASSIFIERS:
    gs = GridSearchCV(est, grid, scoring=MCC, cv=LeaveOneGroupOut(), n_jobs=-1)
    gs.fit(train[FEATURES], train.y, groups=train.cell)
    prob = gs.predict_proba(test[FEATURES])[:, 1]; pred = gs.predict(test[FEATURES])
    tuned[name] = gs.best_estimator_; test_prob[name] = prob
    rows.append({"classifier": name, "family": fam, "cv_MCC": gs.best_score_, "params": json.dumps(gs.best_params_, default=str),
                 **score(test.y.values, pred, prob)})
    print(f"{name:24s} cv {gs.best_score_:.3f} | test MCC {rows[-1]['MCC']:.3f} recall {rows[-1]['recall_EoL']:.2f}")
res = pd.DataFrame(rows); res.to_csv(RES / "test_scores.csv", index=False)
pick = res.sort_values("cv_MCC", ascending=False).classifier.iloc[0]       # chosen on training-cell CV only
json.dump({"chosen_by_training_cv": pick}, open(RES / "choice.json", "w"))
out = test[["cell", "cycle", "retained", "to_eol", "y"]].copy()
for k, v in test_prob.items(): out[k] = v
out.to_csv(RES / "test_probabilities.csv", index=False)
json.dump({k: confusion_matrix(test.y, tuned[k].predict(test[FEATURES])).tolist() for k, v in test_prob.items()},
          open(RES / "confusion.json", "w"))

# ---- stress test: every eligible pair of held-out cells, hyper-parameters frozen at the tuned values
pairs = [p for p in itertools.combinations(cells, 2) if tab[tab.cell.isin(p)].y.nunique() == 2]
st = []
for p in pairs:
    a, b = tab[~tab.cell.isin(p)], tab[tab.cell.isin(p)]
    for name, *_ in CLASSIFIERS:
        m = clone(tuned[name]).fit(a[FEATURES], a.y)
        st.append({"pair": f"{p[0]}+{p[1]}", "classifier": name, **score(b.y.values, m.predict(b[FEATURES]), m.predict_proba(b[FEATURES])[:, 1])})
st = pd.DataFrame(st); st.to_csv(RES / "all_pairs.csv", index=False)
summ = st.groupby("classifier").agg(MCC_mean=("MCC", "mean"), MCC_sd=("MCC", "std"), MCC_q10=("MCC", lambda s: s.quantile(.1)),
                                    recall_mean=("recall_EoL", "mean"), AUC_mean=("ROC_AUC", "mean")).reindex([c[0] for c in CLASSIFIERS])
summ.to_csv(RES / "all_pairs_summary.csv"); print(f"\n{len(pairs)} pairs\n", summ.round(3))

# ---- does the trend over time help? (frozen hyper-parameters, every pair)
abl = []
for label, cols in [("State only (this test)", STATE), ("Trend only (change since last test)", TREND), ("State + trend", FEATURES)]:
    for name in ["Elastic-net logistic", "Extra-Trees", pick]:
        if any(r["classifier"] == name and r["inputs"] == label for r in abl): continue
        mm = []
        for p in pairs:
            a, b = tab[~tab.cell.isin(p)], tab[tab.cell.isin(p)]
            m = clone(tuned[name]).fit(a[cols], a.y); mm.append(matthews_corrcoef(b.y, m.predict(b[cols])))
        abl.append({"inputs": label, "classifier": name, "MCC_mean": np.mean(mm), "MCC_sd": np.std(mm)})
abl = pd.DataFrame(abl); abl.to_csv(RES / "input_ablation.csv", index=False); print(abl.round(3))

pi = permutation_importance(tuned[pick], test[FEATURES], test.y, scoring=MCC, n_repeats=40, random_state=SEED)
pd.DataFrame({"feature": FEATURES, "mean": pi.importances_mean, "sd": pi.importances_std}).sort_values("mean", ascending=False)\
  .to_csv(RES / "importance.csv", index=False)
print("chosen by training CV:", pick)
