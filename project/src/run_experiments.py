"""Step 2: split by cell, tune with grouped CV on training cells, test once, then robustness checks."""
import itertools, json, time, warnings
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score, confusion_matrix, mean_absolute_error, cohen_kappa_score
from sklearn.inspection import permutation_importance
from common import *
from models import MODELS, sc
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
warnings.filterwarnings("ignore")

df = pd.read_csv(DATA_DIR / "features.csv")

def metrics(y, p):
    return {"macro_f1": f1_score(y, p, average="macro", labels=[0, 1, 2], zero_division=0),
            "accuracy": accuracy_score(y, p), "balanced_acc": balanced_accuracy_score(y, p),
            "ordinal_MAE": mean_absolute_error(y, p),
            "qw_kappa": cohen_kappa_score(y, p, weights="quadratic", labels=[0, 1, 2]),
            "skip_errors": int((np.abs(np.asarray(y) - np.asarray(p)) == 2).sum())}

# ---------- 1. fixed split by cell (seeded, constrained so every class is in train and test) ----------
def choose_split(df, seed=SEED):
    rng = np.random.default_rng(seed)
    cells = sorted(df.cell.unique()); ok = []
    for te in itertools.combinations(cells, N_TEST_CELLS):
        m = df.cell.isin(te)
        ct_te, ct_tr = np.bincount(df.label[m], minlength=3), np.bincount(df.label[~m], minlength=3)
        if ct_te.min() >= 15 and ct_tr.min() >= 30:
            ok.append(te)
    return [int(c) for c in ok[rng.integers(len(ok))]], len(ok)

test_cells, n_valid = choose_split(df)
train_cells = [int(c) for c in sorted(df.cell.unique()) if c not in test_cells]
tr, te = df[df.cell.isin(train_cells)].reset_index(drop=True), df[df.cell.isin(test_cells)].reset_index(drop=True)
split_info = {"seed": SEED, "train_cells": train_cells, "test_cells": test_cells, "n_valid_splits": n_valid,
              "train_counts": np.bincount(tr.label, minlength=3).tolist(), "test_counts": np.bincount(te.label, minlength=3).tolist(),
              "n_train": len(tr), "n_test": len(te)}
print("SPLIT", split_info)
json.dump(split_info, open(RES_DIR / "split.json", "w"), indent=2)

def tune(est, grid, X, y, groups):
    gs = GridSearchCV(est, grid, cv=LeaveOneGroupOut(), scoring="f1_macro", n_jobs=-1, refit=True)
    gs.fit(X, y, groups=groups)
    return gs

# ---------- 2. main experiment: tune on training cells only, evaluate once on test cells ----------
Xtr, ytr, gtr = tr[ALL_FEATS].values, tr.label.values, tr.cell.values
Xte, yte = te[ALL_FEATS].values, te.label.values
main, preds, best_models = [], {}, {}
dummy = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
main.append({"model": "Majority class (baseline)", "group": "baseline", "cv_macro_f1": np.nan, "best_params": "", **metrics(yte, dummy.predict(Xte))})
for name, (est, grid, grp) in MODELS.items():
    t0 = time.time(); gs = tune(est, grid, Xtr, ytr, gtr)
    p = gs.predict(Xte); preds[name] = p; best_models[name] = gs.best_estimator_
    row = {"model": name, "group": grp, "cv_macro_f1": gs.best_score_, "best_params": str(gs.best_params_), **metrics(yte, p)}
    main.append(row); print(f"{name:22s} cvF1={gs.best_score_:.3f}  testF1={row['macro_f1']:.3f} acc={row['accuracy']:.3f}  ({time.time()-t0:.0f}s)")
main = pd.DataFrame(main); main.to_csv(RES_DIR / "main_results.csv", index=False)
pd.DataFrame({"cell": te.cell, "cycle": te.cycle, "soh": te.soh, "true": yte, **{k: v for k, v in preds.items()}}).to_csv(RES_DIR / "test_predictions.csv", index=False)
cms = {k: confusion_matrix(yte, v, labels=[0, 1, 2]).tolist() for k, v in preds.items()}
json.dump(cms, open(RES_DIR / "confusion_matrices.json", "w"))

# per-cell test score of each model (shows cell-to-cell variability)
pc = []
for name, p in preds.items():
    for c in test_cells:
        m = (te.cell == c).values
        pc.append({"model": name, "cell": c, "accuracy": accuracy_score(yte[m], p[m]), "n": int(m.sum())})
pd.DataFrame(pc).to_csv(RES_DIR / "per_cell_test_accuracy.csv", index=False)

# ---------- 3. robustness: nested leave-one-cell-out over all 8 cells ----------
loco, loco_pred = [], {k: np.full(len(df), -1) for k in MODELS}
for c in sorted(df.cell.unique()):
    a, b = df[df.cell != c], df[df.cell == c]
    for name, (est, grid, grp) in MODELS.items():
        gs = tune(est, grid, a[ALL_FEATS].values, a.label.values, a.cell.values)
        p = gs.predict(b[ALL_FEATS].values); loco_pred[name][(df.cell == c).values] = p
        loco.append({"model": name, "held_out_cell": c, **metrics(b.label.values, p)})
    print("LOCO cell", c, "done")
loco = pd.DataFrame(loco); loco.to_csv(RES_DIR / "loco_per_cell.csv", index=False)
agg = []
for name in MODELS:
    pooled = metrics(df.label.values, loco_pred[name]); l = loco[loco.model == name]
    agg.append({"model": name, "group": MODELS[name][2], "pooled_macro_f1": pooled["macro_f1"], "pooled_accuracy": pooled["accuracy"],
                "pooled_ordinal_MAE": pooled["ordinal_MAE"], "pooled_skip_errors": pooled["skip_errors"],
                "mean_cell_acc": l.accuracy.mean(), "sd_cell_acc": l.accuracy.std(), "min_cell_acc": l.accuracy.min()})
pd.DataFrame(agg).to_csv(RES_DIR / "loco_summary.csv", index=False)
pd.DataFrame(loco_pred).assign(cell=df.cell, cycle=df.cycle, true=df.label).to_csv(RES_DIR / "loco_predictions.csv", index=False)
print(pd.DataFrame(agg).round(3).to_string())

# ---------- 4. which measurements helped? feature-group ablation (LOCO, fixed fast models) ----------
groups = {"All features": ALL_FEATS, "Voltage curve only": VOLT_FEATS, "Voltage + shape (no T)": VOLT_FEATS + SHAPE_FEATS,
          "Temperature only": TEMP_FEATS, "Shape only (dV, slope)": SHAPE_FEATS, "Drop voltage curve (shape+T)": SHAPE_FEATS + TEMP_FEATS}
fast = {"Logistic regression": sc(LogisticRegression(C=10, max_iter=5000, random_state=SEED)),
        "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1)}
ab = []
for gname, feats in groups.items():
    for mname, m in fast.items():
        P = np.zeros(len(df), int)
        for c in sorted(df.cell.unique()):
            a, b = df.cell != c, df.cell == c
            P[b.values] = clone(m).fit(df.loc[a, feats].values, df.label[a]).predict(df.loc[b, feats].values)
        ab.append({"feature_set": gname, "model": mname, **{k: v for k, v in metrics(df.label.values, P).items() if k in ("macro_f1", "accuracy", "ordinal_MAE")}})
# reference only: cycle count alone (a shortcut, NOT used as an input in the main study)
for mname, m in fast.items():
    P = np.zeros(len(df), int)
    for c in sorted(df.cell.unique()):
        a, b = df.cell != c, df.cell == c
        P[b.values] = clone(m).fit(df.loc[a, ["cycle"]].values, df.label[a]).predict(df.loc[b, ["cycle"]].values)
    ab.append({"feature_set": "Cycle number only (reference)", "model": mname, **{k: v for k, v in metrics(df.label.values, P).items() if k in ("macro_f1", "accuracy", "ordinal_MAE")}})
ab = pd.DataFrame(ab); ab.to_csv(RES_DIR / "ablation.csv", index=False); print(ab.round(3).to_string())

# permutation importance of the best (by CV) model on the held-out test cells
best = RECOMMENDED
pi = permutation_importance(best_models[best], Xte, yte, scoring="f1_macro", n_repeats=30, random_state=SEED)
pd.DataFrame({"feature": ALL_FEATS, "importance": pi.importances_mean, "sd": pi.importances_std}).sort_values("importance", ascending=False)\
  .to_csv(RES_DIR / "permutation_importance.csv", index=False)
json.dump({"model": best}, open(RES_DIR / "perm_model.json", "w"))
print("DONE. permutation importance model:", best)
