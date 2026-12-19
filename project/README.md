# Classifying battery degradation state from early-discharge voltage (Oxford Battery Degradation Dataset 1)

COEN 480 Machine Learning course project. Question: *from only the first 100 mAh of a 1C discharge, can a classifier
tell whether a cell it has never seen is healthy (>=90 % retained capacity), aged (80-90 %) or end-of-life (<80 %)?*

## Requirements
Python 3.12 and the packages in `requirements.txt` (numpy, scipy, pandas, scikit-learn, xgboost, matplotlib, python-docx).
No MATLAB toolbox is needed; the `.mat` file is read with `scipy.io.loadmat`.

```
python -m venv .venv && .venv/Scripts/activate      # Windows; use .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
```

## Data location
Put `Oxford_Battery_Degradation_Dataset_1.mat` (the 262 MB file from MyGUST) in the folder **above** this one, or set
`BATTERY_MAT` to its full path:
```
set BATTERY_MAT=C:\path\to\Oxford_Battery_Degradation_Dataset_1.mat      (Windows)
export BATTERY_MAT=/path/to/Oxford_Battery_Degradation_Dataset_1.mat     (Linux/macOS)
```

## Run
```
cd src
python run_all.py          # ~15 min; runs the five steps below in order
```
| Step | Script | Output |
|---|---|---|
| 1 | `extract_features.py` | `data/features.csv` (519 rows: one per cell x characterisation test) |
| 2 | `run_experiments.py` | `results/*.csv, *.json` (split, test metrics, leave-one-cell-out, ablation, importance) |
| 3 | `make_figures.py` | `results/figures/fig1..fig5*.png` (every figure in the paper) |
| 4 | `build_paper.py` | `paper/COEN480_paper.docx` (reads the numbers from `results/`) |
| 5 | `build_poster.py` | `poster/COEN480_poster_A1.pdf` (A1 portrait, vector; charts redrawn from `results/`) |

## Reproducibility
* Global seed `SEED = 42` (`src/common.py`) is used for the split choice and every stochastic model.
* The split is stored in `results/split.json`: train cells 2, 5, 6, 7, 8; test cells 1, 3, 4. Every classifier uses it.
* Hyper-parameters are tuned only on the training cells with leave-one-cell-out grouped CV (scoring: macro-F1);
  the test cells are scored once. Scaling is inside each pipeline, so it is fit on training data only.
* `results/run_log.txt` is the console output of the run that produced the reported numbers.

## Files
* `src/common.py` constants (window, class thresholds, seed) | `src/models.py` the eight classifiers and tuning grids
* Classifiers: k-NN, logistic regression, decision tree, SVM-RBF (taught in class - edit `models.py` if your course differs);
  random forest, XGBoost, Gaussian-process classifier, Frank-Hall ordinal logistic (from the literature).

Before printing, put your names in `AUTHORS` at the top of `src/build_poster.py` and in the title block of `src/build_paper.py`, then rerun those two scripts.
