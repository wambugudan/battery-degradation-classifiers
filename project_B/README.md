# Early warning of cell end of life (Version B)

**Question.** From the first 5 minutes of a 1C discharge, plus the change since the cell's previous test, will a
lithium-ion cell fall below 80 % of its initial capacity within the next 1,500 drive cycles?
Data: Oxford Battery Degradation Dataset 1 (8 cells). Binary classification, tested on held-out cells.

## Setup
Python 3.12, then `pip install -r requirements.txt`.

Data: place `Oxford_Battery_Degradation_Dataset_1.mat` in the folder above this one, or set the
environment variable `BATTERY_MAT` to its path.

## Run everything
```
cd src
python pipeline.py
```

| Script | Does | Writes |
|---|---|---|
| `prepare.py` | reads the .mat file, builds inputs and labels, removes outliers, post-EoL and censored rows | `data/all_tests.csv`, `data/model_table.csv`, `results/preprocessing_log.csv` |
| `evaluate.py` | held-out split, tuning, test, all-pairs stress test, input ablation, permutation importance | `results/*.csv`, `results/*.json` |
| `plots.py` | paper figures | `results/figures/b1..b4*.png` |
| `write_paper.py` | the paper, with every number read from `results/` | `paper/COEN480_paper_versionB.docx` |
| `make_poster.py` | A1 landscape poster, charts redrawn from `results/` | `poster/COEN480_poster_versionB_A1_landscape.pdf` |

## Reproducibility
* Seed `SEED = 2026` in `src/config.py` for the split and every model.
* Split saved in `results/split.json`: test cells 4 and 8; training cells 1, 2, 3, 5, 6, 7.
* Tuning: grid search, leave-one-cell-out CV on the training cells, scored by MCC. Scaling sits inside the pipeline.
* The model to recommend is fixed before testing: best training-CV MCC (`results/choice.json`).

Put your names in `src/write_paper.py` (title block) and `NAMES` in `src/make_poster.py`, then rerun those two scripts.
