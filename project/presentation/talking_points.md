# Talking points: poster presentation and individual video

All numbers below come from `results/` (seed 42). If you rerun the code and anything changes, update them here.
Treat these as notes to speak from, not a script to read out. Put them in your own words.

---

## Part A. Group oral presentation at the poster (about 5 minutes)

Split into four turns of roughly 75 seconds. Point at the numbered poster panel as you speak.
If your group has three people, merge turns 3 and 4.

### Turn 1: question and data (panels 1, 2, 3)
- To find out how much capacity a battery has left, you normally discharge it fully, which takes about an hour at 1C.
  We wanted to know if the first 100 mAh, about eight minutes, is enough.
- Our question: can a classifier place a cell it has **never seen** into healthy (90% or more of its first capacity),
  aged (80 to 90%) or end-of-life (below 80%)?
- Data: Oxford Battery Degradation Dataset 1, eight 740 mAh pouch cells aged at 40 °C on an urban drive cycle.
  One observation is one 1C discharge test of one cell, 519 in all: 177 healthy, 244 aged, 98 end-of-life.
- Panel 2: cells fade at different speeds, and cells 4, 5 and 6 were stopped near 5,000 cycles, so most end-of-life
  points come from cells 1, 2, 3 and 8.
- Panel 3: our 12 inputs come only from the first 100 mAh. The curves already separate by colour in that window.
  The full capacity is used only to make the label, never as an input.

### Turn 2: method (panel 4)
- The key choice was splitting by cell. Neighbouring tests of one cell look almost identical, so a random split
  would let the model memorise the cell. Each cell is wholly in training or wholly in testing.
- A seeded draw picked cells 1, 3 and 4 for testing. We tuned every model with leave-one-cell-out
  cross-validation on the five training cells, and scored the test cells once.
- Eight classifiers: four from class (k-NN, logistic regression, decision tree, SVM) and four from the literature.
  Random forest copes with our correlated voltage inputs. XGBoost is strong on small tables.
  A Gaussian process suits a smooth fade with few samples. The Frank–Hall ordinal model uses the fact that the classes are ordered.
- Main metric: macro-F1, so the smaller end-of-life class counts as much as the others.

### Turn 3: results (panels 5, 6)
- Every model beats the majority-class baseline by a wide margin: 0.21 macro-F1 for the baseline,
  0.77 to 0.90 for the models on the three test cells.
- On the test cells alone the decision tree and Gaussian process looked best. But when we rotated every cell
  through as the test cell, all eight models landed between 0.89 and 0.91. The gap is about ten observations
  out of 519, so we do not claim a winner.
- Panel 6, what helped: voltage alone gives 0.91; temperature alone gives 0.53. The single most useful input
  is the voltage drop in the first 10 mAh. Cycle count alone gives only 0.82, so the voltage tells you more
  about health than the cell's age does.

### Turn 4: the error, recommendation and limits (panels 7, 8, footer)
- Panel 7: the random forest called 21 of 47 end-of-life test points "aged". That is the costly mistake,
  because a cell that should be retired stays in service.
- Almost all errors sit near a boundary: 39 of 43 leave-one-cell-out errors are within 2 percentage points of 80% or 90%.
- We recommend the random forest: 0.91 macro-F1 leave-one-cell-out and 0.86 on the unseen test cells, with the best
  worst-cell accuracy of all eight models (0.81). XGBoost scored the same; we chose on stability.
- Use it to flag cells for a proper capacity test, not to retire them automatically.
- Limits: one cell type, one temperature, one drive cycle, and the test always starts from full charge.

### Questions you may get, with short answers
- **Why not include cycle number as an input?** In service you may not know a cell's history, and with it the model
  learns age, not condition. We show it as a reference: 0.82 against 0.91 for voltage.
- **Why macro-F1 and not accuracy?** End-of-life is the smallest class (98 of 519) and the most important. Accuracy
  would let a model ignore it.
- **Why does the test score differ from the leave-one-cell-out score?** Three cells is a small test. Cell-to-cell
  variation (random forest accuracy ranged from 0.81 to 0.99 by cell) is as large as the differences between models.
- **Isn't choosing the model after leave-one-cell-out a form of peeking?** Partly, yes, and the paper says so.
  That is why we quote the 0.86 test score as the cleaner estimate.
- **Why did the ordinal model not reduce class-skipping errors?** Almost no model made them. Only the SVM skipped
  a class (4 of 519), so there was little for the ordinal model to fix.
- **How would you fix the missed end-of-life cases?** Lower the probability needed to predict end-of-life, trading
  some false alarms for higher recall, and test on cells from another dataset.

---

## Part B. Individual video and code walkthrough (3 to 5 minutes)

Each of you records your own video. Show your own code at a readable size (zoom the editor to at least 16 pt).
The brief wants: the question and main finding, what **you** contributed, your code (inputs, what it does,
what it produces), and a real output and how it shaped the group's conclusion.

### Suggested timing
| Time | Content |
|---|---|
| 0:00–0:40 | Question and main finding |
| 0:40–1:10 | What I personally did |
| 1:10–3:30 | Code walkthrough: inputs, what it does, outputs (run it live if you can) |
| 3:30–4:30 | One real output and how it informed the conclusion |
| 4:30–5:00 | One limitation, close |

### 0:00–0:40 Opening (the same idea for everyone, in your own words)
- "Our group asked whether eight minutes of discharge data can tell a healthy battery cell from a worn one,
  on cells the model has never seen. All eight classifiers we tried scored about 0.9 macro-F1. We recommend a random forest,
  but it misses some end-of-life cells, so it should flag cells for testing rather than retire them."

### 0:40–1:10 Your contribution
Say plainly which part was yours, for example: "I wrote the feature extraction," or "I implemented and tuned the
literature classifiers." Be honest and specific. The marker compares this against the code you show.

### 1:10–3:30 Code walkthrough: pick the section that is yours

**Option 1: data loading and features** (`src/extract_features.py`)
- Inputs: the 262 MB `.mat` file. Show `load_cells` (line 11) and the nested structure Cell, then cycle, then `C1dc`, then t, v, q, T.
- What it does: line 25 turns the negative charge into "charge removed". Point out the time-unit issue: `t` is stored
  in days, not seconds as the Readme says. Then show the features sampled at fixed charge points and the voltage drop
  at line 33. Show the label at line 47, built from full capacity, which is never an input.
- Output: run it and show the printed class counts per cell and `data/features.csv` (519 rows).

**Option 2: the split and evaluation** (`src/run_experiments.py`)
- Inputs: `features.csv`.
- What it does: `choose_split` (line 25) tries every 3-cell test set, keeps those where every class appears,
  and picks one with seed 42. `tune` (line 44) runs grid search with `LeaveOneGroupOut` so tuning never mixes cells.
  Section 3 (line 73) is the nested leave-one-cell-out check.
- Output: `results/split.json` and `results/main_results.csv`. Explain why splitting by cell matters.

**Option 3: the classifiers** (`src/models.py`)
- Inputs: the scaled feature matrix.
- What it does: the `MODELS` dictionary (line 48) holds each model and its tuning grid. Scaling sits inside a pipeline
  so it is fitted on training data only. If you wrote it, walk through `FrankHallOrdinal` (line 17): two binary
  models for "worse than healthy" and "worse than aged", combined into three class probabilities.
- Output: the comparison bar chart (`results/figures/fig3_model_comparison.png`).

**Option 4: figures, paper and poster** (`src/make_figures.py`, `src/build_poster.py`)
- Inputs: the CSV and JSON files in `results/`.
- What it does: every chart is drawn from saved results, so rerunning the pipeline regenerates the paper and poster.
- Output: the confusion matrix or the feature ablation chart.

### 3:30–4:30 One output and what it told the group (choose one)
- **Ablation chart** (`fig5_features.png`): voltage alone matched all 12 inputs and temperature alone was weak.
  That told us the signal is in the early voltage, especially the first 10 mAh.
- **Model comparison** (`fig3_model_comparison.png`): the fixed-split ranking changed under leave-one-cell-out.
  That is why we chose on stability rather than on the single best test number.
- **Confusion matrix** (poster panel 7): 21 of 47 end-of-life points were called aged. That is why the
  recommendation says "flag for testing", not "retire".

### 4:30–5:00 Close
- One limitation in one sentence (eight cells of one type at one temperature), then thank the viewer.

### Before recording
- Run `python run_all.py` once so every output you show is fresh.
- Keep the code you show to the part you wrote; the marker cares about your own contribution.
- Rehearse once with a timer; 3 to 5 minutes is strict.
