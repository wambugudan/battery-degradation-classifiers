# Talking points: poster presentation and individual videos (group of two)

All numbers below come from `results/` (seed 42). If you rerun the code and anything changes, update them here.
Treat these as notes to speak from, not a script to read out. Put them in your own words.

Group of two means the brief asks for **four classifiers**: two from class (logistic regression, decision tree) and two from the
literature (random forest, Gaussian-process classifier). Be ready to say why you picked these four.

---

## Part A. Group oral presentation at the poster (about 5 minutes)

Two turns of about two and a half minutes. Student 1 covers the left half of the poster, Student 2 the right half.
Point at the numbered panel as you speak.

### Student 1: question, data, method (panels 1 to 4)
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
- Panel 4: the key choice was splitting by cell. Neighbouring tests of one cell look almost identical, so a random split
  would let the model memorise the cell. Cells 1, 3 and 4 were held out; we tuned on the other five and scored the test cells once.
- Four classifiers because our group has two people. From class: logistic regression as a linear baseline and a decision
  tree for non-linear thresholds. From the literature: a random forest (many trees against one, and it copes with correlated
  voltage inputs) and a Gaussian-process classifier (smooth fade, few samples).
- Main metric: macro-F1, so the smaller end-of-life class counts as much as the others.

### Student 2: results, error, recommendation (panels 5 to 8 and the limitations)
- Every model beats the majority-class baseline by a wide margin: 0.21 macro-F1 for the baseline,
  0.77 to 0.90 for the models on the three test cells.
- On the test cells alone the decision tree and Gaussian process looked best. But when we rotated every cell
  through as the test cell, all four models landed between 0.90 and 0.91. The gap is about ten observations
  out of 519, so we do not claim a winner. The random forest did beat the single tree it is built from, but only just (0.91 against 0.90).
- Panel 6, what helped: voltage alone gives 0.91; temperature alone gives 0.53. The most useful input is the voltage drop
  in the first 10 mAh. Cycle count alone gives only 0.82, so the voltage tells you more about health than the cell's age does.
- Panel 7: the random forest called 21 of 47 end-of-life test points "aged". That is the costly mistake, because a cell
  that should be retired stays in service. Almost all errors sit near a boundary: 39 of 43 leave-one-cell-out errors are
  within 2 percentage points of 80% or 90%.
- We recommend the random forest: 0.91 macro-F1 leave-one-cell-out and 0.86 on the unseen test cells, with the best
  worst-cell accuracy of the four models (0.81). The Gaussian process was a close second; we chose on stability.
- Use it to flag cells for a proper capacity test, not to retire them automatically.
- Limits: one cell type, one temperature, one drive cycle, and the test always starts from full charge.

### Questions you may get, with short answers
- **Why only four classifiers?** The brief asks for twice the group size, half from class and half from the literature. We are two.
- **Why these four?** A linear model, a single tree, its ensemble, and a kernel method cover the main ways of fitting this
  curve, and the tree against the forest shows what averaging adds.
- **Why not include cycle number as an input?** In service you may not know a cell's history, and with it the model
  learns age, not condition. We show it as a reference: 0.82 against 0.91 for voltage.
- **Why macro-F1 and not accuracy?** End-of-life is the smallest class (98 of 519) and the most important. Accuracy
  would let a model ignore it.
- **Why does the test score differ from the leave-one-cell-out score?** Three cells is a small test. Cell-to-cell
  variation (random forest accuracy ranged from 0.81 to 0.99 by cell) is as large as the differences between models.
- **Isn't choosing the model after leave-one-cell-out a form of peeking?** Partly, yes, and the paper says so.
  That is why we quote the 0.86 test score as the cleaner estimate.
- **How would you fix the missed end-of-life cases?** Lower the probability needed to predict end-of-life, trading
  some false alarms for higher recall, and test on cells from another dataset.

---

## Part B. Individual video and code walkthrough (3 to 5 minutes each)

Each of you records your own video. Show your own code at a readable size (zoom the editor to at least 16 pt).
The brief wants: the question and main finding, what **you** contributed, your code (inputs, what it does,
what it produces), and a real output and how it shaped the group's conclusion.

**Split the code so your videos do not overlap.** A natural split for two people:

| | Student 1 | Student 2 |
|---|---|---|
| Code | `extract_features.py` (data and features) and `run_experiments.py` (split, tuning, leave-one-cell-out) | `models.py` (the four classifiers), `make_figures.py`, `build_paper.py`, `build_poster.py` |
| Output to show | class counts and `features.csv`; `split.json` and `main_results.csv` | the model comparison chart or the confusion matrix |

Agree who wrote what before you record, and say it honestly. The marker compares your claim with the code you show.

### Suggested timing (each video)
| Time | Content |
|---|---|
| 0:00–0:40 | Question and main finding |
| 0:40–1:10 | What I personally did |
| 1:10–3:30 | Code walkthrough: inputs, what it does, outputs (run it live if you can) |
| 3:30–4:30 | One real output and how it informed the conclusion |
| 4:30–5:00 | One limitation, close |

### 0:00–0:40 Opening (same idea for both, in your own words)
- "Our group asked whether eight minutes of discharge data can tell a healthy battery cell from a worn one,
  on cells the model has never seen. All four classifiers we tried scored about 0.9 macro-F1. We recommend a random forest,
  but it misses some end-of-life cells, so it should flag cells for testing rather than retire them."

### 0:40–1:10 Your contribution
Say plainly which part was yours, for example: "I wrote the feature extraction and the evaluation," or "I implemented
and tuned the four classifiers and made the figures." Be honest and specific.

### 1:10–3:30 Code walkthrough: Student 1 option (data and evaluation)

**`src/extract_features.py`**
- Input: the 262 MB `.mat` file. Show `load_cells` (line 11) and the nested structure Cell, then cycle, then `C1dc`, then t, v, q, T.
- What it does: line 25 turns the negative charge into "charge removed". Point out the time-unit issue: `t` is stored
  in days, not seconds as the Readme says. Then show the features sampled at fixed charge points and the voltage drop
  at line 33. Show the label at line 47, built from full capacity, which is never an input.
- Output: run it and show the printed class counts per cell and `data/features.csv` (519 rows).

**`src/run_experiments.py`**
- Input: `features.csv`.
- What it does: `choose_split` (line 25) tries every 3-cell test set, keeps those where every class appears,
  and picks one with seed 42. `tune` (line 44) runs grid search with `LeaveOneGroupOut` so tuning never mixes cells.
  Section 3 (line 73) is the nested leave-one-cell-out check.
- Output: `results/split.json` and `results/main_results.csv`. Explain why splitting by cell matters.

### 1:10–3:30 Code walkthrough: Student 2 option (models, figures, write-up)

**`src/models.py`**
- Input: the scaled feature matrix.
- What it does: `ALL_MODELS` (line 48) holds each model and its tuning grid; `KEEP` (line 66) selects the four we report
  and an assertion checks it is twice the group size, half from class. Scaling sits inside a pipeline, so it is fitted on
  training data only. Explain the two class models and the two literature models.
- Output: the comparison bar chart (`results/figures/fig3_model_comparison.png`).

**`src/make_figures.py`, `src/build_paper.py`, `src/build_poster.py`**
- Input: the CSV and JSON files in `results/`.
- What it does: every chart and every number in the paper and poster is read from saved results, so rerunning
  `run_all.py` regenerates them.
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
- Keep the code you show to the part you wrote.
- Rehearse once with a timer; 3 to 5 minutes is strict.
