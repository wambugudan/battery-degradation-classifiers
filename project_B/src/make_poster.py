"""B5. A1 landscape poster (841 x 594 mm) for Version B, vector PDF plus PNG preview."""
import json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse
from config import *
from classifiers import CLASSIFIERS

NAMES = "[Author names, student numbers]"
NAVY, OCHRE, GREY, ROSE, INK, SOFT = "#283a5b", "#d08c2f", "#9b9b9b", "#b5485d", "#1f1f1f", "#f4f1ea"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e3e3e3", "axes.axisbelow": True})
TXT, SM, HD = 27, 22, 40

tab = pd.read_csv(DATA / "model_table.csv"); allt = pd.read_csv(DATA / "all_tests.csv"); log = pd.read_csv(RES / "preprocessing_log.csv")
sp = json.load(open(RES / "split.json")); ts = pd.read_csv(RES / "test_scores.csv").set_index("classifier")
ap = pd.read_csv(RES / "all_pairs_summary.csv").set_index("classifier"); st = pd.read_csv(RES / "all_pairs.csv")
tp = pd.read_csv(RES / "test_probabilities.csv"); ab = pd.read_csv(RES / "input_ablation.csv")
P = json.load(open(RES / "choice.json"))["chosen_by_training_cv"]; fam = {c[0]: c[1] for c in CLASSIFIERS}
fa = tp[(tp.y == 0) & (tp[P] >= .5)]; conf = np.array(json.load(open(RES / "confusion.json"))[P])

W, H = 841 / 25.4, 594 / 25.4
fig = plt.figure(figsize=(W, H)); R = fig.canvas.get_renderer()
fx = lambda x: x / W; fy = lambda y: 1 - y / H
OVER = []

def width_of(s, size, weight="normal"):
    t = fig.text(0, 0, s, size=size, weight=weight); w = t.get_window_extent(R).width / fig.dpi; t.remove(); return w

def block(x, y, w, s, size=TXT, color=INK, weight="normal", after=.3, lh=1.3):
    words, line, lines = s.split(), "", []
    for wd in words:
        trial = f"{line} {wd}".strip()
        if line and width_of(trial, size, weight) > .95 * w: lines.append(line); line = wd
        else: line = trial
    lines.append(line)
    for ln in lines:
        fig.text(fx(x), fy(y), ln, size=size, color=color, weight=weight, va="top"); y += size / 72 * lh
    return y + after

def title(x, y, num, s):
    fig.text(fx(x), fy(y), num, size=HD + 8, weight="bold", color=OCHRE, va="top")
    fig.text(fx(x + 1.45), fy(y + .1), s, size=HD, weight="bold", color=NAVY, va="top")
    return y + 1.25

def ax_at(x, y, w, h): return fig.add_axes([fx(x), fy(y + h), w / W, h / H])

def fits(y, limit, name):
    if y > limit + .05: OVER.append(f"{name}: {y - limit:.2f} in")

M, G = .8, .55
CW = (W - 2 * M - 3 * G) / 4
X = [M + i * (CW + G) for i in range(4)]
BOTTOM = H - .9

# -------- title block
fig.patches.append(FancyBboxPatch((0, fy(3.7)), 1, 3.7 / H, boxstyle="square,pad=0", transform=fig.transFigure, fc=SOFT, ec="none", zorder=-3))
fig.text(fx(M), fy(.55), "Five minutes of discharge, 1,500 cycles of warning", size=76, weight="bold", color=NAVY, va="top")
fig.text(fx(M), fy(1.85), "Predicting which lithium-ion cells will reach end of life soon, tested on cells the models never saw",
         size=34, color=INK, va="top")
fig.text(fx(M), fy(2.75), NAMES, size=28, weight="bold", color=INK, va="top")
fig.text(fx(W - M), fy(2.75), "COEN 480 Machine Learning, Fall 2026", size=26, color=INK, va="top", ha="right")
top = 4.4

# -------- column 1: question and labels
x, w = X[0], CW
y = title(x, top, "01", "The question")
y = block(x, y, w, "A planner needs to know which cells to replace soon, not just how worn they are today.")
y = block(x, y, w, f"From the first {WINDOW_S // 60} minutes of a 1C discharge, plus the change since the last test: will this cell fall below 80% of its first capacity within the next {HORIZON} drive cycles?", weight="bold", color=NAVY)
y = block(x, y, w, "Reliable, long-lived storage keeps solar and wind power affordable (SDG 7).", size=SM, color=GREY, after=.5)
y = title(x, y, "02", "Labels")
cell = allt[allt.cell == 8]; s8 = cell.capacity / cell.capacity.iloc[0] * 100; lab = tab[tab.cell == 8]
ax = ax_at(x + 1.1, y + .1, w - 1.3, 5.6)
ax.plot(cell.cycle / 1000, s8, color=NAVY, lw=3)
ax.scatter(lab.cycle[lab.y == 1] / 1000, lab.retained[lab.y == 1] * 100, color=OCHRE, s=60, zorder=3, label=f"label 1: EoL within {HORIZON}")
ax.scatter(lab.cycle[lab.y == 0] / 1000, lab.retained[lab.y == 0] * 100, color=NAVY, s=14, zorder=3, label="label 0")
ax.axhline(80, color=ROSE, ls="--", lw=2); ax.text(.2, 78.3, "80% = end of life", color=ROSE, size=SM)
ax.set_xlabel("Drive cycles (thousands), cell 8", size=SM); ax.set_ylabel("Capacity (%)", size=SM); ax.tick_params(labelsize=SM - 2)
ax.legend(fontsize=SM - 3, frameon=False, loc="upper right"); ax.set_ylim(76, 101)
y += 6.75
y = block(x, y, w, "Tests already past end of life are dropped: the question no longer applies to them.", size=SM + 1)
fits(y, BOTTOM, "col 1")

# -------- column 2: data and method
x = X[1]
y = title(x, top, "03", "Cleaning the data")
clean_n = len(allt) - int(log.outliers.sum())
first_n = 8
past = int(sum(((g.capacity / g.capacity.iloc[0]) < EOL).sum() for _, g in allt.groupby("cell")) - log.outliers.sum())
steps = [("All 1C discharge tests", len(allt)), ("minus 2 outlier tests", clean_n), (f"minus each cell's first test", clean_n - first_n),
         ("minus tests past end of life", clean_n - first_n - past), ("minus censored rows (cell 5)", len(tab))]
for i, (lbl, n) in enumerate(steps):
    bw = (w - .2) * n / len(allt)
    fig.patches.append(FancyBboxPatch((fx(x), fy(y + .72)), bw / W, .68 / H, boxstyle="round,pad=0,rounding_size=0.002",
                                      transform=fig.transFigure, fc=NAVY if i == len(steps) - 1 else "#c9cfda", ec="none"))
    fig.text(fx(x + .15), fy(y + .38), f"{n}", size=SM + 2, weight="bold", color="white" if i == len(steps) - 1 else NAVY, va="center")
    fig.text(fx(x + 1.25), fy(y + .38), lbl, size=SM, color="white" if i == len(steps) - 1 else INK, va="center")
    y += .9
y = block(x, y + .15, w, f"{int(tab.y.sum())} rows labelled 1, {int((1 - tab.y).sum())} labelled 0. Cell 5's only reading below 80% was an outlier, so its final 1,500 cycles have no known label.", size=SM + 1, after=.45)
y = title(x, y, "04", "Inputs and split")
y = block(x, y, w, "13 inputs: voltage at 10–300 s, mean voltage, 10 s drop, temperature rise, and 3 changes since the previous test.", size=SM + 1)
for c in range(1, 9):
    test = c in sp["test_cells"]; cx = x + (c - 1) * .95
    fig.patches.append(Ellipse((fx(cx + .375), fy(y + .375)), .75 / W, .75 / H, transform=fig.transFigure,
                               fc=OCHRE if test else "white", ec=NAVY, lw=2.5))
    fig.text(fx(cx + .375), fy(y + .375), str(c), size=22, weight="bold", ha="center", va="center", color="white" if test else NAVY)
y += 1.1
y = block(x, y, w, f"Cells {sp['test_cells'][0]} and {sp['test_cells'][1]} held out (seed {sp['seed']}); tuning by leave-one-cell-out CV on the other six. Then every one of the {st.pair.nunique()} cell pairs held out in turn.", size=SM + 1, after=.45)
y = title(x, y, "05", "Classifiers")
y = block(x, y, w, "Course: naive Bayes, k-NN, decision tree, MLP.", size=SM + 1, after=.12)
y = block(x, y, w, "Literature: elastic-net logistic (collinear voltages), Extra-Trees (variance on 300 rows), LightGBM (non-linear effects), balanced random forest (rare positive class).", size=SM + 1, after=.12)
y = block(x, y, w, "Metric: Matthews correlation coefficient (MCC), robust to the 1:3 class ratio.", size=SM + 1)
fits(y, BOTTOM, "col 2")

# -------- column 3: results
x = X[2]
y = title(x, top, "06", "Results")
order = st.groupby("classifier").MCC.mean().sort_values().index
ax = ax_at(x + 3.9, y + .2, w - 4.1, 9.4)
rng = np.random.default_rng(1)
for i, n in enumerate(order):
    v = st[st.classifier == n].MCC.values; c = NAVY if fam[n] == "paper" else GREY
    ax.scatter(v, i + rng.uniform(-.2, .2, len(v)), s=40, color=c, alpha=.55)
    ax.plot([v.mean()] * 2, [i - .32, i + .32], color=c, lw=5)
    ax.scatter(ts.loc[n, "MCC"], i, marker="D", s=140, color=OCHRE, edgecolor="white", zorder=4)
ax.set_yticks(range(len(order))); ax.set_yticklabels(order, size=SM); ax.set_xlim(.3, 1); ax.tick_params(axis="x", labelsize=SM - 2)
ax.set_xlabel("MCC (1 = perfect)", size=SM)
ax.set_ylim(-.6, len(order) - .4)
y += 10.3
y = block(x, y, w, "Dots: one held-out pair each. Bar: mean. Orange marker: main test pair (cells 4 and 8). Dark: literature, grey: course.", size=SM - 2, color=GREY)
y = block(x, y, w, f"The main test pair favoured k-NN ({ts.loc['k-NN','MCC']:.2f}); over all {st.pair.nunique()} pairs it fell to {ap.loc['k-NN','MCC_mean']:.2f}. The elastic net, chosen in advance by training CV, led on average ({ap.loc[P,'MCC_mean']:.2f}).", size=SM + 1)
y = block(x, y, w, f"Recall on the test cells: {conf[1,1]} of {conf[1].sum()} for every model. The models differ only in false alarms.", size=SM + 1, weight="bold", color=NAVY)
abv = lambda i: ab[(ab.inputs.str.startswith(i)) & (ab.classifier == P)].MCC_mean.iloc[0]
y = block(x, y, w, f"State inputs alone: {abv('State only'):.2f}. Adding trend: {abv('State + trend'):.2f}. Trend alone: {abv('Trend only'):.2f}. Temperature added nothing.", size=SM + 1)
fits(y, BOTTOM, "col 3")

# -------- column 4: lead time, failure modes, recommendation
x = X[3]
y = title(x, top, "07", "Warning time")
ax = ax_at(x + 1.2, y + .15, w - 1.4, 5.3)
for k, col, mk in zip(sp["test_cells"], [NAVY, OCHRE], ["o", "s"]):
    g = tp[tp.cell == k]; ax.plot(g.to_eol, g[P], color=col, marker=mk, ms=7, lw=2, label=f"cell {k}")
ax.axvline(HORIZON, color=ROSE, ls="--", lw=2); ax.invert_xaxis(); ax.set_xlim(4500, -100)
ax.set_xlabel("Cycles until the cell actually hit 80%", size=SM); ax.set_ylabel("P(EoL soon)", size=SM); ax.tick_params(labelsize=SM - 2)
ax.legend(fontsize=SM - 2, frameon=False, loc="upper left")
y += 6.5
y = block(x, y, w, f"All {len(fa)} false alarms came {int(fa.to_eol.min())}–{int(fa.to_eol.max())} cycles before end of life: early warnings, not noise.", size=SM + 1)
y = block(x, y, w, "Over all pairs, the slow-fading cell 7 drew most false alarms, and cells 2 and 6, which dropped suddenly, drew most misses. The voltage shows how worn a cell is, not how fast it is fading.", size=SM + 1, after=.45)
y = title(x, y, "08", "Recommendation")
fig.text(fx(x), fy(y), "Elastic-net logistic regression", size=30, weight="bold", color=NAVY, va="top"); y += .7
for v, l in [(f"{ap.loc[P,'MCC_mean']:.2f}", f"mean MCC, {st.pair.nunique()} held-out pairs"), (f"{conf[1,1]}/{conf[1].sum()}", "warnings caught, test cells")]:
    fig.text(fx(x), fy(y), v, size=52, weight="bold", color=OCHRE, va="top"); block(x + 3.1, y + .25, w - 3.1, l, size=SM + 1, after=0); y += 1.1
y = block(x, y, w, "Use it to schedule a full capacity check. Limits: 8 cells of one type at 40 °C, only 7 end-of-life events, fixed 1,500-cycle horizon.", size=SM)
fits(y, BOTTOM, "col 4")

refs = ("Data: C. R. Birkl, Oxford Battery Degradation Dataset 1, Univ. of Oxford, 2017. Key methods: Zou & Hastie, J. R. Stat. Soc. B 2005; Geurts et al., Mach. Learn. 2006; "
        "Ke et al., NeurIPS 2017; Chen, Liaw & Breiman, UC Berkeley TR 666, 2004; Chicco & Jurman, BMC Genomics 2020. Code, seeds and split: README in the code folder.")
fig.text(fx(M), fy(H - .6), refs, size=15, color=GREY, va="top")
print("overflow:", OVER or "none")
out = HERE / "poster"; fig.savefig(out / "COEN480_poster_versionB_A1_landscape.pdf"); fig.savefig(out / "poster_B_preview.png", dpi=40)
print("saved", out / "COEN480_poster_versionB_A1_landscape.pdf")
