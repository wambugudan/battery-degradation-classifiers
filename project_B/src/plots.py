"""B3. All figures for the Version B paper and poster."""
import json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import *
from classifiers import CLASSIFIERS

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 9,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": .6, "axes.axisbelow": True,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
NAVY, OCHRE, GREY, ROSE = "#283a5b", "#d08c2f", "#9b9b9b", "#b5485d"
allt = pd.read_csv(DATA / "all_tests.csv"); tab = pd.read_csv(DATA / "model_table.csv")
log = pd.read_csv(RES / "preprocessing_log.csv"); sp = json.load(open(RES / "split.json"))
pick = json.load(open(RES / "choice.json"))["chosen_by_training_cv"]
names = [c[0] for c in CLASSIFIERS]; fam = {c[0]: c[1] for c in CLASSIFIERS}

def save(fig, name): fig.savefig(FIGS / name); plt.close(fig)

# B-Fig 1: how the labels were made, one panel per cell
fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.6), sharex=True, sharey=True)
for ax, (k, g) in zip(axs.flat, allt.groupby("cell")):
    s = g.capacity / g.capacity.iloc[0]; L = log.set_index("cell").loc[k]
    out = g.cycle.isin(eval(L.outlier_cycles))
    ax.plot(g.cycle[~out] / 1000, s[~out] * 100, color=NAVY, lw=1.1)
    ax.scatter(g.cycle[out] / 1000, s[out] * 100, marker="x", color=ROSE, s=22, zorder=3)
    lab = tab[tab.cell == k]
    ax.scatter(lab.cycle[lab.y == 1] / 1000, lab.retained[lab.y == 1] * 100, s=5, color=OCHRE, zorder=4)
    ax.axhline(80, color=GREY, ls="--", lw=.8)
    t = f"Cell {k}" + ("  (test)" if k in sp["test_cells"] else "")
    ax.set_title(t, fontsize=8.5, weight="bold" if k in sp["test_cells"] else "normal")
    if np.isnan(L.eol_cycle): ax.text(.5, .12, "never below 80%\n(censored)", transform=ax.transAxes, ha="center", fontsize=7, color=ROSE)
for ax in axs[1]: ax.set_xlabel("Cycles (k)")
for ax in axs[:, 0]: ax.set_ylabel("Capacity (%)")
axs[0, 0].set_ylim(60, 101)
fig.legend(handles=[plt.Line2D([], [], color=NAVY), plt.Line2D([], [], marker="o", ls="", color=OCHRE, ms=3), plt.Line2D([], [], marker="x", ls="", color=ROSE)],
           labels=["retained capacity", "labelled: EoL within 1500 cycles", "outlier test (removed)"], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.06), fontsize=8)
fig.tight_layout(); save(fig, "b1_labels_by_cell.png")

# B-Fig 2: MCC over every pair of held-out cells, with the main test pair marked
st = pd.read_csv(RES / "all_pairs.csv"); ts = pd.read_csv(RES / "test_scores.csv").set_index("classifier")
order = st.groupby("classifier").MCC.mean().sort_values().index
fig, ax = plt.subplots(figsize=(6.4, 3.4))
for i, n in enumerate(order):
    v = st[st.classifier == n].MCC.values; c = NAVY if fam[n] == "paper" else GREY
    ax.boxplot(v, positions=[i], orientation="horizontal", widths=.55, patch_artist=True, showfliers=False,
               boxprops=dict(facecolor=c, alpha=.25, color=c), medianprops=dict(color=c, lw=2), whiskerprops=dict(color=c), capprops=dict(color=c))
    ax.scatter(v, np.full(len(v), i) + np.random.default_rng(1).uniform(-.18, .18, len(v)), s=6, color=c, alpha=.7)
    ax.scatter(ts.loc[n, "MCC"], i, marker="D", color=OCHRE, s=28, zorder=5)
ax.set_yticks(range(len(order))); ax.set_yticklabels(order); ax.set_xlabel("Matthews correlation coefficient (MCC)")
ax.scatter([], [], marker="D", color=OCHRE, label=f"main test pair (cells {sp['test_cells'][0]} and {sp['test_cells'][1]})")
ax.scatter([], [], s=12, color=NAVY, label="literature model, one held-out pair"); ax.scatter([], [], s=12, color=GREY, label="course model, one held-out pair")
ax.legend(fontsize=7.5, frameon=False, loc="lower left"); ax.set_xlim(0.3, 1.0); save(fig, "b2_mcc_all_pairs.png")

# B-Fig 3: warning lead time on the test cells for the chosen model
tp = pd.read_csv(RES / "test_probabilities.csv")
fig, ax = plt.subplots(figsize=(5.6, 3.0))
for k, mk in zip(sp["test_cells"], ["o", "s"]):
    g = tp[tp.cell == k]
    ax.plot(g.to_eol, g[pick], marker=mk, ms=3.5, lw=1, label=f"Cell {k}", color=NAVY if mk == "o" else OCHRE)
ax.axvline(HORIZON, color=ROSE, ls="--", lw=1); ax.axhline(.5, color=GREY, lw=.8)
ax.text(HORIZON + 80, .22, "1500-cycle\nhorizon", color=ROSE, fontsize=8, ha="right")
ax.invert_xaxis(); ax.set_xlabel("Drive cycles until the cell actually fell below 80%"); ax.set_ylabel(f"P(EoL within 1500), {pick}")
ax.legend(frameon=False, fontsize=8); save(fig, "b3_lead_time.png")

# B-Fig 4: state vs trend inputs, and permutation importance
ab = pd.read_csv(RES / "input_ablation.csv"); imp = pd.read_csv(RES / "importance.csv").head(8)[::-1]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.1, 1]})
piv = ab.pivot(index="inputs", columns="classifier", values="MCC_mean").loc[["Trend only (change since last test)", "State only (this test)", "State + trend"]]
piv.plot.barh(ax=axs[0], color=[NAVY, OCHRE][:piv.shape[1]], width=.7); axs[0].set_xlabel("Mean MCC over all held-out pairs"); axs[0].set_ylabel("")
axs[0].legend(fontsize=7, frameon=False, loc="lower right"); axs[0].set_yticklabels(["Trend only", "State only", "State + trend"])
axs[1].barh(imp.feature, imp["mean"], xerr=imp["sd"], color=NAVY, alpha=.85); axs[1].set_xlabel(f"Drop in test MCC when shuffled\n({pick})")
fig.tight_layout(); save(fig, "b4_inputs.png")
print("B figures written")
