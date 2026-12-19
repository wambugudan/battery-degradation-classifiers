"""Step 3: regenerate every figure used in the paper and poster from the saved results."""
import json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
from extract_features import load_cells

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight"})
COL = ["#2a9d8f", "#e9a23b", "#c0392b"]          # healthy / aged / end-of-life
df = pd.read_csv(DATA_DIR / "features.csv")
split = json.load(open(RES_DIR / "split.json"))
main = pd.read_csv(RES_DIR / "main_results.csv"); loco = pd.read_csv(RES_DIR / "loco_summary.csv")

# Fig 1: capacity fade of all cells with class bands
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.axhspan(0.9, 1.02, color=COL[0], alpha=.12); ax.axhspan(0.8, 0.9, color=COL[1], alpha=.12); ax.axhspan(0.55, 0.8, color=COL[2], alpha=.12)
for c, g in df.groupby("cell"):
    ax.plot(g.cycle, g.soh * 100 / 100, lw=1.2, label=f"Cell {c}" + (" (test)" if c in split["test_cells"] else ""),
            ls="--" if c in split["test_cells"] else "-")
ax.set_xlabel("Drive cycles completed"); ax.set_ylabel("Retained capacity (fraction of initial)"); ax.set_ylim(0.58, 1.02)
for y, t in [(0.95, "Healthy"), (0.85, "Aged"), (0.65, "End-of-life")]:
    ax.text(8350, y, t, va="center", ha="right", fontsize=8, style="italic")
ax.legend(ncol=2, fontsize=7.5, frameon=False, loc="lower left"); fig.savefig(FIG_DIR / "fig1_capacity_fade.png"); plt.close(fig)

# Fig 2: early discharge voltage curves by class (cell 1 example) + class counts per cell
S = load_cells(); fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.25, 1]})
cell = S["Cell1"]
for n in cell._fieldnames:
    r = df[(df.cell == 1) & (df.cycle == int(n[3:]))].iloc[0]; d = cell.__getattribute__(n).C1dc
    qd = np.maximum.accumulate(-np.asarray(d.q, float)); m = qd <= WINDOW_MAH
    axs[0].plot(qd[m], np.asarray(d.v)[m], color=COL[int(r.label)], lw=.8, alpha=.8)
axs[0].set_xlabel("Discharged charge (mAh)"); axs[0].set_ylabel("Voltage (V)"); axs[0].set_title("Cell 1: first 100 mAh of 1C discharge", fontsize=9)
for i, nm in enumerate(["Healthy", "Aged", "End-of-life"]): axs[0].plot([], [], color=COL[i], label=nm)
axs[0].legend(frameon=False, fontsize=8)
ct = pd.crosstab(df.cell, df.label); bottom = np.zeros(8)
for k in range(3):
    axs[1].bar(ct.index, ct[k], bottom=bottom, color=COL[k]); bottom += ct[k].values
axs[1].set_xlabel("Cell"); axs[1].set_ylabel("Observations"); axs[1].set_title("Class counts per cell", fontsize=9)
for c in split["test_cells"]: axs[1].text(c, bottom[c - 1] + 1.5, "test", ha="center", fontsize=7)
fig.tight_layout(); fig.savefig(FIG_DIR / "fig2_early_voltage_and_classes.png"); plt.close(fig)

# Fig 3: model comparison (test macro-F1 vs nested LOCO pooled macro-F1)
m = main[main.group != "baseline"].set_index("model"); l = loco.set_index("model").loc[m.index]
fig, ax = plt.subplots(figsize=(6.6, 3.4)); x = np.arange(len(m)); w = .38
b1 = ax.bar(x - w/2, m.macro_f1, w, color="#34495e", label="Fixed split: unseen test cells"); b2 = ax.bar(x + w/2, l.pooled_macro_f1, w, color="#95a5a6", label="Leave-one-cell-out (8 cells, pooled)")
for b in list(b1) + list(b2): ax.text(b.get_x() + b.get_width()/2, b.get_height() + .01, f"{b.get_height():.2f}", ha="center", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(m.index, rotation=25, ha="right"); ax.set_ylabel("Macro-F1"); ax.set_ylim(0, 1.05)
ax.axhline(main[main.group == "baseline"].macro_f1.iloc[0], color="r", ls=":", lw=1); ax.text(-.45, .235, "majority-class baseline", color="r", fontsize=7, ha="left")
for i, g in enumerate(m.group):
    ax.text(i, -.30, "class" if g == "class" else "literature", ha="center", fontsize=7, transform=ax.get_xaxis_transform(), color="#555")
ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=1, bbox_to_anchor=(.5, 1.18)); fig.savefig(FIG_DIR / "fig3_model_comparison.png"); plt.close(fig)

# Fig 4: confusion matrices of three models (best and weakest of test macro-F1 + best-by-CV)
cms = json.load(open(RES_DIR / "confusion_matrices.json"))
top = m.macro_f1.sort_values(ascending=False); show = [top.index[0], top.index[len(top)//2], top.index[-1]]
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7))
for a, nm in zip(axs, show):
    cm = np.array(cms[nm]); a.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3): a.text(j, i, cm[i, j], ha="center", va="center", color="w" if cm[i, j] > cm.max()/2 else "k", fontsize=9)
    a.set_xticks(range(3)); a.set_yticks(range(3)); a.set_xticklabels(["H", "A", "E"]); a.set_yticklabels(["H", "A", "E"])
    a.set_title(f"{nm}\nF1={m.loc[nm, 'macro_f1']:.2f}", fontsize=8); a.set_xlabel("Predicted"); a.set_ylabel("True")
fig.tight_layout(); fig.savefig(FIG_DIR / "fig4_confusion.png"); plt.close(fig)

# Fig 5: feature-group ablation + permutation importance
ab = pd.read_csv(RES_DIR / "ablation.csv"); pi = pd.read_csv(RES_DIR / "permutation_importance.csv").head(8)[::-1]
pm = json.load(open(RES_DIR / "perm_model.json"))["model"]
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.3), gridspec_kw={"width_ratios": [1.3, 1]})
piv = ab.pivot(index="feature_set", columns="model", values="macro_f1"); piv = piv.loc[piv.mean(axis=1).sort_values().index]
piv.plot.barh(ax=axs[0], color=["#34495e", "#95a5a6"], width=.75); axs[0].set_xlabel("Macro-F1 (leave-one-cell-out)"); axs[0].set_ylabel(""); axs[0].legend(frameon=False, fontsize=7)
axs[1].barh(pi.feature, pi.importance, xerr=pi["sd"], color="#2a9d8f"); axs[1].set_xlabel(f"Permutation importance, {pm}\n(drop in test macro-F1)", fontsize=8)
for a in axs: a.tick_params(labelsize=8)
fig.tight_layout(); fig.savefig(FIG_DIR / "fig5_features.png"); plt.close(fig)
print("figures written to", FIG_DIR)
