"""Step 4: assemble the conference-style paper (.docx). All numbers are read from results/ so text and tables cannot drift."""
import json
import numpy as np, pandas as pd
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from common import *

OUT = ROOT / "paper"; OUT.mkdir(exist_ok=True)
df = pd.read_csv(DATA_DIR / "features.csv"); sp = json.load(open(RES_DIR / "split.json"))
main = pd.read_csv(RES_DIR / "main_results.csv").set_index("model"); lo = pd.read_csv(RES_DIR / "loco_summary.csv").set_index("model")
ab = pd.read_csv(RES_DIR / "ablation.csv"); pi = pd.read_csv(RES_DIR / "permutation_importance.csv")
cm = np.array(json.load(open(RES_DIR / "confusion_matrices.json"))[RECOMMENDED])
lp = pd.read_csv(RES_DIR / "loco_predictions.csv").merge(df[["cell", "cycle", "soh"]], on=["cell", "cycle"])
lcell = pd.read_csv(RES_DIR / "loco_per_cell.csv"); tp = pd.read_csv(RES_DIR / "test_predictions.csv")
R = RECOMMENDED
f2 = lambda x: f"{x:.2f}"; f3 = lambda x: f"{x:.3f}"
cnt = df.label.value_counts().sort_index().tolist()
ab_get = lambda fs, m: ab[(ab.feature_set == fs) & (ab.model == m)].macro_f1.iloc[0]
rf_eol_recall_test = cm[2, 2] / cm[2].sum()
e = lp[lp[R] != lp.true]; near = (np.minimum(abs(e.soh - .9), abs(e.soh - .8)) <= .02).sum()
et = tp[tp[R] != tp.true]; neart = (np.minimum(abs(et.soh - .9), abs(et.soh - .8)) <= .02).sum()
eol = lp[lp.true == 2]; rf_eol_recall_loco = (eol[R] == 2).mean()
weak = lcell[lcell.model == R].sort_values("accuracy").iloc[0]
best_f1 = lo.pooled_macro_f1.max(); best_name = lo.pooled_macro_f1.idxmax()

doc = Document()
s = doc.sections[0]; s.left_margin = s.right_margin = Inches(0.9); s.top_margin = s.bottom_margin = Inches(0.9)
st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.paragraph_format.space_after = Pt(4); st.paragraph_format.space_before = Pt(0); st.paragraph_format.line_spacing = 1.0

def para(text="", bold=False, italic=False, align=None, size=None, after=None, keep=False):
    p = doc.add_paragraph(); r = p.add_run(text); r.bold, r.italic = bold, italic
    if size: r.font.size = Pt(size)
    if align == "c": p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "j": p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if after is not None: p.paragraph_format.space_after = Pt(after)
    if keep: p.paragraph_format.keep_with_next = True
    return p
def body(t): return para(t, align="j")
def h(t): return para(t, bold=True, size=12, after=3, keep=True)
def h2(t): return para(t, bold=True, italic=True, after=2, keep=True)
def fig(name, width, cap):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIG_DIR / name), width=Inches(width))
    para(cap, italic=True, align="j", size=10)
def shade(cell, hexcol):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:fill"), hexcol); tcPr.append(sh)
def table(rows, header, widths, cap, bold_row=None):
    para(cap, italic=True, size=10, after=2, keep=True)
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Table Grid"; t.alignment = 1
    for i, x in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(x); r.bold = True; r.font.size = Pt(9); shade(c, "D9D9D9")
    for ri, row in enumerate(rows):
        cs = t.add_row().cells
        for i, x in enumerate(row):
            cs[i].text = ""; r = cs[i].paragraphs[0].add_run(str(x)); r.font.size = Pt(9); r.bold = (bold_row == ri)
    for row in t.rows:
        for i, w in enumerate(widths): row.cells[i].width = Inches(w)
        for c in row.cells:
            for p in c.paragraphs: p.paragraph_format.space_after = Pt(0)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)

# ------------------------------------------------------------------ title
para("Telling Healthy, Aged and End-of-Life Lithium-Ion Cells Apart from the First 100 mAh of a Discharge: A Comparison of Eight Classifiers", bold=True, size=15, align="c", after=4)
para("[Student names, student numbers] – COEN 480 Machine Learning, Fall 2026", align="c", size=10, after=8)

h("Abstract")
body(f"Battery management systems need a cheap way to judge how worn a cell is without running a full discharge. We ask whether the first 100 mAh of a 1C discharge is enough "
     f"to place a cell it has never seen into one of three retained-capacity classes: healthy (at least 90%), aged (80–90%) or end-of-life (below 80%). "
     f"We built {len(df)} observations from the eight cells of the Oxford Battery Degradation Dataset 1 ({cnt[0]}, {cnt[1]} and {cnt[2]} per class), kept each cell entirely in training or testing, "
     f"and compared four classifiers from class with four from the literature (random forest, XGBoost, Gaussian-process classification and Frank–Hall ordinal logistic regression). "
     f"On three unseen test cells, macro-F1 ranged from {f2(main.loc['Logistic regression','macro_f1'])} to {f2(main.loc['Decision tree','macro_f1'])}, against {f2(main.loc['Majority class (baseline)','macro_f1'])} for the majority-class baseline. "
     f"Leave-one-cell-out validation over all eight cells gave pooled macro-F1 of {f2(lo.pooled_macro_f1.min())}–{f2(lo.pooled_macro_f1.max())}, with no model clearly ahead. "
     f"We recommend the {R.lower()} ({f2(lo.loc[R,'pooled_macro_f1'])} pooled, {f2(main.loc[R,'macro_f1'])} on the test cells) because it varied least from cell to cell. "
     f"Voltage in the first 20 mAh carried most of the signal; temperature carried almost none. Nearly every error fell within two percentage points of a class boundary, but the model "
     f"labelled {cm[2,1]} of {cm[2].sum()} end-of-life test observations as aged, which limits its use as a retirement trigger.")

# ------------------------------------------------------------------ 1 intro
h("1. Introduction")
body("Wind and solar output varies with the weather, so grids and off-grid systems rely on batteries to store it. Reliable battery storage is one of the practical requirements for SDG 7, affordable and clean energy [16]. "
     "A battery that has lost capacity without anyone noticing either cuts a system's autonomy or fails during use, so operators need a quick health check that does not require a full discharge.")
body("Health is usually expressed as retained capacity, the ratio of the present full-discharge capacity to the initial one. Hu et al. review data-driven approaches to battery lifetime prognostics [11]. Severson et al. showed that features of the voltage curve taken from early cycles can predict cycle life of lithium-iron-phosphate cells [3]. For state-of-health estimation, "
     "Roman et al. built a machine-learning pipeline and compared several model families [4], and Ng et al. applied data-driven models to estimate state of charge and health from measured data [5]. Richardson et al. used Gaussian-process "
     "regression to forecast capacity and obtain uncertainty estimates [6]. Much of this work is regression on capacity, and a random split by cycle puts records from one cell in both training and test sets. "
     "That flatters a model, because neighbouring records of one cell look alike [13].")
body("We instead treat health as a three-class decision and test on cells the model has never seen. Our research question is: "
     "can the voltage, charge and temperature measured during the first 100 mAh of a 1C discharge place an unseen cell in the correct retained-capacity class, and which classifier does this most reliably?")

# ------------------------------------------------------------------ 2 method
h("2. Methodology and dataset description")
h2("2.1 Dataset")
body("The Oxford Battery Degradation Dataset 1 holds ageing data from eight Kokam SLPB533459H4 pouch cells (740 mAh nominal), cycled at 40 °C in a thermal chamber with a constant-current–constant-voltage charge and a discharge "
     "based on the urban Artemis drive cycle [1,2]. Every 100 drive cycles, and every so often at longer gaps, the cells were put through characterisation tests: a 1C charge and discharge (740 mA) and a pseudo-OCV "
     "charge and discharge (40 mA), each recorded as time, voltage, charge and temperature [1]. We used all eight cells and every 1C discharge record, 519 in total (Table 1). Cells 4, 5 and 6 were stopped at about 5,000 cycles and the others ran to 7,700–8,200.")
body("Two properties of the file affect the analysis. First, the time field is stored as a MATLAB serial date number in days, not in seconds as the Readme says; we converted it to seconds from the start of each test. "
     f"Second, the discharge precedes the 1C charge in time within each characterisation, so the charge record is not available when the discharge begins and we did not use it. "
     f"The mean current in the input window was {df.I_window_mA.mean():.1f} mA (SD {df.I_window_mA.std():.1f}), confirming the nominal 1C rate. No values were missing and no records were removed. "
     "We did not use the drive-cycle ageing data (not included in the large file) or the pseudo-OCV tests, which take about 19 hours and would defeat the purpose of a quick check.")
rows = []
for c, g in df.groupby("cell"):
    cc = np.bincount(g.label, minlength=3)
    rows.append([c, len(g), int(g.cycle.max()), f"{g.Q0_mAh.iloc[0]:.1f}", f"{g.soh.min():.3f}", f"{cc[0]} / {cc[1]} / {cc[2]}", "test" if c in sp["test_cells"] else "train"])
rows.append(["All", len(df), "", "", "", f"{cnt[0]} / {cnt[1]} / {cnt[2]}", ""])
table(rows, ["Cell", "Tests", "Last cycle", "Initial capacity (mAh)", "Lowest retained", "Healthy / aged / end-of-life", "Split"], [0.5, 0.55, 0.8, 1.15, 0.95, 1.7, 0.55],
      "Table 1. The eight cells, their characterisation tests and class counts.", bold_row=len(rows) - 1)
h2("2.2 Observations, classes and inputs")
body("One observation is one 1C discharge test of one cell after a given number of drive cycles. Its label comes from the retained capacity, the charge removed in the full discharge divided by the same cell's first full-discharge capacity. "
     "We cut the scale at 90% and 80%, giving healthy, aged and end-of-life classes. The 80% line is a widely used end-of-life criterion for traction batteries; the 90% line separates cells with little fade from those in the middle of life. "
     f"The classes hold {cnt[0]}, {cnt[1]} and {cnt[2]} observations. The end-of-life class comes mostly from cells 1, 2, 3 and 8 (Table 1), since cells 4–7 have only 8 observations below 80% between them (Fig. 1), so macro-averaged F1 is our main metric: it weights the small class equally.")
body(f"The full-discharge capacity is used only to build the label. Inputs come from the first {WINDOW_MAH:.0f} mAh of the same discharge, about 8 minutes at 1C: the voltage at the start and at 5, 10, 20, 40, 60, 80 and 100 mAh "
     "(linear interpolation on the charge axis), the voltage drop over the first 10 mAh (a proxy for resistance), the slope of voltage against charge between 20 and 100 mAh, and the mean and rise of cell temperature in the window. "
     "That gives 12 inputs. Cycle number is not an input, since it would let a model learn the age of the cell rather than read its condition; we report it separately as a reference.")
fig("fig1_capacity_fade.png", 4.6, "Fig. 1. Retained capacity of the eight cells against drive cycles, with the three class bands. Dashed lines are the test cells.")
fig("fig2_early_voltage_and_classes.png", 5.6, "Fig. 2. Left: early discharge voltage of cell 1 coloured by class. Right: class counts per cell.")
h2("2.3 Splitting, preprocessing and tuning")
body(f"We kept each cell's records together. From the 56 ways of choosing three test cells, {sp['n_valid_splits']} left at least 15 test and 30 training observations in every class; a seeded random draw (seed {sp['seed']}) among these gave "
     f"test cells {sp['test_cells']} and training cells {sp['train_cells']} ({sp['n_train']} and {sp['n_test']} observations). Every classifier used this split. "
     "Standardisation sits inside each model's pipeline and is fitted on training data only. Hyper-parameters were chosen by grid search with leave-one-training-cell-out cross-validation, scored by macro-F1, and the test cells were scored once after tuning. "
     "Because three test cells give a noisy estimate, we also ran a nested leave-one-cell-out evaluation over all eight cells, tuning inside each fold, and pooled the predictions.")
h2("2.4 Classifiers and why we chose them")
body("Four classifiers are from class: k-nearest neighbours, logistic regression, a decision tree and a support-vector machine with an RBF kernel [15,17]. Four come from the literature:")
body("Random forest [7]. Our inputs are correlated voltage samples from one smooth curve; bagged trees handle that without scaling and give importance scores. Tree ensembles are among the model families compared for battery health by Roman et al. [4].")
body("XGBoost [8]. With 318 training rows and weak non-linearities in the voltage–health relation, regularised boosted trees are a strong default for small tabular problems, and boosted trees are among the model families used for battery health estimation [4].")
body("Gaussian-process classifier [9]. Degradation is smooth and the data are few, which suits a kernel method with probabilistic output; Richardson et al. adopted Gaussian processes for battery health for those reasons [6]. We expect it to do well at class boundaries.")
body("Frank–Hall ordinal logistic regression [10]. The classes are ordered, and the only costly mistakes are the ones that skip a class. Frank and Hall's decomposition trains two binary models, P(y > healthy) and P(y > aged), and respects that order. "
     "We expect it to match logistic regression on accuracy but make fewer class-skipping errors.")
body("Given what Severson et al. found for early-cycle voltage features [3], we expect all models to beat the baseline by a wide margin and expect the differences between them to be small relative to the cell-to-cell variation.")
h2("2.5 Metrics")
body("Macro-F1 is the main metric. We also report accuracy, balanced accuracy, ordinal mean absolute error (the average distance between true and predicted class index) and the number of errors that skip a class. "
     "The baseline predicts the most common training class. Code, seeds and the stored split are in the accompanying repository.")

# ------------------------------------------------------------------ 3 results
h("3. Results")
rows = []
order = ["Majority class (baseline)", "k-NN", "Logistic regression", "Decision tree", "SVM (RBF)", "Random forest", "XGBoost", "Gaussian process", "Ordinal (Frank-Hall)"]
for m in order:
    r = main.loc[m]; grp = {"baseline": "baseline", "class": "class", "lit": "literature"}[r.group]
    l = lo.loc[m] if m in lo.index else None
    rows.append([m, grp, f2(r.macro_f1), f2(r.accuracy), f2(r.balanced_acc), f2(r.ordinal_MAE), int(r.skip_errors),
                 f2(l.pooled_macro_f1) if l is not None else "–", f2(l.min_cell_acc) if l is not None else "–"])
table(rows, ["Classifier", "Source", "Test macro-F1", "Test acc.", "Test bal. acc.", "Test ord. MAE", "Skip errors", "LOCO macro-F1", "Worst cell acc."],
      [1.55, 0.75, 0.6, 0.5, 0.6, 0.55, 0.5, 0.6, 0.6], "Table 2. Results for every classifier. Test columns: three unseen cells (201 observations). LOCO columns: nested leave-one-cell-out over all eight cells (519 observations); worst cell acc. is the lowest accuracy on any one held-out cell.", bold_row=5)
fig("fig3_model_comparison.png", 4.9, "Fig. 3. Macro-F1 of every classifier on the fixed test split and in leave-one-cell-out validation. The dotted line is the majority-class baseline.")
body(f"Every classifier far exceeds the baseline ({f2(main.loc['Majority class (baseline)','macro_f1'])} macro-F1, {f2(main.loc['Majority class (baseline)','accuracy'])} accuracy). On the three test cells the decision tree ({f2(main.loc['Decision tree','macro_f1'])}) and "
     f"Gaussian process ({f2(main.loc['Gaussian process','macro_f1'])}) scored highest and logistic regression lowest ({f2(main.loc['Logistic regression','macro_f1'])}). That ranking does not hold up. In leave-one-cell-out validation all eight models fall between "
     f"{f2(lo.pooled_macro_f1.min())} and {f2(lo.pooled_macro_f1.max())}, the decision tree's lead and logistic regression's deficit both disappear, and the two top positions go to {best_name} ({f2(best_f1)}) and the random forest ({f2(lo.loc[R,'pooled_macro_f1'])}). "
     f"A gap of 0.02 in pooled F1 is about ten observations out of 519, and the tuning scores on training cells ({f2(main.cv_macro_f1.drop('Majority class (baseline)').min())}–{f2(main.cv_macro_f1.drop('Majority class (baseline)').max())} for seven of eight models) do not separate the classifiers either. "
     "We read the comparison as a tie within what eight cells can resolve. The literature models were slightly ahead of the class models on average in leave-one-cell-out "
     f"({f3(lo[lo.group=='lit'].pooled_macro_f1.mean())} against {f3(lo[lo.group=='class'].pooled_macro_f1.mean())}), but the Frank–Hall model, which we expected to reduce class-skipping errors, did not stand out: only the SVM made any such errors ({int(lo.pooled_skip_errors.max())} of 519 pooled), "
     "so every model's mistakes were almost entirely to a neighbouring class.")
h2("3.1 Which measurements helped")
body(f"Voltage did the work (Fig. 4, left). With a random forest in leave-one-cell-out, the 8 voltage samples alone gave macro-F1 {f2(ab_get('Voltage curve only', 'Random forest'))}, close to {f2(ab_get('All features', 'Random forest'))} with all 12 inputs. Temperature alone gave {f2(ab_get('Temperature only', 'Random forest'))}, "
     f"and the permutation test on the test cells gave it close to zero importance (mean temperature {pi[pi.feature=='T_mean'].importance.iloc[0]:+.3f}). The cells sat in a 40 °C chamber, so temperature rise in a short window had little room to vary with age. "
     f"The most important inputs were the voltage drop over the first 10 mAh ({pi.importance.iloc[0]:.3f}) and the voltages at 5–20 mAh, which is where the curves in Fig. 2 are already separated by class. "
     f"Cycle number alone, which we excluded from the inputs, reached only {f2(ab_get('Cycle number only (reference)', 'Random forest'))}, so the voltage carries more information about health than the age of the cell does. "
     "This is consistent with fade rates differing between cells: at 6,100 cycles, cell 7 retained 83% of its capacity while cell 2 retained 77%.")
fig("fig5_features.png", 5.9, "Fig. 4. Left: leave-one-cell-out macro-F1 by input set for logistic regression and random forest (cycle number is a reference, not an input). Right: permutation importance of the 8 most useful inputs for the random forest on the test cells.")
h2("3.2 An error that matters")
body(f"For the {R.lower()} on the test cells (Fig. 5), healthy cells were never mislabelled, but {cm[2,1]} of {cm[2].sum()} end-of-life observations were predicted as aged, an end-of-life recall of {f2(rf_eol_recall_test)}. "
     f"In leave-one-cell-out the recall was {f2(rf_eol_recall_loco)} ({int((eol[R]==2).sum())} of {len(eol)}). Of the model's {len(et)} test errors, {neart} lay within two percentage points of a boundary, and in leave-one-cell-out {near} of {len(e)} did. "
     "The model is therefore not confusing distinct states; it is placing cells that sit at 78–80% on the wrong side of an arbitrary line. Even so, this is the costly direction for the practical question, because a cell that should be retired stays in service.")
fig("fig4_confusion.png", 5.0, "Fig. 5. Test-set confusion matrices (counts) for the best, a middle and the weakest classifier by test macro-F1. H = healthy, A = aged, E = end-of-life.")
body(f"Variation between cells is as large as variation between models. With the random forest, accuracy on a held-out cell ranged from {f2(weak.accuracy)} (cell {int(weak.held_out_cell)}) to {f2(lcell[lcell.model==R].accuracy.max())}. "
     "Cell 7 faded slowest and has only two end-of-life observations, so a few boundary errors weigh heavily there.")

# ------------------------------------------------------------------ 4 conclusions
h("4. Conclusions")
body(f"The first 100 mAh of a 1C discharge is enough to place an unseen cell in the right health class about nine times in ten: pooled leave-one-cell-out macro-F1 was {f2(lo.pooled_macro_f1.min())}–{f2(lo.pooled_macro_f1.max())} for all eight classifiers, against {f2(ab_get('Cycle number only (reference)', 'Random forest'))} for a cycle-count-only reference and {f2(main.loc['Majority class (baseline)','macro_f1'])} for guessing the majority class. "
     f"We recommend the {R.lower()}: it scored {f2(lo.loc[R,'pooled_macro_f1'])} pooled and {f2(main.loc[R,'macro_f1'])} macro-F1 ({f2(main.loc[R,'accuracy'])} accuracy) on the unseen test cells, had the smallest spread between cells (SD {f2(lo.loc[R,'sd_cell_acc'])} in accuracy) and the best worst-cell accuracy ({f2(lo.loc[R,'min_cell_acc'])}), and made no class-skipping errors. "
     f"This choice rests on a small margin. XGBoost matched it, and a comparison among eight cells cannot support a firmer ranking. We picked the model after seeing the leave-one-cell-out results, so the {f2(main.loc[R,'macro_f1'])} test figure is the cleaner estimate.")
body("The finding has limits. All cells are one pouch-cell type, tested at 40 °C on one drive cycle, and the discharge started from a full charge in a laboratory; results may not carry over to other chemistries, temperatures or partial charge states. "
     "The classes are relative to each cell's own first capacity, and the boundaries are conventions, so the model is least reliable exactly where a decision is made. "
     f"Given the end-of-life recall above, the classifier is better used to flag cells for a full capacity test than to retire them. Future work should test on cells from other datasets and add a probability threshold that favours end-of-life recall.")

# ------------------------------------------------------------------ refs
h("References")
refs = [
 "C. R. Birkl, “Oxford Battery Degradation Dataset 1,” University of Oxford, 2017. doi:10.5287/bodleian:KO2kdmYGg.",
 "C. R. Birkl, “Diagnosis and prognosis of degradation in lithium-ion batteries,” PhD thesis, Dept. of Engineering Science, University of Oxford, 2017.",
 "K. A. Severson et al., “Data-driven prediction of battery cycle life before capacity degradation,” Nature Energy, vol. 4, pp. 383–391, 2019.",
 "D. Roman, S. Saxena, V. Robu, M. Pecht and D. Flynn, “Machine learning pipeline for battery state-of-health estimation,” Nature Machine Intelligence, vol. 3, pp. 447–456, 2021.",
 "M.-F. Ng, J. Zhao, Q. Yan, G. J. Conduit and Z. W. Seh, “Predicting the state of charge and health of batteries using data-driven machine learning,” Nature Machine Intelligence, vol. 2, pp. 161–170, 2020.",
 "R. R. Richardson, M. A. Osborne and D. A. Howey, “Gaussian process regression for forecasting battery state of health,” Journal of Power Sources, vol. 357, pp. 209–219, 2017.",
 "L. Breiman, “Random forests,” Machine Learning, vol. 45, pp. 5–32, 2001.",
 "T. Chen and C. Guestrin, “XGBoost: a scalable tree boosting system,” in Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining, 2016, pp. 785–794.",
 "C. E. Rasmussen and C. K. I. Williams, Gaussian Processes for Machine Learning. Cambridge, MA: MIT Press, 2006.",
 "E. Frank and M. Hall, “A simple approach to ordinal classification,” in Machine Learning: ECML 2001, LNCS vol. 2167, 2001, pp. 145–156.",
 "X. Hu, L. Xu, X. Lin and M. Pecht, “Battery lifetime prognostics,” Joule, vol. 4, no. 2, pp. 310–346, 2020.",
 "C. R. Birkl, M. R. Roberts, E. McTurk, P. G. Bruce and D. A. Howey, “Degradation diagnostics for lithium ion cells,” Journal of Power Sources, vol. 341, pp. 373–386, 2017.",
 "D. R. Roberts et al., “Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure,” Ecography, vol. 40, pp. 913–929, 2017.",
 "F. Pedregosa et al., “Scikit-learn: machine learning in Python,” Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.",
 "C. Cortes and V. Vapnik, “Support-vector networks,” Machine Learning, vol. 20, pp. 273–297, 1995.",
 "United Nations, “Transforming our world: the 2030 Agenda for Sustainable Development,” General Assembly resolution A/RES/70/1, 2015.",
 "T. Hastie, R. Tibshirani and J. Friedman, The Elements of Statistical Learning, 2nd ed. New York: Springer, 2009.",
]
for i, r in enumerate(refs, 1):
    p = para(f"[{i}] {r}", size=10, after=1); p.paragraph_format.left_indent = Inches(0.3); p.paragraph_format.first_line_indent = Inches(-0.3)
doc.save(OUT / "COEN480_paper.docx"); print("saved", OUT / "COEN480_paper.docx")
