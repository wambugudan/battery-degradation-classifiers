"""B4. Write the Version B paper (.docx, two-column). Numbers are pulled from results/."""
import json
import numpy as np, pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Inches
from config import *
from classifiers import CLASSIFIERS

tab = pd.read_csv(DATA / "model_table.csv"); allt = pd.read_csv(DATA / "all_tests.csv")
log = pd.read_csv(RES / "preprocessing_log.csv"); sp = json.load(open(RES / "split.json"))
ts = pd.read_csv(RES / "test_scores.csv").set_index("classifier"); ap = pd.read_csv(RES / "all_pairs_summary.csv").set_index("classifier")
ab = pd.read_csv(RES / "input_ablation.csv"); imp = pd.read_csv(RES / "importance.csv")
conf = json.load(open(RES / "confusion.json")); tp = pd.read_csv(RES / "test_probabilities.csv")
P = json.load(open(RES / "choice.json"))["chosen_by_training_cv"]
fam = {c[0]: c[1] for c in CLASSIFIERS}
n_pairs = len(pd.read_csv(RES / "all_pairs.csv").pair.unique())
abv = lambda i, c: ab[(ab.inputs.str.startswith(i)) & (ab.classifier == c)].MCC_mean.iloc[0]
fa = tp[(tp.y == 0) & (tp[P] >= .5)]
first_warn = {k: int(g[g[P] >= .5].to_eol.max()) for k, g in tp.groupby("cell")}
cm = np.array(conf[P]); n_pos, n_neg = int(tab.y.sum()), int((1 - tab.y).sum())
course_best = ap[[fam[i] == "course" for i in ap.index]].MCC_mean.idxmax()
d = lambda x: f"{x:.2f}"

doc = Document()
sec = doc.sections[0]
for side in ("left_margin", "right_margin"): setattr(sec, side, Inches(0.75))
sec.top_margin = sec.bottom_margin = Inches(0.8)
nm = doc.styles["Normal"]; nm.font.name = "Times New Roman"; nm.font.size = Pt(11)
nm.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
pf = nm.paragraph_format; pf.space_before = Pt(0); pf.space_after = Pt(3); pf.line_spacing = 1.0

def columns(section, n):
    cols = section._sectPr.find(qn("w:cols"))
    if cols is None: cols = OxmlElement("w:cols"); section._sectPr.append(cols)
    cols.set(qn("w:num"), str(n)); cols.set(qn("w:space"), "360")

def p(text, size=None, bold=False, italic=False, center=False, justify=True, after=None, indent=True, keep=False):
    para = doc.add_paragraph(); run = para.add_run(text); run.bold, run.italic = bold, italic
    if size: run.font.size = Pt(size)
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else (WD_ALIGN_PARAGRAPH.JUSTIFY if justify else None)
    if after is not None: para.paragraph_format.space_after = Pt(after)
    if keep: para.paragraph_format.keep_with_next = True
    return para

def heading(roman, text):
    para = p(f"{roman}. {text.upper()}", size=10.5, bold=False, center=True, after=3, keep=True)
    para.paragraph_format.space_before = Pt(6)

def sub(letter, text):
    para = p(f"{letter}. {text}", italic=True, justify=False, after=2, keep=True); para.paragraph_format.space_before = Pt(3)

def image(file, width, caption):
    para = doc.add_paragraph(); para.alignment = WD_ALIGN_PARAGRAPH.CENTER; para.paragraph_format.keep_with_next = True
    para.add_run().add_picture(str(FIGS / file), width=Inches(width))
    p(caption, size=9, justify=True, after=6)

def wide(file, caption):
    s = doc.add_section(WD_SECTION.CONTINUOUS); columns(s, 1)
    image(file, 6.6, caption)
    s = doc.add_section(WD_SECTION.CONTINUOUS); columns(s, 2)

def grid(head, rows, widths, caption, size=8.5, bold_rows=()):
    p(caption, size=9, center=True, after=2, keep=True)
    t = doc.add_table(rows=1, cols=len(head)); t.style = "Table Grid"; t.alignment = 1
    for i, h in enumerate(head):
        c = t.rows[0].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(size)
    for j, row in enumerate(rows):
        cs = t.add_row().cells
        for i, v in enumerate(row):
            cs[i].text = ""; r = cs[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(size); r.bold = j in bold_rows
    for row in t.rows:
        for i, w in enumerate(widths): row.cells[i].width = Inches(w)
        for c in row.cells:
            for q in c.paragraphs: q.paragraph_format.space_after = Pt(0); q.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p("", after=2)

# ---------------- title block (one column)
p("Early Warning of Lithium-Ion Cell End of Life from a Five-Minute Discharge Test", size=17, center=True, after=6)
p("[Author names, student numbers]", size=11, center=True, after=0)
p("COEN 480 Machine Learning, Fall 2026", size=10, italic=True, center=True, after=10)
ab_para = p("", after=8)
ab_para.add_run("Abstract—").bold = True; ab_para.runs[0].italic = True
ab_para.add_run(
    f"Knowing that a cell is about to wear out is more useful to a maintenance planner than knowing its present capacity. "
    f"We asked whether the first five minutes of a 1C discharge, together with the change since the previous test, can tell whether a cell will fall below 80% of its initial capacity within the next {HORIZON} drive cycles. "
    f"Using the eight cells of the Oxford Battery Degradation Dataset 1 we built {len(tab)} labelled tests ({n_pos} positive), after removing two outlier tests, tests past end of life and tests whose future was not observed. "
    f"Eight classifiers were tuned on six cells and tested once on two held-out cells, then re-tested on all {n_pairs} pairs of held-out cells. "
    f"An elastic-net logistic regression, chosen before testing because it had the best cross-validated score on the training cells, reached a Matthews correlation coefficient (MCC) of {d(ts.loc[P,'MCC'])} on the test cells and {d(ap.loc[P,'MCC_mean'])} ± {d(ap.loc[P,'MCC_sd'])} over all pairs, the highest mean of the eight. "
    f"It caught every one of the {cm[1].sum()} test cases that reached end of life within the horizon; all {len(fa)} false alarms came between {int(fa.to_eol.min())} and {int(fa.to_eol.max())} cycles before end of life, so they were early rather than spurious. "
    f"Voltage 30–60 s into the discharge carried most of the information.").italic = True
ab_para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
kw = p("", size=10, after=8); kw.add_run("Index Terms—").bold = True
kw.add_run("battery prognostics, end of life, classification, grouped cross-validation, elastic net, Matthews correlation coefficient")
for r in kw.runs: r.italic = True; r.font.size = Pt(10)
columns(doc.add_section(WD_SECTION.CONTINUOUS), 2)

# ---------------- I. Introduction
heading("I", "Introduction")
p("Battery storage lets households, clinics and grids use solar and wind power after dark, so keeping storage reliable and cheap is part of meeting SDG 7, affordable and clean energy for all [15]. "
  "Cells age with use, and a pack that reaches end of life without warning has to be replaced in a hurry, at higher cost. A forecast of when a cell will wear out lets the owner plan that replacement.")
p("Machine learning for battery ageing splits into estimating present state of health and predicting what comes next [5]. "
  "Severson et al. showed that features of the discharge voltage curve from early cycles predict cycle life, using regularised linear models [3], and Attia et al. used such early predictions to shorten charging-protocol experiments [4]. "
  "Prognostic models are judged by how early and how reliably they warn, not just by accuracy at a single time [18].")
p(f"Most studies predict a number of remaining cycles. A planner often needs a yes-or-no answer instead: should this cell be scheduled for replacement soon? "
  f"We therefore pose a binary question: given a short test today, will the cell fall below 80% of its initial capacity within the next {HORIZON} drive cycles? "
  "We test the answer on cells the models never saw during training, and we ask which measurements and which classifiers give the earliest reliable warning.")

# ---------------- II. Method
heading("II", "Methodology and Dataset Description")
sub("A", "Dataset")
p(f"The Oxford Battery Degradation Dataset 1 [1], [2] contains eight 740 mAh Kokam pouch cells aged in a 40 °C chamber with an urban Artemis drive-cycle discharge. "
  f"Birkl et al. describe the cells and their degradation in detail [17]. Roughly every 100 drive cycles each cell received characterisation tests at 1C and at a slow pseudo-OCV rate, recorded as time, voltage, charge and temperature. "
  f"We used every 1C discharge, {len(allt)} in total. The stored time values are MATLAB date numbers in days, which we converted to seconds. "
  f"The slow tests last about 19 hours, too long for a quick check, so we left them out.")
sub("B", "What one row represents")
p(f"A row is one 1C discharge test of one cell. Its inputs describe only the first {WINDOW_S} s of that discharge, about {allt.mAh_in_window.mean():.0f} mAh: "
  f"voltage at {', '.join(str(t) for t in T_POINTS[:-1])} and {T_POINTS[-1]} s, mean voltage over the window, the drop in the first 10 s (an indicator of internal resistance), and the temperature rise. "
  "We call these ten the state inputs. Three trend inputs give the change in voltage at 60 s, mean voltage and initial drop since the cell's previous test, scaled per 100 cycles. "
  "Trend inputs need an earlier test, which exists in practice for any cell that has been tested before, but not for each cell's first test, so those eight rows were dropped.")
sub("C", "Labels, outliers and censoring")
p(f"Retained capacity is the full 1C discharge capacity divided by the cell's first value. End of life is the first test with retained capacity below {EOL:.0%}. "
  f"The label is 1 if end of life comes within {HORIZON} cycles of the test, otherwise 0. The full capacity is used only for labelling; no input uses more than the first {WINDOW_S} s.")
p(f"Two tests disagree with their neighbours by more than {OUTLIER_TOL*100:.0f} percentage points: cell 2 at 7,400 cycles (68% between readings of about 76%) and cell 5 at its final test (62% after 82%). "
  "We treated both as measurement outliers and removed them (Fig. 1). Without its last test, cell 5 never reached end of life, so its rows within 1,500 cycles of its last test have an unknown label and were removed as censored. "
  f"Tests already past end of life were also removed, since the question no longer applies to them. This left {len(tab)} rows, {n_pos} positive and {n_neg} negative.")
wide("b1_labels_by_cell.png", "Fig. 1. Retained capacity of each cell. Ochre points are rows labelled positive (end of life within 1500 cycles); crosses are outlier tests removed before labelling. Cells 4 and 8 form the test set.")
sub("D", "Splitting and tuning")
p(f"Rows from one cell are strongly correlated, so a random split would let a model recognise the cell rather than its condition [13]. "
  f"We held out whole cells. Of the {sp['eligible_pairs']} pairs of cells in which both cells have positive rows and the pair has at least 20, a draw with seed {sp['seed']} chose cells {sp['test_cells'][0]} and {sp['test_cells'][1]} "
  f"({sp['test_rows']} rows, {sp['test_pos']} positive). The other six cells ({sp['train_rows']} rows) were used for tuning by grid search with leave-one-cell-out cross-validation. "
  "Scaling is fitted inside each cross-validation fold. The test cells were scored once with the tuned models.")
p(f"A single pair of test cells gives a noisy estimate, so we repeated the evaluation on every one of the {n_pairs} pairs whose rows contain both classes, retraining each model with its tuned settings on the remaining six cells. "
  "We fixed the rule for choosing a model before testing: the model with the best cross-validated MCC on the training cells.")
sub("E", "Metric")
p("Positives are a quarter of the rows. Accuracy would reward a model that never warns, and F1 ignores true negatives. "
  "We use the Matthews correlation coefficient, which uses all four cells of the confusion matrix and stays informative when classes are unbalanced [10]. "
  "We also report recall of the positive class (a missed warning means an unplanned failure), precision, balanced accuracy and ROC-AUC.")
sub("F", "Classifiers")
p("From the course we used Gaussian naive Bayes, k-nearest neighbours, a class-weighted decision tree and a multilayer perceptron [14], [16]. From the literature we chose four models, each linked to a feature of these data:")
p("Elastic-net logistic regression [6]. The state inputs are eight voltage readings from one smooth curve and are highly collinear. The elastic net combines ridge and lasso penalties, keeping correlated predictors together while shrinking them; Severson et al. used it on early voltage features [3]. We expect a strong, stable linear baseline.")
p("Extremely randomised trees [7]. With 300 training rows, trees that pick split thresholds at random reduce variance compared with a single tree, which matters when one cell can sway the fit.")
p("LightGBM [8]. Leaf-wise gradient boosting with histogram splits fits non-linear effects quickly. On so few rows we expect it to overfit unless regularised, which we test.")
p("Balanced random forest [9], [11]. Each tree is grown on a sample with equal numbers of each class, which raises recall of the rarer class, the one that matters here.")

# ---------------- III. Results
heading("III", "Results")
rows = []
for n in [c[0] for c in CLASSIFIERS]:
    r, a = ts.loc[n], ap.loc[n]
    rows.append([n, "course" if fam[n] == "course" else "literature", d(r.cv_MCC), d(r.MCC), d(r.recall_EoL), d(r.precision_EoL), int(r.false_alarms),
                 f"{d(a.MCC_mean)} ± {d(a.MCC_sd)}"])
s = doc.add_section(WD_SECTION.CONTINUOUS); columns(s, 1)
grid(["Classifier", "Source", "CV MCC (train)", "Test MCC", "Test recall", "Test precision", "False alarms", f"MCC, all {n_pairs} pairs"],
     rows, [1.55, 0.75, 0.75, 0.65, 0.65, 0.7, 0.65, 1.0],
     f"TABLE I. Every classifier on the held-out cells {sp['test_cells'][0]} and {sp['test_cells'][1]} ({sp['test_rows']} rows, {sp['test_pos']} positive) and over all held-out pairs (mean ± SD). The bold row is the model chosen by training CV.",
     bold_rows=[[c[0] for c in CLASSIFIERS].index(P)])
s = doc.add_section(WD_SECTION.CONTINUOUS); columns(s, 2)
p(f"Table I compares the eight models. On the two test cells every model caught all {cm[1].sum()} positive rows, so recall was 1.00 throughout and the models differ only in false alarms, from "
  f"{int(ts.false_alarms.min())} (k-NN) to {int(ts.false_alarms.max())} ({ts.false_alarms.idxmax()}). Test MCC therefore ranks the models by how cautious they are: k-NN scored highest ({d(ts.loc['k-NN','MCC'])}) and the chosen elastic net lowest ({d(ts.loc[P,'MCC'])}).")
p(f"The pair-by-pair evaluation reverses that ranking (Fig. 2). Over {n_pairs} pairs the elastic net had the highest mean MCC ({d(ap.loc[P,'MCC_mean'])}), the highest mean recall ({d(ap.loc[P,'recall_mean'])}) and the highest ROC-AUC ({d(ap.loc[P,'AUC_mean'])}), "
  f"while k-NN fell to {d(ap.loc['k-NN','MCC_mean'])} with the widest spread (SD {d(ap.loc['k-NN','MCC_sd'])}). The test pair happened to suit k-NN. LightGBM had the lowest tenth-percentile MCC ({d(ap.loc['LightGBM','MCC_q10'])}), "
  "as we expected for a flexible booster trained on 300 rows. The literature models averaged "
  f"{d(ap[[fam[i]=='paper' for i in ap.index]].MCC_mean.mean())} against {d(ap[[fam[i]=='course' for i in ap.index]].MCC_mean.mean())} for the course models, and the best course model was the {course_best} ({d(ap.loc[course_best,'MCC_mean'])}). "
  "The differences between most models are smaller than the spread across pairs, which is 0.08–0.13 for every model.")
wide("b2_mcc_all_pairs.png", f"Fig. 2. MCC of each classifier on every pair of held-out cells (dots and boxes) and on the main test pair (diamonds). Dark: literature models; grey: course models.")
sub("A", "How early does the warning come?")
p(f"Fig. 3 follows the chosen model through the life of the two test cells. Its probability stays near zero until about 3,000 cycles before end of life, rises through the 2,000–2,500 range and stays above 0.9 inside the horizon. "
  f"The first warning came {first_warn[sp['test_cells'][0]]} cycles before end of life for cell {sp['test_cells'][0]} and {first_warn[sp['test_cells'][1]]} for cell {sp['test_cells'][1]}.")
image("b3_lead_time.png", 3.3, "Fig. 3. Predicted probability of reaching end of life within 1500 cycles, against the cycles actually remaining, for the two test cells.")
sub("B", "The error that matters")
p(f"The model made {len(fa)} false alarms and no misses on the test cells. Every false alarm fell between {int(fa.to_eol.min())} and {int(fa.to_eol.max())} cycles before end of life, at most {int(fa.to_eol.max()) - HORIZON} cycles outside the horizon. "
  "In planning terms these are warnings that arrive early, not alarms on healthy cells. Over all pairs, though, mean recall was "
  f"{d(ap.loc[P,'recall_mean'])}, so some held-out cells did have missed warnings. A miss is the costlier error, since the cell then fails without a replacement planned, and it is the reason we would not use the model alone.")
sub("C", "Where the warnings go wrong")
pe = pd.read_csv(RES / "all_pairs.csv"); pe = pe[pe.classifier == P].copy()
pe[["a", "b"]] = pe.pair.str.split("+", expand=True).astype(int)
per = pd.DataFrame([{"cell": c, "mcc": pe[(pe.a == c) | (pe.b == c)].MCC.mean(), "miss": int(pe[(pe.a == c) | (pe.b == c)].missed_EoL.sum()),
                     "fa": int(pe[(pe.a == c) | (pe.b == c)].false_alarms.sum())} for c in range(1, 9)]).set_index("cell")
eolc = log.set_index("cell").eol_cycle
p(f"Grouping the pair results by held-out cell shows two kinds of failure (Table II). Cell 7, which faded slowest and lasted to {int(eolc[7])} cycles, drew {per.loc[7,'fa']} false alarms: "
  "its early voltage looked like that of an old cell long before its capacity crossed 80%. The model reads how worn the voltage curve looks, not how fast the cell is fading. "
  f"Cells 6 and 2 produced most of the misses ({per.loc[6,'miss']} and {per.loc[2,'miss']}). Both fell sharply in their last tests before end of life (Fig. 1), and a drop of that kind cannot be seen coming in a voltage curve that was still changing slowly. "
  "A rate-aware input, such as capacity fade per 100 cycles from a cheaper partial test, is the obvious next feature to try.")
grid(["Held-out cell", "EoL cycle", "Mean MCC", "Missed", "False alarms"],
     [[c, "censored" if np.isnan(eolc[c]) else int(eolc[c]), d(per.loc[c, "mcc"]), per.loc[c, "miss"], per.loc[c, "fa"]] for c in range(1, 9)],
     [0.7, 0.7, 0.6, 0.55, 0.7], f"TABLE II. {P}: results over all pairs containing each cell (each cell is in 7 pairs).", size=8.5)
sub("D", "Which measurements helped")
p(f"With state inputs alone the elastic net averaged MCC {d(abv('State only', P))}; adding the trend raised it to {d(abv('State + trend', P))}. Trend inputs alone gave only {d(abv('Trend only', P))} for the elastic net and {d(abv('Trend only', 'Extra-Trees'))} for Extra-Trees: "
  "the change between consecutive tests 100 cycles apart is small next to measurement noise. On the test cells the permutation test ranked voltage at 60 s first "
  f"({imp.iloc[0]['mean']:.2f} drop in MCC when shuffled), then voltage at 30 s and at 180 s (Fig. 4); the trend inputs and temperature rise scored about zero there. "
  "The cells sat in a 40 °C chamber, so temperature in the first minutes barely changed with age.")
image("b4_inputs.png", 3.3, "Fig. 4. Left: mean MCC over all pairs with state inputs, trend inputs, or both. Right: permutation importance on the test cells for the chosen model.")

# ---------------- IV. Conclusions
heading("IV", "Conclusions")
p(f"A five-minute discharge test is enough to flag cells that will reach end of life within {HORIZON} drive cycles. We recommend the elastic-net logistic regression. "
  f"It was chosen by a rule fixed before testing, it had the highest mean MCC over all {n_pairs} held-out pairs ({d(ap.loc[P,'MCC_mean'])}), and on the test cells it missed none of {cm[1].sum()} positive cases, with all {len(fa)} false alarms arriving early rather than on healthy cells. "
  "It is also the simplest model to deploy, a weighted sum of 13 numbers.")
p("The finding has clear limits. The eight cells share one chemistry, one temperature and one load profile, and one of them was censored, so the training data contain only seven end-of-life events. "
  f"The {HORIZON}-cycle horizon and the 80% threshold are conventions; a different horizon would change the labels. The model also assumes tests every 100 cycles from full charge. "
  "It should therefore be used to schedule a full capacity check, not to retire cells by itself. Testing it on cells from another dataset and other temperatures is the next step.")

# ---------------- references
heading("", "References")
doc.paragraphs[-1].runs[0].text = "REFERENCES"
refs = [
 "C. R. Birkl, “Oxford Battery Degradation Dataset 1,” Univ. of Oxford, 2017, doi: 10.5287/bodleian:KO2kdmYGg.",
 "C. R. Birkl, “Diagnosis and prognosis of degradation in lithium-ion batteries,” Ph.D. dissertation, Dept. Eng. Sci., Univ. of Oxford, 2017.",
 "K. A. Severson et al., “Data-driven prediction of battery cycle life before capacity degradation,” Nature Energy, vol. 4, pp. 383–391, 2019.",
 "P. M. Attia et al., “Closed-loop optimization of fast-charging protocols for batteries with machine learning,” Nature, vol. 578, pp. 397–402, 2020.",
 "X. Hu, L. Xu, X. Lin, and M. Pecht, “Battery lifetime prognostics,” Joule, vol. 4, no. 2, pp. 310–346, 2020.",
 "H. Zou and T. Hastie, “Regularization and variable selection via the elastic net,” J. R. Stat. Soc. B, vol. 67, no. 2, pp. 301–320, 2005.",
 "P. Geurts, D. Ernst, and L. Wehenkel, “Extremely randomized trees,” Machine Learning, vol. 63, pp. 3–42, 2006.",
 "G. Ke et al., “LightGBM: a highly efficient gradient boosting decision tree,” in Advances in Neural Information Processing Systems 30, 2017, pp. 3146–3154.",
 "C. Chen, A. Liaw, and L. Breiman, “Using random forest to learn imbalanced data,” Dept. Statistics, Univ. of California, Berkeley, Tech. Rep. 666, 2004.",
 "D. Chicco and G. Jurman, “The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation,” BMC Genomics, vol. 21, art. 6, 2020.",
 "G. Lemaître, F. Nogueira, and C. K. Aridas, “Imbalanced-learn: a Python toolbox to tackle the curse of imbalanced datasets in machine learning,” J. Mach. Learn. Res., vol. 18, no. 17, pp. 1–5, 2017.",
 "F. Pedregosa et al., “Scikit-learn: machine learning in Python,” J. Mach. Learn. Res., vol. 12, pp. 2825–2830, 2011.",
 "D. R. Roberts et al., “Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure,” Ecography, vol. 40, pp. 913–929, 2017.",
 "D. E. Rumelhart, G. E. Hinton, and R. J. Williams, “Learning representations by back-propagating errors,” Nature, vol. 323, pp. 533–536, 1986.",
 "United Nations General Assembly, “Transforming our world: the 2030 Agenda for Sustainable Development,” A/RES/70/1, 2015.",
 "T. Hastie, R. Tibshirani, and J. Friedman, The Elements of Statistical Learning, 2nd ed. New York, NY, USA: Springer, 2009.",
 "C. R. Birkl, M. R. Roberts, E. McTurk, P. G. Bruce, and D. A. Howey, “Degradation diagnostics for lithium ion cells,” J. Power Sources, vol. 341, pp. 373–386, 2017.",
 "A. Saxena, J. Celaya, B. Saha, S. Saha, and K. Goebel, “Metrics for offline evaluation of prognostic performance,” Int. J. Prognostics Health Manag., vol. 1, no. 1, 2010.",
]
for i, r in enumerate(refs, 1):
    q = p(f"[{i}]  {r}", size=9, justify=False, after=1)
    q.paragraph_format.left_indent = Inches(0.28); q.paragraph_format.first_line_indent = Inches(-0.28)
out = HERE / "paper" / "COEN480_paper_versionB.docx"; doc.save(out); print("saved", out)
