# Version B: presentation and video notes

Every figure here comes from `results/` (seed 2026). Speak from these notes in your own words; don't read them out.

## Poster presentation, about 5 minutes

Walk the poster left to right. Each speaker takes one column (four speakers). With three speakers, one person takes columns 3 and 4.

**Column 1 (panels 01 and 02).** Start with the problem. A maintenance planner doesn't need today's capacity as much as a warning that a cell is about to wear out. Our question: from a five-minute discharge test, will this cell fall below 80% within the next 1,500 drive cycles? Point to the cell 8 chart: the orange dots are the tests labelled "yes". Tests after the cell has already crossed 80% are dropped, because the question no longer applies to them.

**Column 2 (panels 03, 04 and 05).** Go down the funnel. We start with 519 tests. Two are outliers: cell 2 read 68% once between readings of about 76%, and cell 5's last test dropped from 82% to 62%. We also drop each cell's first test (it has no earlier test to compare with), tests past end of life, and cell 5's final 1,500 cycles. Without its outlier, cell 5 never reaches 80%, so we don't know those labels. That leaves 400 rows, 97 of them "yes". Cells 4 and 8 are the test set. We tuned on the other six and then rotated through all 28 pairs of cells. Name the eight classifiers in one breath and give one reason for each literature model.

**Column 3 (panel 06).** This chart is the main result. The orange markers are the main test pair, where k-NN looked best at 0.93. The dots are all 28 pairs, and there k-NN averages only 0.76. The elastic net was chosen in advance by its training-CV score, and it had the best average, 0.80. On the test cells every model caught all 27 warnings, so the only difference between them was false alarms.

**Column 4 (panels 07 and 08).** Point at the curve. The probability stays near zero until about 3,000 cycles before end of life and is near 1 inside the horizon. All 13 false alarms came 1,600 to 2,500 cycles out, so they were early, not random. Then explain the failure pattern across all pairs: the slow-fading cell 7 caused most false alarms, and cells 2 and 6, which dropped suddenly, caused most misses. The voltage shows how worn a cell is, not how fast it is fading. Close with the recommendation and its limit: use it to schedule a capacity check, not to retire cells by itself.

### Likely questions
- *Why MCC?* Only a quarter of rows are positive. Accuracy would reward never warning; MCC uses all four cells of the confusion matrix.
- *Why did you pick a model with a lower test score than k-NN?* The rule was fixed before testing, and across 28 pairs the elastic net was better and more stable. One pair of test cells is too few to rank models.
- *Isn't using the next 1,500 cycles of data cheating?* The future is used only to make labels. The inputs come from the five-minute test and the previous test, both available on the day.
- *Why remove cell 5's last 1,500 cycles?* We don't know whether it crossed 80% after testing stopped, so any label there would be a guess.
- *Did the trend inputs help?* A little: MCC went from 0.77 to 0.80. On their own they were weak (0.18), because changes 100 cycles apart are small next to measurement noise.
- *What would you add next?* An input that captures the rate of fade, to catch sudden drops like cells 2 and 6.

## Individual video, 3 to 5 minutes

| Minute | What to cover |
|---|---|
| 0:00–0:45 | Question and headline: "a five-minute test flags cells that will wear out within 1,500 cycles; the elastic net caught all 27 warnings on the test cells". |
| 0:45–1:15 | Exactly what you did yourself. |
| 1:15–3:30 | Your code: input, what it does, output. Zoom the editor so the code is readable. |
| 3:30–4:30 | One output and how it changed the group's thinking. |
| 4:30–5:00 | One limitation, then stop. |

### Code to show (pick the part you wrote)

1. **Labels and cleaning**, `src/prepare.py`. Input: the `.mat` file. Show `read_tests` (line 11), including the conversion from day-based timestamps to seconds; `flag_outliers` (line 32), which compares each test with the median of its neighbours; and the censoring rule (around line 56). Output: run it and show the printed log table, which lists the two outliers, each cell's end-of-life cycle and the 400 rows kept.
2. **Evaluation design**, `src/evaluate.py`. Input: `data/model_table.csv`. Show the eligible pairs (line 25) and the seeded draw, the tuning loop with `LeaveOneGroupOut`, and the 28-pair stress test (line 52). Output: `results/all_pairs_summary.csv`. Explain why one test pair was not enough.
3. **Models**, `src/classifiers.py`. Input: the 13 inputs. Show the `CLASSIFIERS` list (line 16) and why each literature model is there, for example class weighting and the balanced random forest for the rare positive class. Output: Table I in the paper.
4. **Figures and poster**, `src/plots.py` and `src/make_poster.py`. Input: the results files. Show that every number on the poster is read from the results, so rerunning `pipeline.py` regenerates it. Output: the lead-time chart.

### Outputs that informed the conclusion (choose one)
- **All-pairs chart** (`b2_mcc_all_pairs.png`): it reversed the test-pair ranking and is why we trusted the rule chosen in advance.
- **Lead-time chart** (`b3_lead_time.png`): it showed that the false alarms were early warnings, which changed how we judged them.
- **Per-cell error table** (Table II in the paper): it showed what the model cannot see, sudden drops, which became our main limitation.
