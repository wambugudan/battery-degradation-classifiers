"""Shared settings for the COEN 480 battery-degradation project."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Data location: override with the BATTERY_MAT environment variable if needed.
MAT_FILE = Path(os.environ.get("BATTERY_MAT", ROOT.parent / "Oxford_Battery_Degradation_Dataset_1.mat"))
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
FIG_DIR = RES_DIR / "figures"
for d in (DATA_DIR, RES_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42                       # global random seed (splits, models, bootstraps)
GROUP_SIZE = 2                  # students in the group: the brief requires 2 x GROUP_SIZE classifiers (half from class, half from the literature)
N_TEST_CELLS = 3                # cells held out for the final test
WINDOW_MAH = 100.0              # early-discharge window (mAh) used for inputs (~13.5 % of 740 mAh)
Q_GRID = [5, 10, 20, 40, 60, 80, 100]   # charge points (mAh) at which voltage is sampled
SOH_THRESHOLDS = (0.90, 0.80)   # class boundaries on retained capacity
CLASS_NAMES = ["Healthy (>=90%)", "Aged (80-90%)", "End-of-life (<80%)"]

# Feature groups (used for ablation)
VOLT_FEATS = ["v0"] + [f"v_q{q}" for q in Q_GRID]
SHAPE_FEATS = ["dv_0_10", "slope_20_100"]
TEMP_FEATS = ["T_mean", "T_rise"]
ALL_FEATS = VOLT_FEATS + SHAPE_FEATS + TEMP_FEATS

# Classifier recommended in the paper (chosen from the leave-one-cell-out stability results; see paper Sec. 4).
RECOMMENDED = "Random forest"
