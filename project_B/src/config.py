"""Settings for Version B: predicting whether a cell reaches end of life within the next HORIZON cycles."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
MAT = Path(os.environ.get("BATTERY_MAT", HERE.parent / "Oxford_Battery_Degradation_Dataset_1.mat"))
DATA, RES = HERE / "data", HERE / "results"
FIGS = RES / "figures"
for p in (DATA, RES, FIGS):
    p.mkdir(parents=True, exist_ok=True)

SEED = 2026                 # every random choice in this version
EOL = 0.80                  # end of life: capacity below 80 % of the cell's first measured capacity
HORIZON = 1500              # positive class: end of life reached within this many drive cycles
WINDOW_S = 300              # inputs use only the first 300 s (5 min) of the 1C discharge
T_POINTS = [10, 30, 60, 120, 180, 240, 300]   # seconds at which voltage is read
OUTLIER_TOL = 0.03          # a test is an outlier if its capacity is >3 points from the median of its neighbours
N_TEST = 2                  # cells held out for the final test

STATE = [f"V_{t}s" for t in T_POINTS] + ["V_mean", "drop_10s", "T_rise"]
TREND = ["dV_60s", "dV_mean", "d_drop"]           # change since the cell's previous test, per 100 cycles
FEATURES = STATE + TREND
POS_NAME, NEG_NAME = "EoL within 1500 cycles", "More than 1500 cycles left"
