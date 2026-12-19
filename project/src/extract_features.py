"""Step 1: read the .mat file and build one row per (cell, characterisation point).

One observation = one 1C discharge characterisation test of one cell after N drive cycles.
Inputs  : computed only from the first WINDOW_MAH mAh of that discharge (first ~8 minutes).
Label   : retained capacity = full-discharge capacity / that cell's first full-discharge capacity.
          The full-discharge capacity is used ONLY to build the label and is never an input.
"""
import numpy as np, pandas as pd, scipy.io as sio
from common import *

def load_cells(path=MAT_FILE):
    return sio.loadmat(path, squeeze_me=True, struct_as_record=False)

def build_table(S):
    rows, diag = [], []
    for c in range(1, 9):
        cell = S[f"Cell{c}"]
        names = list(cell._fieldnames)
        cap, recs = [], []
        for n in names:
            d = cell.__getattribute__(n).C1dc
            # NOTE: 't' is stored as a MATLAB datenum (days), not seconds as the Readme says.
            t = (np.asarray(d.t, float) - d.t[0]) * 86400.0
            v, q, T = (np.asarray(getattr(d, k), float) for k in "vqT")
            qd = np.maximum.accumulate(-q)                    # discharged charge, mAh, non-decreasing
            cap.append(qd[-1])
            m = qd <= WINDOW_MAH
            tw, vw, qw, Tw = t[m], v[m], qd[m], T[m]
            f = {"cell": c, "cycle": int(n[3:]), "n_samples": len(t), "duration_s": t[-1]}
            f["v0"] = vw[0]
            for g in Q_GRID:
                f[f"v_q{g}"] = np.interp(g, qd, v)
            f["dv_0_10"] = f["v0"] - f["v_q10"]
            sel = (qw >= 20) & (qw <= WINDOW_MAH)
            f["slope_20_100"] = np.polyfit(qw[sel], vw[sel], 1)[0]
            f["T_mean"] = Tw.mean()
            f["T_rise"] = Tw[-1] - Tw[0]
            f["I_window_mA"] = 3600 * (qw[-1] - qw[0]) / (tw[-1] - tw[0])   # sanity check only
            f["capacity_mAh"] = qd[-1]
            recs.append(f)
        q0 = cap[0]
        for f in recs:
            f["soh"] = f["capacity_mAh"] / q0
            f["Q0_mAh"] = q0
        rows += recs
    df = pd.DataFrame(rows)
    df["label"] = sum((df.soh < t).astype(int) for t in SOH_THRESHOLDS)
    df["label_name"] = df.label.map(dict(enumerate(CLASS_NAMES)))
    return df

if __name__ == "__main__":
    df = build_table(load_cells())
    df.to_csv(DATA_DIR / "features.csv", index=False)
    print(df.groupby("cell").agg(n=("cycle", "size"), last_cycle=("cycle", "max"), Q0=("Q0_mAh", "first"),
                                 min_soh=("soh", "min")).round(3))
    print("\nClass counts:\n", df.label_name.value_counts().reindex(CLASS_NAMES))
    print("\nCell x class:\n", pd.crosstab(df.cell, df.label))
    print("\nmean window current (mA): %.1f +- %.1f" % (df.I_window_mA.mean(), df.I_window_mA.std()))
    print("NaNs:", int(df.isna().sum().sum()), "| rows:", len(df))
