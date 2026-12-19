"""B1. Build the modelling table.

Row     : one 1C characterisation discharge of one cell (except the first, which has no previous test).
Inputs  : first 300 s of that discharge, plus the change since the cell's previous test.
Target  : 1 if the cell's capacity first falls below 80 % within the next 1500 drive cycles, else 0.
Rows already past end of life, outlier tests and rows whose future is not observed (censored) are removed.
"""
import numpy as np, pandas as pd, scipy.io as sio
from config import *

def read_tests():
    raw = sio.loadmat(MAT, squeeze_me=True, struct_as_record=False)
    out = []
    for k in range(1, 9):
        cell = raw[f"Cell{k}"]
        for name in cell._fieldnames:
            dc = getattr(cell, name).C1dc
            secs = (np.asarray(dc.t, float) - dc.t[0]) * 86400   # stored as datenum (days)
            volt, temp = np.asarray(dc.v, float), np.asarray(dc.T, float)
            removed = np.maximum.accumulate(-np.asarray(dc.q, float))
            w = secs <= WINDOW_S
            r = {"cell": k, "cycle": int(name[3:]), "capacity": removed[-1]}
            for t in T_POINTS:
                r[f"V_{t}s"] = np.interp(t, secs, volt)
            r["V_mean"] = volt[w].mean()
            r["drop_10s"] = volt[0] - r["V_10s"]
            r["T_rise"] = temp[w].max() - temp[w][0]
            r["mAh_in_window"] = removed[w][-1]
            out.append(r)
    return pd.DataFrame(out).sort_values(["cell", "cycle"]).reset_index(drop=True)

def flag_outliers(g):
    s = g.capacity / g.capacity.iloc[0]
    med = s.rolling(5, center=True, min_periods=2).median()
    return (s - med).abs() > OUTLIER_TOL

def build(tests):
    rows, log = [], []
    for k, g in tests.groupby("cell"):
        g = g.copy(); g["retained"] = g.capacity / g.capacity.iloc[0]
        g["outlier"] = flag_outliers(g)
        clean = g[~g.outlier].copy()
        below = clean[clean.retained < EOL]
        eol = below.cycle.min() if len(below) else np.nan
        last = clean.cycle.max()
        # change since previous (clean) test, scaled per 100 cycles
        gap = clean.cycle.diff() / 100
        clean["dV_60s"] = clean["V_60s"].diff() / gap
        clean["dV_mean"] = clean["V_mean"].diff() / gap
        clean["d_drop"] = clean["drop_10s"].diff() / gap
        clean["eol_cycle"] = eol
        clean["to_eol"] = eol - clean.cycle
        pre = clean[clean.cycle.diff().notna() & (clean.retained >= EOL)]
        if np.isnan(eol):            # never crossed: label only where 1500 more cycles were observed
            known = pre.cycle + HORIZON <= last
            pre = pre[known].assign(y=0)
        else:
            pre = pre.assign(y=(pre.to_eol <= HORIZON).astype(int))
        log.append({"cell": k, "tests": len(g), "outliers": int(g.outlier.sum()),
                    "outlier_cycles": g.cycle[g.outlier].tolist(), "eol_cycle": eol, "last_cycle": last,
                    "rows_kept": len(pre), "positives": int(pre.y.sum())})
        rows.append(pre)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(log)

if __name__ == "__main__":
    tests = read_tests(); tests.to_csv(DATA / "all_tests.csv", index=False)
    table, log = build(tests)
    table.to_csv(DATA / "model_table.csv", index=False); log.to_csv(RES / "preprocessing_log.csv", index=False)
    print(log.to_string()); print("\nrows", len(table), "| positives", int(table.y.sum()), "| negatives", int((1 - table.y).sum()))
    print("charge removed in 300 s window: %.1f +- %.1f mAh" % (tests.mAh_in_window.mean(), tests.mAh_in_window.std()))
