#!/usr/bin/env python
"""Aggregate several run_uefids.py summaries into one ablation table.

    python compare_runs.py results/*/summary.json
    python compare_runs.py results/*/summary.json --csv ablation.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd

COLS = [("acc", "Acc"), ("f1", "F1"), ("macro_f1", "MacroF1"), ("fpr", "FPR"),
        ("ece_raw", "ECE raw"), ("ece_cal", "ECE cal"),
        ("stream_coverage", "Coverage"), ("stream_accepted_precision", "AccPrec"),
        ("stream_contamination_rate", "Contam"), ("stream_error_capture", "ErrCapture"),
        ("time_total_s", "Time(s)")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("summaries", nargs="+")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    rows = []
    for f in a.summaries:
        s = json.loads(Path(f).read_text())
        row = {"run": s["name"], "dataset": s["dataset"], "preset": s["preset"], "seeds": s["n_seeds"]}
        for k, label in COLS:
            if k in s["mean"]:
                row[label] = f"{s['mean'][k]:.4f} ± {s['sd'].get(k, 0):.4f}"
                row["_" + label] = s["mean"][k]
        rows.append(row)
    df = pd.DataFrame(rows).sort_values(["dataset", "preset"])
    # online overhead of each run vs the baseline run of the same dataset
    for ds, g in df.groupby("dataset"):
        base = g[g.preset == "baseline"]
        if len(base) and "_Time(s)" in df:
            t0 = base["_Time(s)"].iloc[0]
            df.loc[g.index, "Overhead vs baseline"] = ((g["_Time(s)"] / t0 - 1) * 100).map("{:+.1f}%".format)
    show = df[[c for c in df.columns if not c.startswith("_")]]
    with pd.option_context("display.max_columns", None, "display.width", 250):
        print(show.to_string(index=False))
    if a.csv:
        show.to_csv(a.csv, index=False)


if __name__ == "__main__":
    main()
