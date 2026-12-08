#!/usr/bin/env python
"""Aggregate several run_uefids.py summaries into one ablation table.

    python compare_runs.py results/*/summary.json
    python compare_runs.py results/*/summary.json --merge          # combine runs of the same
                                                                   # dataset/preset/tag (e.g. seeds
                                                                   # 5009-5011 + 5012-5013)
    python compare_runs.py results/*/summary.json --merge --csv table.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd

COLS = [("acc", "Acc"), ("f1", "F1"), ("macro_f1", "MacroF1"), ("fpr", "FPR"),
        ("auroc", "AUROC"), ("fpr_at_95tpr", "FPR@95TPR"), ("ece_raw", "ECE raw"), ("ece_cal", "ECE cal"),
        ("stream_coverage", "Coverage"), ("stream_accepted_precision", "AccPrec"),
        ("stream_contamination_rate", "Contam"), ("stream_error_capture", "ErrCapture"),
        ("time_total_s", "Time(s)")]


def run_key(name):
    # name = <dataset>_<preset>[_<tag>]_<YYYYmmdd-HHMMSS>
    return name.rsplit("_", 1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("summaries", nargs="+")
    ap.add_argument("--merge", action="store_true", help="pool seeds of runs with the same dataset/preset/tag")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()

    groups = {}
    for f in a.summaries:
        s = json.loads(Path(f).read_text())
        key = run_key(s["name"]) if a.merge else s["name"]
        g = groups.setdefault(key, {"dataset": s["dataset"], "preset": s["preset"], "per_seed": []})
        g["per_seed"].extend(s["per_seed"])

    rows = []
    for key, g in groups.items():
        df = pd.DataFrame(g["per_seed"]).drop_duplicates(subset="seed", keep="last")
        num = df.drop(columns=["seed"]).select_dtypes("number")
        mean = num.mean()
        sd = num.std(ddof=1) if len(df) > 1 else num.std(ddof=0)
        row = {"run": key, "dataset": g["dataset"], "preset": g["preset"], "seeds": len(df),
               "seed_ids": ",".join(str(int(x)) for x in sorted(df["seed"]))}
        for k, label in COLS:
            if k in mean:
                row[label] = f"{mean[k]:.4f} ± {sd[k]:.4f}"
                row["_" + label] = mean[k]
        rows.append(row)
    df = pd.DataFrame(rows).sort_values(["dataset", "run"])
    for _, g in df.groupby("dataset"):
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
