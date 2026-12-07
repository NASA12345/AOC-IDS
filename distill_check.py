#!/usr/bin/env python
"""
distill_check.py -- does a supervised "student" trained on TRUSTED pseudo-labels
beat the AOC-IDS detector?  CPU only, minutes, no network training.

Inputs: a stream log written by `run_uefids.py ... --log_samples` (it records, for
every stream sample, its row index, the network's pseudo-label, the triage action,
and -- for evaluation only -- the true label).

    python distill_check.py --dataset unsw --samples results/unsw_full_diag3_*/samples_seed5009.csv.gz
    python distill_check.py --dataset unsw --samples <csv.gz> --override 0.96 --model lgbm

Variants (all evaluated on the official TEST csv):
  A  seed only            : labelled seed (true labels), no stream
  B  seed + all stream    : every stream sample with the network's pseudo-label
                            (= unconditional self-labelling, like the baseline)
  C  seed + ACCEPTED      : only triage-accepted stream samples          (ours)
  C+ seed + ACCEPTED, override-corrected labels                          (ours)
  E  seed + all stream, override-corrected labels
  O  oracle               : every training row with its TRUE label (upper bound)
True stream labels are used only to report label precision and for the oracle row.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_pipeline import load_raw  # noqa: E402


def make_model(kind, seed):
    if kind == "lgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8,
                                  subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=-1)
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)
    if kind == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=seed)
    raise ValueError(kind)


def metrics(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {"acc": accuracy_score(y, p), "f1": f1_score(y, p, zero_division=0),
            "macro_f1": f1_score(y, p, average="macro", zero_division=0),
            "fpr": fp / max(fp + tn, 1), "fnr": fn / max(fn + tp, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="unsw", choices=["unsw", "nsl"])
    ap.add_argument("--samples", required=True, help="samples_seed*.csv.gz from a --log_samples run (glob ok)")
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--override", type=float, default=0.96, help="novelty override theta for C+/E (0 = skip)")
    ap.add_argument("--model", default="lgbm", choices=["lgbm", "rf", "hgb"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()

    files = sorted(glob.glob(a.samples))
    if not files:
        raise SystemExit(f"no file matches {a.samples}")
    d = pd.read_csv(files[0])
    raw = load_raw(a.dataset, a.root)
    X, y, Xt, yt = raw.x_train, raw.y_train, raw.x_test, raw.y_test

    s_idx = d["stream_index"].to_numpy()
    seed_rows = np.setdiff1d(np.arange(len(y)), s_idx)          # labelled seed (+ calibration split)
    pred = d["pred"].to_numpy()
    acc_mask = (d["action"] == "ACCEPT").to_numpy()
    ovr = pred.copy()
    if a.override > 0 and "novelty" in d:
        ovr[(pred == 0) & (d["novelty"].to_numpy() > a.override)] = 1
    y_stream_true = y[s_idx]

    variants = {
        "A  seed only": (seed_rows, y[seed_rows], None),
        "B  seed + all stream (network labels)": (np.r_[seed_rows, s_idx], np.r_[y[seed_rows], pred], pred == y_stream_true),
        "C  seed + ACCEPTED (triage)": (np.r_[seed_rows, s_idx[acc_mask]], np.r_[y[seed_rows], pred[acc_mask]],
                                        (pred == y_stream_true)[acc_mask]),
    }
    if a.override > 0 and "novelty" in d:
        variants["C+ seed + ACCEPTED, override labels"] = (np.r_[seed_rows, s_idx[acc_mask]],
                                                          np.r_[y[seed_rows], ovr[acc_mask]],
                                                          (ovr == y_stream_true)[acc_mask])
        variants["E  seed + all stream, override labels"] = (np.r_[seed_rows, s_idx], np.r_[y[seed_rows], ovr],
                                                            ovr == y_stream_true)
    variants["O  oracle: all train, TRUE labels"] = (np.arange(len(y)), y, None)

    print(f"dataset={a.dataset} model={a.model} seed rows={len(seed_rows)} stream={len(s_idx)} "
          f"accepted={acc_mask.sum()} ({acc_mask.mean():.1%})  log={files[0]}")
    rows = []
    for name, (r, lab, ok) in variants.items():
        t0 = time.time()
        m = make_model(a.model, a.seed).fit(X[r], lab)
        res = metrics(yt, m.predict(Xt))
        res.update(variant=name, n_train=len(r),
                   stream_label_precision=float(np.mean(ok)) if ok is not None and len(ok) else np.nan,
                   fit_s=round(time.time() - t0, 1))
        rows.append(res)
        print(f"  {name:42s} acc={res['acc']:.4f} f1={res['f1']:.4f} fpr={res['fpr']:.4f} "
              f"(train n={len(r)}, label prec={res['stream_label_precision']:.4f})")
    out = pd.DataFrame(rows)[["variant", "n_train", "stream_label_precision", "acc", "f1", "macro_f1", "fpr", "fnr", "fit_s"]]
    print("\n" + out.round(4).to_string(index=False))
    print("\nReference (5 seeds, same test csv): AOC-IDS baseline acc 0.8983 / F1 0.9035; "
          "full+override acc 0.8949 / F1 0.9041")
    if a.csv:
        out.to_csv(a.csv, index=False)


if __name__ == "__main__":
    main()
