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

Two evaluations are printed:
  OFFICIAL : train on seed + whole stream, score on the official test CSV
             (UNSW's official test set is distribution-shifted; there even the
             TRUE-label oracle scores below noisy labels, so it cannot measure
             the value of label quality)
  IN-DIST  : train on seed + FIRST half of the stream, score on the SECOND half
             (true labels), i.e. unseen data from the training distribution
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

    rnd = d["round"].to_numpy() if "round" in d else np.arange(len(d))
    first = rnd < np.median(rnd)

    def build(mask):
        v = {
            "A  seed only": (seed_rows, y[seed_rows], None),
            "B  seed + stream (network labels)": (np.r_[seed_rows, s_idx[mask]], np.r_[y[seed_rows], pred[mask]],
                                                   (pred == y_stream_true)[mask]),
            "C  seed + ACCEPTED (triage)": (np.r_[seed_rows, s_idx[mask & acc_mask]],
                                            np.r_[y[seed_rows], pred[mask & acc_mask]],
                                            (pred == y_stream_true)[mask & acc_mask]),
        }
        if a.override > 0 and "novelty" in d:
            v["C+ seed + ACCEPTED, override labels"] = (np.r_[seed_rows, s_idx[mask & acc_mask]],
                                                       np.r_[y[seed_rows], ovr[mask & acc_mask]],
                                                       (ovr == y_stream_true)[mask & acc_mask])
        v["O  oracle: seed + stream, TRUE labels"] = (np.r_[seed_rows, s_idx[mask]], np.r_[y[seed_rows], y_stream_true[mask]], None)
        return v

    passes = [("OFFICIAL test csv", build(np.ones(len(s_idx), bool)), Xt, yt),
              ("IN-DIST (2nd half of stream)", build(first), X[s_idx[~first]], y_stream_true[~first])]
    net_indist = (pred[~first] == y_stream_true[~first]).mean()
    print(f"dataset={a.dataset} model={a.model} seed rows={len(seed_rows)} stream={len(s_idx)} "
          f"accepted={acc_mask.sum()} ({acc_mask.mean():.1%})  log={files[0]}")
    rows = []
    for pname, vs, Xe, ye in passes:
        print(f"\n== {pname} ==")
        for name, (r, lab, ok) in vs.items():
            t0 = time.time()
            m = make_model(a.model, a.seed).fit(X[r], lab)
            res = metrics(ye, m.predict(Xe))
            res.update(eval=pname, variant=name, n_train=len(r),
                       stream_label_precision=float(np.mean(ok)) if ok is not None and len(ok) else np.nan,
                       fit_s=round(time.time() - t0, 1))
            rows.append(res)
            print(f"  {name:40s} acc={res['acc']:.4f} f1={res['f1']:.4f} fpr={res['fpr']:.4f} "
                  f"(train n={len(r)}, label prec={res['stream_label_precision']:.4f})")
    out = pd.DataFrame(rows)[["eval", "variant", "n_train", "stream_label_precision", "acc", "f1", "macro_f1", "fpr", "fnr", "fit_s"]]
    print("\n" + out.round(4).to_string(index=False))
    print(f"\nReference: the online network's own accuracy on the same in-dist half = {net_indist:.4f}; "
          "official test (5 seeds): AOC-IDS baseline acc 0.8983 / F1 0.9035")
    if a.csv:
        out.to_csv(a.csv, index=False)


if __name__ == "__main__":
    main()
