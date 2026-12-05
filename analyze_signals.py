#!/usr/bin/env python
"""
analyze_signals.py -- which trust signal actually predicts a WRONG pseudo-label?

Uses the per-sample stream log written by `run_uefids.py --log_samples`.
The stream comes from the TRAINING CSV, so tuning thresholds on it is
tuning on training data (the test set is never touched).

    python analyze_signals.py results/unsw_full_<...>/samples_seed5009.csv.gz
    python analyze_signals.py <csv.gz> --target_precision 0.95

Prints:
  1. AUROC of each signal for detecting pseudo-label errors (0.5 = useless)
  2. Precision / coverage if you accepted by that signal alone
  3. What the current fuzzy triage did, per rule and per true class
  4. Suggested membership breakpoints for the target precision
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# signal -> transform so that HIGHER = MORE LIKELY WRONG
RISK_SIGNALS = {
    "1-conf": lambda d: 1 - d["conf"],
    "entropy": lambda d: d["entropy"],
    "1-credibility": lambda d: 1 - d["credibility"],
    "disagree(Δ_ED)": lambda d: d["disagree"],
    "novelty": lambda d: d["novelty"],
    "1-agree_pct": lambda d: 1 - d["agree_pct"],
    "fuzzy risk R": lambda d: d["risk"],
}


def auroc(err, score):
    s = pd.Series(score).fillna(0).to_numpy()
    if err.all() or (~err).all() or np.allclose(s, s[0]):
        return np.nan
    return roc_auc_score(err, s)


def prec_at_cov(err, score, covs=(0.3, 0.5, 0.6, 0.7, 0.8, 0.9)):
    order = np.argsort(pd.Series(score).fillna(0).to_numpy(), kind="stable")  # lowest risk first
    out = {}
    for c in covs:
        k = max(1, int(c * len(order)))
        out[f"prec@{int(c * 100)}%"] = 1 - err[order[:k]].mean()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples", nargs="+")
    ap.add_argument("--target_precision", type=float, default=0.95)
    ap.add_argument("--rounds", default=None, help="e.g. 0:20 to analyse only early rounds")
    a = ap.parse_args()
    d = pd.concat([pd.read_csv(f) for f in a.samples], ignore_index=True)
    if a.rounds:
        lo, hi = map(int, a.rounds.split(":"))
        d = d[(d["round"] >= lo) & (d["round"] < hi)]
    if "conf" not in d:
        raise SystemExit("This log has no trust signals (baseline run?). Use a trust preset with --log_samples.")
    err = (d["pred"] != d["y_true"]).to_numpy()
    print(f"samples={len(d)}  pseudo-label accuracy={1 - err.mean():.4f}  (random acceptance gives this precision)\n")

    print("1) How well does each signal flag WRONG pseudo-labels?  (AUROC, 0.5 = useless, 1.0 = perfect)")
    rows = []
    for name, f in RISK_SIGNALS.items():
        if name == "1-agree_pct" and d["agreement"].isna().all():
            continue
        s = f(d)
        r = {"signal": name, "AUROC_all": auroc(err, s)}
        for cls, lab in ((0, "pred_normal"), (1, "pred_attack")):
            m = (d["pred"] == cls).to_numpy()
            r[f"AUROC_{lab}"] = auroc(err[m], s[m]) if m.any() else np.nan
        r.update(prec_at_cov(err, s))
        rows.append(r)
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    print("\n2) What the current triage did")
    acc = d["action"] == "ACCEPT"
    print(f"coverage={acc.mean():.4f}  accepted precision={1 - err[acc.to_numpy()].mean():.4f}  "
          f"error capture={(err & ~acc.to_numpy()).sum() / max(err.sum(), 1):.4f}  "
          f"(random hold-out of same size would capture {1 - acc.mean():.4f})")
    by_rule = d.assign(correct=~err).groupby("rule").agg(n=("rule", "size"), share=("rule", lambda x: len(x) / len(d)),
                                                         precision=("correct", "mean"))
    print(by_rule.round(4).to_string())
    print("\naccept rate by TRUE class:", {("normal" if k == 0 else "attack"): round(v, 4)
                                          for k, v in d.assign(a=acc).groupby("y_true")["a"].mean().items()})
    print("accept rate by PRED class:", {("normal" if k == 0 else "attack"): round(v, 4)
                                          for k, v in d.assign(a=acc).groupby("pred")["a"].mean().items()})

    print(f"\n3) Suggested breakpoints for accepted precision >= {a.target_precision}")
    conf = d["conf"].to_numpy()
    best = None
    for thr in np.unique(np.quantile(conf, np.linspace(0.0, 0.95, 96))):
        m = conf >= thr
        if m.sum() < 50:
            continue
        p = 1 - err[m].mean()
        if p >= a.target_precision:
            best = (thr, m.mean(), p)
            break
    if best:
        thr, cov, p = best
        lo = max(0.5, thr - 0.05)
        print(f"  confidence alone: conf >= {thr:.4f} gives coverage {cov:.3f}, precision {p:.4f}")
        print(f"  -> try  --conf_high {lo:.3f} {thr:.3f}")
    else:
        print("  confidence alone never reaches the target precision; combine signals or lower the target.")
    for name, col, hi_bad in (("disagree", "disagree", True), ("novelty", "novelty", True)):
        if col in d:
            for q in (0.8, 0.9, 0.95):
                t = d[col].quantile(q)
                m = d[col] <= t
                print(f"  {name} <= {t:.3f} (q{int(q * 100)}): precision {1 - err[m.to_numpy()].mean():.4f}, "
                      f"keeps {m.mean():.3f}")
    print("\nRule of thumb: drop/loosen any signal whose AUROC is below ~0.6. Tighten the strongest one "
          "until accepted precision reaches the target at the highest coverage.")


if __name__ == "__main__":
    main()
