#!/usr/bin/env python
"""
analyze_signals.py -- which trust signal predicts a WRONG pseudo-label, and
which triage thresholds give the best precision/coverage trade-off.

Uses the per-sample stream log from `run_uefids.py --log_samples`. The stream is
drawn from the TRAINING CSV, so tuning on it is tuning on training data; the
test set is never touched.

    python analyze_signals.py <samples_seed5009.csv.gz>                 # diagnostics
    python analyze_signals.py <csv.gz> --search --target_precision 0.95 # + offline grid search

The search replays the fuzzy triage on the LOGGED signals for ~2000 threshold
combinations (about a minute). The signals were produced by a model trained under
the old policy, so confirm the chosen flags with one real run.
"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trust_layer import ACCEPT, FuzzyConfig, FuzzyTriage  # noqa: E402


def auroc(err, score):
    s = pd.Series(score).fillna(0).to_numpy()
    if len(err) == 0 or err.all() or (~err).all() or np.allclose(s, s[0]):
        return np.nan
    return roc_auc_score(err, s)


def prec_at_cov(err, score, covs=(0.3, 0.5, 0.6, 0.7, 0.8, 0.9)):
    order = np.argsort(pd.Series(score).fillna(0).to_numpy(), kind="stable")  # lowest risk first
    return {f"prec@{int(c * 100)}%": 1 - err[order[:max(1, int(c * len(order)))]].mean() for c in covs}


def diagnostics(d, err):
    pred = d["pred"].to_numpy()
    nov = d["novelty"].to_numpy()
    signals = {
        "1-conf": 1 - d["conf"],
        "1-credibility": 1 - d["credibility"],
        "disagree(Δ_ED)": d["disagree"],
        "novelty (class-blind)": d["novelty"],
        "novelty (class-aware)": pd.Series(np.where(pred == 1, 1 - nov, nov)),
    }
    if not d["agreement"].isna().all():
        signals["1-agree_pct"] = 1 - d["agree_pct"]
    signals["fuzzy risk R (logged)"] = d["risk"]
    rows = []
    for name, s in signals.items():
        s = pd.Series(np.asarray(s))
        r = {"signal": name, "AUROC_all": auroc(err, s)}
        for cls, lab in ((0, "pred_normal"), (1, "pred_attack")):
            m = pred == cls
            r[f"AUROC_{lab}"] = auroc(err[m], s[m])
        r.update(prec_at_cov(err, s))
        rows.append(r)
    print("1) Error-detection power (AUROC; 0.5 = useless, <0.5 = inverted)")
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    print("\n2) Novelty percentile quantiles (sets --novelty_high / --novelty_low_attack)")
    q = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9]
    for cls, lab in ((0, "pred NORMAL"), (1, "pred ATTACK")):
        for ok, tag in ((False, "correct"), (True, "WRONG  ")):
            m = (pred == cls) & (err == ok)
            if m.sum():
                print(f"   {lab} {tag} n={m.sum():6d}  " + "  ".join(f"q{int(x*100)}={np.quantile(nov[m], x):.3f}" for x in q))

    print("\n3) What the logged triage did")
    acc = (d["action"] == "ACCEPT").to_numpy()
    print(f"   coverage={acc.mean():.4f} accepted precision={1 - err[acc].mean():.4f} "
          f"error capture={(err & ~acc).sum() / max(err.sum(), 1):.4f} (random would be {1 - acc.mean():.4f})")
    by_rule = d.assign(correct=~err).groupby("rule").agg(n=("rule", "size"), precision=("correct", "mean"))
    by_rule["share"] = by_rule["n"] / len(d)
    print(by_rule.round(4).to_string())


def override_report(d, err):
    """Decision-level use of label-aware novelty: a NORMAL verdict whose latent
    position is far outside the normal cloud is re-labelled ATTACK."""
    from sklearn.metrics import f1_score
    pred = d["pred"].to_numpy()
    y = d["y_true"].to_numpy()
    nov = d["novelty"].to_numpy()
    rnd = d["round"].to_numpy()
    half = rnd < np.median(rnd)

    def stats(p, m):
        yy, pp = y[m], p[m]
        fpr = ((pp == 1) & (yy == 0)).sum() / max((yy == 0).sum(), 1)
        return (pp == yy).mean(), f1_score(yy, pp, zero_division=0), fpr

    print("\n5) Novelty override on the stream (pred NORMAL & novelty > theta -> ATTACK)")
    rows = []
    for th in [None, 0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99]:
        p = pred.copy()
        if th is not None:
            flip = (pred == 0) & (nov > th)
            p[flip] = 1
            n_flip, flip_prec = int(flip.sum()), (y[flip] == 1).mean() if flip.any() else np.nan
        else:
            n_flip, flip_prec = 0, np.nan
        a, f, fpr = stats(p, np.ones(len(p), bool))
        a1, f1h, _ = stats(p, half)
        a2, f2h, _ = stats(p, ~half)
        rows.append({"theta": "off" if th is None else th, "acc": a, "f1": f, "fpr": fpr, "flipped": n_flip,
                     "flip_precision": flip_prec, "acc_1st_half": a1, "acc_2nd_half": a2})
    r = pd.DataFrame(rows)
    print(r.round(4).to_string(index=False))
    best = r.iloc[1:].sort_values("acc", ascending=False).iloc[0]
    print(f"   best theta by stream accuracy: {best.theta}  (acc {r.acc.iloc[0]:.4f} -> {best.acc:.4f}); "
          f"choose a theta that is good in BOTH halves, then run with --novelty_override <theta>")


def simulate(d, cfg):
    t = FuzzyTriage(cfg)
    out = t(d["conf"].to_numpy(), d["D_t"].to_numpy(), d["novelty"].to_numpy(),
            d["agree_pct"].to_numpy(), d["disagree"].to_numpy(), gate="fuzzy", pred=d["pred"].to_numpy())
    return out["action"] == ACCEPT


def ramp(th, width=0.05):
    return (max(0.0, th - width), th)


def search(d, err, target, top):
    pred = d["pred"].to_numpy()
    y = d["y_true"].to_numpy()
    xai = not d["agreement"].isna().all()
    grid = {
        "conf_high": [ramp(t) for t in (0.80, 0.85, 0.89, 0.93, 0.97)],
        "conf_high_attack": [(0.0, 0.01), ramp(0.80), ramp(0.89), ramp(0.97)],
        "novelty_high": [(0.90, 0.99), (0.95, 0.995), (0.98, 0.999)],
        "novelty_low_attack": [(0.50, 0.80), (0.80, 0.95), (0.90, 0.99), (0.95, 0.995)],
        "agree_high": [(0.0, 0.001), (0.05, 0.20), (0.10, 0.40), (0.20, 0.50)] if xai else [(0.0, 0.001)],
        "r_max": [0.5, 0.6, 0.7],
    }
    keys = list(grid)
    rows = []
    for vals in itertools.product(*grid.values()):
        kw = dict(zip(keys, vals))
        acc = simulate(d, FuzzyConfig(**kw))
        if acc.sum() < 100:
            continue
        rows.append({**{k: kw[k] for k in keys}, "coverage": acc.mean(), "precision": 1 - err[acc].mean(),
                     "err_capture": (err & ~acc).sum() / max(err.sum(), 1),
                     "acc_true_normal": acc[y == 0].mean(), "acc_true_attack": acc[y == 1].mean(),
                     "acc_pred_attack": acc[pred == 1].mean()})
    res = pd.DataFrame(rows)
    ok = res[res.precision >= target].sort_values(["coverage", "precision"], ascending=False)
    print(f"\n4) Offline search: {len(res)} configs, {len(ok)} reach precision >= {target}")
    if ok.empty:
        print("   none reach the target; best precision configs:")
        ok = res.sort_values("precision", ascending=False)
    show = ok.head(top).copy()
    for c in ("coverage", "precision", "err_capture", "acc_true_normal", "acc_true_attack", "acc_pred_attack"):
        show[c] = show[c].round(4)
    print(show.to_string(index=False))
    f = lambda t: f"{t[0]:g} {t[1]:g}"

    def report(tag, b):
        flags = (f"--conf_high {f(b.conf_high)} --conf_high_attack {f(b.conf_high_attack)} "
                 f"--novelty_high {f(b.novelty_high)} --novelty_low_attack {f(b.novelty_low_attack)} "
                 f"--agree_high {f(b.agree_high)} --r_max {b.r_max:g}")
        print(f"\n   {tag} -> coverage {b.coverage:.3f}, precision {b.precision:.4f}, "
              f"error capture {b.err_capture:.3f}, accept true normal/attack {b.acc_true_normal:.2f}/{b.acc_true_attack:.2f}")
        print(f"   flags: {flags}")

    report("BEST overall", ok.iloc[0])
    if xai:
        with_xai = ok[ok.agree_high.map(lambda t: t[1] > 0.01)]
        if len(with_xai):
            report("BEST with XAI agreement active (use this for fuzzy_xai / full)", with_xai.iloc[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples", nargs="+")
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--target_precision", type=float, default=0.95)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--rounds", default=None, help="e.g. 0:20 to analyse only early rounds")
    a = ap.parse_args()
    d = pd.concat([pd.read_csv(f) for f in a.samples], ignore_index=True)
    if a.rounds:
        lo, hi = map(int, a.rounds.split(":"))
        d = d[(d["round"] >= lo) & (d["round"] < hi)]
    if "conf" not in d:
        raise SystemExit("No trust signals in this log (baseline run?). Use a trust preset with --log_samples.")
    d = d.reset_index(drop=True)
    d["agree_pct"] = d["agree_pct"].fillna(1.0)
    err = (d["pred"] != d["y_true"]).to_numpy()
    print(f"samples={len(d)}  pseudo-label accuracy={1 - err.mean():.4f} (= precision of random acceptance)\n")
    diagnostics(d, err)
    override_report(d, err)
    if a.search:
        search(d, err, a.target_precision, a.top)


if __name__ == "__main__":
    main()
