#!/usr/bin/env python
"""
run_uefids.py -- AOC-IDS baseline reproduction + UEFT-IDS trust layer (present scope).

Presets (ablation ladder from the mid-sem PPT/report):
  baseline   AOC-IDS as published: every pseudo-label admitted, random flip lambda
  calib      + temperature-scaled confidence gate (accept if p_cal >= 0.95)
  fuzzy      + score engine + fuzzy triage (no drift, no XAI), quarantine
  fuzzy_xai  + SHAP-surrogate / IG explanation agreement in the triage
  full       + latent drift monitor + controlled update
             (confidence-weighted, class-balanced, rate-capped, trusted replay)

Examples (Kaggle: prefix with !):
  python run_uefids.py --dataset nsl --preset baseline --norm_fit legacy --crc_variant repo   # repo-exact repro
  python run_uefids.py --dataset nsl --preset baseline
  python run_uefids.py --dataset nsl --preset full
  python run_uefids.py --dataset unsw --preset full
  python run_uefids.py --dataset nsl --preset full --quick        # 2-minute smoke test
  python compare_runs.py results/*/summary.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from data_pipeline import INPUT_TRANSFORMS, PAPER_DEFAULTS, apply_input_transform, load_raw, prepare_features
from model_core import AE, GaussianDecision, build_criterion, normal_prototypes
from trust_engine import TrustEngine
from trust_layer import (ACCEPT, ACTION_NAMES, QUARANTINE, REVIEW, RULE_TEXT, FuzzyConfig,
                         FuzzyTriage, brier, expected_calibration_error, sigmoid, top_features)
from utils import setup_seed

warnings.filterwarnings("ignore")

TAU, BS, LR = 0.02, 128, 0.001          # paper Sec. IV-A-3

PRESETS = {
    "baseline":  dict(gate="all",   calib=False, drift=False, xai=False, controlled=False),
    "calib":     dict(gate="conf",  calib=True,  drift=False, xai=False, controlled=False),
    "fuzzy":     dict(gate="fuzzy", calib=True,  drift=False, xai=False, controlled=False),
    "fuzzy_xai": dict(gate="fuzzy", calib=True,  drift=False, xai=True,  controlled=False),
    "full":      dict(gate="fuzzy", calib=True,  drift=True,  xai=True,  controlled=True),
}


def parse_args():
    p = argparse.ArgumentParser(description="AOC-IDS baseline + UEFT-IDS trust layer")
    p.add_argument("--dataset", default="nsl", choices=["nsl", "unsw"])
    p.add_argument("--preset", default="full", choices=list(PRESETS))
    # paper hyper-parameters (None -> PAPER_DEFAULTS for the dataset)
    p.add_argument("--epochs", type=int, default=None, help="epoch0 (initial training)")
    p.add_argument("--epoch_1", type=int, default=None, help="epochs per online update")
    p.add_argument("--flip_percent", type=float, default=None, help="baseline random flip lambda")
    p.add_argument("--sample_interval", type=int, default=None)
    p.add_argument("--percent", type=float, default=0.8, help="stream fraction (seed = 1 - percent)")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--seed0", type=int, default=5009)
    p.add_argument("--cuda", default="0")
    # reproduction / preprocessing switches
    p.add_argument("--norm_fit", default="train", choices=["legacy", "train", "seed"])
    p.add_argument("--scaler", default="minmax", choices=["minmax", "zscore"])
    p.add_argument("--input_tf", default="none", choices=list(INPUT_TRANSFORMS),
                   help="label-free per-cell transform before scaling; log1p = log(1+x). "
                        "Use the same value for every arm you compare")
    p.add_argument("--crc_variant", default="paper", choices=["paper", "repo"])
    p.add_argument("--logspace_decision", action="store_true")
    # trust layer
    p.add_argument("--calib_frac", type=float, default=0.10, help="held-out share of the seed (trust presets)")
    p.add_argument("--calib_logit", default="compressed", choices=["compressed", "raw"],
                   help="temperature scaling on sign(llr)*log1p(|llr|) (robust) or on raw llr")
    p.add_argument("--gauss_pool", default="all", choices=["all", "trusted"],
                   help="data for the label-free Gaussian MLE: all observed stream (as the paper) "
                        "or only seed+accepted. Never affects which samples train the network.")
    p.add_argument("--novelty_override", type=float, default=0.0,
                   help="decision-level evidence fusion (trust presets): a NORMAL verdict whose label-aware "
                        "novelty percentile exceeds this value is re-labelled ATTACK, for stream pseudo-labels "
                        "and final test decisions. 0 = off. Choose theta with analyze_signals.py on the TRAINING stream.")
    p.add_argument("--conformal_alpha", type=float, default=0.10)
    p.add_argument("--drift_mode", default="all", choices=["all", "pred_normal"],
                   help="all = whole batch vs whole held-out split + recent-traffic reservoir, bias-corrected PSI "
                        "(default); pred_normal = old monitor (predicted normals vs held-out normals)")
    p.add_argument("--drift_window", type=int, default=3)
    p.add_argument("--drift_alpha", type=float, default=0.10)
    p.add_argument("--reservoir_cap", type=int, default=5000)
    p.add_argument("--ig_steps", type=int, default=32)
    p.add_argument("--surrogate_every", type=int, default=5)
    p.add_argument("--surrogate_max_train", type=int, default=20000)
    p.add_argument("--accept_cap", type=float, default=0.8, help="rate cap (controlled update only)")
    p.add_argument("--r_max", type=float, default=0.5)
    p.add_argument("--conf_gate", type=float, default=0.95)
    # fuzzy membership breakpoints (tune with analyze_signals.py on the TRAINING stream, never on test)
    p.add_argument("--conf_high", type=float, nargs=2, default=[0.85, 0.97])
    p.add_argument("--conf_low", type=float, nargs=2, default=[0.60, 0.80])
    p.add_argument("--novelty_high", type=float, nargs=2, default=[0.90, 0.99])
    p.add_argument("--agree_high", type=float, nargs=2, default=[0.10, 0.40])
    p.add_argument("--disagree_high", type=float, nargs=2, default=[0.20, 0.50])
    p.add_argument("--drift_high", type=float, nargs=2, default=[0.10, 0.25])
    p.add_argument("--weights", type=float, nargs=4, default=[0.4, 0.2, 0.2, 0.2], help="w_c w_d w_q w_a")
    p.add_argument("--conf_high_attack", type=float, nargs=2, default=None,
                   help="separate confidence breakpoints for ATTACK pseudo-labels")
    p.add_argument("--novelty_low_attack", type=float, nargs=2, default=[0.90, 0.99],
                   help="attack label is suspicious when its novelty percentile is BELOW this ramp")
    p.add_argument("--agreement_for", default="attack", choices=["attack", "both"])
    p.add_argument("--class_blind", action="store_true",
                   help="old class-blind novelty/agreement (for the ablation table)")
    p.add_argument("--no_judge_rule", action="store_true",
                   help="accept rule does NOT require encoder/decoder agreement (pure PPT rule)")
    p.add_argument("--flip_in_trust", type=float, default=0.0, help="random flip on accepted labels (ablation)")
    p.add_argument("--shift", default="none", choices=["none", "family", "benign"],
                   help="shifted-stream evaluation: hold a group out of the labelled seed and the first part of the "
                        "stream, then let it enter. family = an NSL attack family (--shift_group Probe); "
                        "benign = normal traffic of one service (--shift_group service_domain_u). none = default stream")
    p.add_argument("--shift_group", default=None, help="family name (Probe, R2L, ...) or a one-hot column name")
    p.add_argument("--shift_at", type=float, default=0.5,
                   help="fraction of the (non-group) stream that passes before the group starts to appear")
    p.add_argument("--requeue", type=int, default=0,
                   help="trust presets: re-score QUARANTINE samples in up to this many later rounds with the "
                        "updated model; a re-scored sample that the triage now ACCEPTs joins the training pool. "
                        "0 = off (quarantine is final, as in all reported runs)")
    # ablation overrides
    p.add_argument("--gate", default=None, choices=["all", "conf", "fuzzy"])
    p.add_argument("--no_calib", action="store_true")
    p.add_argument("--no_drift", action="store_true")
    p.add_argument("--no_xai", action="store_true")
    p.add_argument("--no_controlled", action="store_true")
    # output / debug
    p.add_argument("--out", default="results")
    p.add_argument("--tag", default="")
    p.add_argument("--log_samples", action="store_true", help="write per-sample evidence CSV")
    p.add_argument("--alerts_per_round", type=int, default=3)
    p.add_argument("--max_rounds", type=int, default=0)
    p.add_argument("--quick", action="store_true", help="tiny subsample smoke test")
    return p.parse_args()


def resolve_config(args):
    cfg = dict(PRESETS[args.preset])
    if args.gate:
        cfg["gate"] = args.gate
    for flag, key in (("no_calib", "calib"), ("no_drift", "drift"), ("no_xai", "xai"), ("no_controlled", "controlled")):
        if getattr(args, flag):
            cfg[key] = False
    for k, v in PAPER_DEFAULTS[args.dataset].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    cfg["trust"] = cfg["gate"] != "all"
    if args.novelty_override > 0 and not cfg["trust"]:
        raise ValueError("--novelty_override needs a trust preset (novelty reference uses the held-out split)")
    cfg["novelty_override"] = args.novelty_override
    if args.shift != "none" and not args.shift_group:
        raise ValueError("--shift needs --shift_group")
    if cfg["trust"] and args.calib_frac <= 0:
        raise ValueError("trust presets need --calib_frac > 0 (held-out labelled split)")
    return cfg


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def run_epochs(model, optimizer, criterion, loader, epochs):
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            en, de = model(xb)
            loss = criterion(en, yb) + criterion(de, yb)      # L_final = L_en + L_de
            loss.backward()
            optimizer.step()


def detection_metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "acc": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "fpr": fp / max(fp + tn, 1), "fnr": fn / max(fn + tp, 1),
    }


def ranking_metrics(y, score, prefix=""):
    """Threshold-free metrics of an attack score (higher = more attack-like): AUROC, AUPRC, FPR at 95% TPR."""
    s = np.nan_to_num(np.asarray(score, dtype=np.float64), nan=0.0, posinf=1e300, neginf=-1e300)
    if len(np.unique(y)) < 2:
        return {}
    fpr, tpr, _ = roc_curve(y, s)
    return {f"{prefix}auroc": roc_auc_score(y, s), f"{prefix}auprc": average_precision_score(y, s),
            f"{prefix}fpr_at_95tpr": float(fpr[np.searchsorted(tpr, 0.95, side="left")])}


def fmt_alert(i, pred, sig, act, rule, risk, names):
    feats = ", ".join(top_features(sig["r_ig"][i], names)) if sig.get("r_ig") is not None else "n/a (XAI off)"
    lvl = lambda v, a: "HIGH" if v >= a else "LOW"
    return (f"LABEL: {'ATTACK' if pred[i] else 'NORMAL'} | CONFIDENCE: {sig['conf'][i]:.3f} | "
            f"ENTROPY: {sig['entropy'][i]:.2f} | DRIFT: {lvl(sig['D_t'], 0.1)} ({sig['D_t']:.3f}) | "
            f"NOVELTY: {sig['novelty'][i]:.2f} | JUDGE-DISAGREE: {sig['disagree'][i]:.2f} | "
            f"A_XAI: {sig['agreement'][i]:.2f} | RISK: {risk[i]:.2f} | TOP FEATURES: {feats} | "
            f"RULE: {RULE_TEXT[rule[i]]} | ADAPTATION: {'ALLOWED' if act[i] == ACCEPT else 'BLOCKED'}")


def make_shifted_stream(raw, args, seed, seed_idx, stream_idx):
    """--shift: remove a group from the labelled seed and from the first `shift_at` of the stream.

    family : rows of one NSL attack family (raw.family_train == group)
    benign : NORMAL rows whose one-hot column `group` is set (one service / protocol)
    Group rows from the seed are moved to the stream (the seed never contains the group). Non-group stream rows
    keep their random order; group rows are shuffled into the part after the injection point. Uses its own RNG,
    so runs without --shift are unaffected.
    """
    if args.shift == "family":
        if raw.family_train is None:
            raise ValueError("--shift family needs attack-family labels (NSL only)")
        grp = raw.family_train == args.shift_group
    else:
        if args.shift_group not in raw.feature_names:
            raise ValueError(f"--shift_group {args.shift_group!r} is not a feature column")
        grp = (raw.x_train[:, raw.feature_names.index(args.shift_group)] > 0) & (raw.y_train == 0)
    if not grp.any():
        raise ValueError(f"group {args.shift_group!r} has no rows")
    rng = np.random.default_rng(seed + 7_919)
    moved = seed_idx[grp[seed_idx]]
    seed_idx = seed_idx[~grp[seed_idx]]
    rest = stream_idx[~grp[stream_idx]]
    g_rows = rng.permutation(np.concatenate([stream_idx[grp[stream_idx]], moved]))
    cut = int(args.shift_at * len(rest))
    stream_idx = np.concatenate([rest[:cut], rng.permutation(np.concatenate([rest[cut:], g_rows]))])
    return seed_idx, stream_idx, grp, cut


def run_seed(seed, args, cfg, raw, xtr_full, xte_full, device, out_dir):
    setup_seed(seed)
    trust = cfg["trust"]
    n_all = len(raw.y_train)
    seed_idx, stream_idx = train_test_split(np.arange(n_all), test_size=args.percent, random_state=seed)
    grp = None
    if args.shift != "none":                                   # shifted stream: default path is untouched
        seed_idx, stream_idx, grp, inject_pos = make_shifted_stream(raw, args, seed, seed_idx, stream_idx)
        print(f"[seed {seed}] shift={args.shift} group={args.shift_group}: {int(grp.sum())} rows held out of the seed; "
              f"they enter the stream from position {inject_pos} (round {inject_pos // args.sample_interval})")
    cal_idx = np.array([], dtype=np.int64)
    if trust:
        seed_idx, cal_idx = train_test_split(seed_idx, test_size=args.calib_frac, random_state=seed,
                                             stratify=raw.y_train[seed_idx])
    if args.norm_fit == "seed":
        xtr, xte = prepare_features(raw, "seed", args.scaler, np.concatenate([seed_idx, cal_idx]))
    else:
        xtr, xte = xtr_full, xte_full

    x_all = torch.from_numpy(xtr).to(device)
    y_all = torch.from_numpy(raw.y_train).long().to(device)
    x_test = torch.from_numpy(xte).to(device)
    y_test = raw.y_test
    sidx = torch.as_tensor(seed_idx, device=device)
    x_seed, y_seed = x_all[sidx], y_all[sidx]
    x_seed_normal = x_seed[y_seed == 0]

    criterion = build_criterion(args.crc_variant, device, TAU)
    loader = DataLoader(TensorDataset(x_seed, y_seed), batch_size=BS, shuffle=True)
    model = AE(x_all.shape[1]).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=LR)
    t_start = time.perf_counter()
    print(f"[seed {seed}] initial training on {len(seed_idx)} labelled samples for {args.epochs} epochs")
    run_epochs(model, optimizer, criterion, loader, args.epochs)
    sync(device)
    t_init = time.perf_counter() - t_start

    dec = GaussianDecision(logspace=args.logspace_decision)
    engine = None
    if trust:
        cidx = torch.as_tensor(cal_idx, device=device)
        engine = TrustEngine(cfg, args, x_seed_normal, x_all[cidx], raw.y_train[cal_idx], seed)
    fcfg = FuzzyConfig(r_max=args.r_max, conf_gate=args.conf_gate,
                       accept_cap=args.accept_cap if cfg["controlled"] else 1.0,
                       conf_high=tuple(args.conf_high), conf_low=tuple(args.conf_low),
                       novelty_high=tuple(args.novelty_high), agree_high=tuple(args.agree_high),
                       disagree_high=tuple(args.disagree_high), drift_high=tuple(args.drift_high),
                       weights=tuple(args.weights), accept_needs_agreeing_judges=not args.no_judge_rule,
                       class_aware=not args.class_blind, novelty_low_attack=tuple(args.novelty_low_attack),
                       conf_high_attack=tuple(args.conf_high_attack) if args.conf_high_attack else None,
                       agreement_for=args.agreement_for)
    triage = FuzzyTriage(fcfg)
    trust_rng = np.random.default_rng(seed + 99)
    gen = torch.Generator().manual_seed(seed)

    pool_x, pool_y_train, pool_y_det = x_seed.clone(), y_seed.clone(), y_seed.clone()
    pool_w = torch.ones(len(seed_idx), dtype=torch.float64)
    obs_x, obs_y_det = x_seed.clone(), y_seed.clone()      # everything observed (for Gaussian MLE only)
    use_obs = trust and args.gauss_pool == "all"

    n_rounds = math.ceil(len(stream_idx) / args.sample_interval)
    if args.max_rounds:
        n_rounds = min(n_rounds, args.max_rounds)
    rounds, samples, alerts = [], [], []
    tot = dict(n=0, acc=0, wrong=0, wrong_acc=0, correct_acc=0, quar=0, rev=0, promoted=0)
    gtot = dict(n=0, flagged=0, accepted=0, absorbed=0, quar=0, rev=0)    # --shift: the held-out group
    requeue = trust and args.requeue > 0
    q_idx, q_age = np.array([], dtype=np.int64), np.array([], dtype=np.int64)   # held stream rows + times re-scored

    for r in range(n_rounds):
        b_idx = stream_idx[r * args.sample_interval:(r + 1) * args.sample_interval]
        xb = x_all[torch.as_tensor(b_idx, device=device)]
        yb = raw.y_train[b_idx]                                    # evaluation only
        sync(device); t0 = time.perf_counter()
        # Alg.1 line 5: prototypes from INITIAL true-labelled normals; MLE on pool
        proto_en, proto_de = normal_prototypes(model, x_seed_normal)
        if use_obs:
            dec.fit(model, obs_x, obs_y_det, proto_en, proto_de)
        else:
            dec.fit(model, pool_x, pool_y_det, proto_en, proto_de)
        out = dec.score(model, xb)
        pred = out["pred"]
        sync(device); t_inf = time.perf_counter() - t0

        t1 = time.perf_counter()
        rec = {"seed": seed, "round": r, "n": len(b_idx), "pred_attack_rate": pred.mean(),
               "stream_acc": (pred == yb).mean()}
        if not trust:
            labels = pred.copy()
            if args.flip_percent > 0:                              # paper Alg.1 line 10
                k = int(args.flip_percent * len(labels))
                zi = np.random.choice(len(labels), k, replace=False)
                labels[zi] = 1 - labels[zi]
            accept = np.ones(len(pred), dtype=bool)
            w_new = np.ones(len(pred))
            action = np.full(len(pred), ACCEPT)
            risk = np.zeros(len(pred)); rule = np.full(len(pred), "ALL", dtype=object)
            sig = None
            rec.update(T_en=np.nan, T_de=np.nan)
        else:
            engine.refresh(model, dec, pool_x, r)
            sig = engine.assess(model, dec, out, xb)
            if args.novelty_override > 0:
                flip = (pred == 0) & (sig["novelty"] > args.novelty_override)
                pred = pred.copy(); pred[flip] = 1
                out["pred"] = pred
                sig["conf"] = np.where(pred == 1, sig["p_cal"], 1.0 - sig["p_cal"])  # confidence in the NEW label
                rec.update(pred_attack_rate=pred.mean(), stream_acc=(pred == yb).mean(), n_override=int(flip.sum()),
                           override_precision=float((yb[flip] == 1).mean()) if flip.any() else np.nan)
            tri = triage(sig["conf"], sig["D_t"], sig["novelty"], sig["agree_pct"], sig["disagree"], gate=cfg["gate"], pred=pred)
            action, risk, rule = tri["action"], tri["risk"], tri["rule"]
            accept = action == ACCEPT
            labels = pred.copy()
            if args.flip_in_trust > 0 and accept.any():
                a_idx = np.flatnonzero(accept)
                k = int(args.flip_in_trust * len(a_idx))
                zi = trust_rng.choice(a_idx, k, replace=False)
                labels[zi] = 1 - labels[zi]
            w_new = sig["conf"] if cfg["controlled"] else np.ones(len(pred))
            engine.after_triage(xb, pred, accept)
            rec.update(engine.log)
            rec.update({f"rule_{k}": int((rule == k).sum()) for k in ("A1", "Q0", "Q1", "Q2", "Q3", "Q4", "R1", "R2", "C0", "C1")})
            rec.update({k: v for k, v in sig["drift_info"].items()})
            rec.update(mean_conf=sig["conf"].mean(), mean_entropy=sig["entropy"].mean(),
                       mean_novelty=sig["novelty"].mean(), mean_disagree=sig["disagree"].mean(),
                       mean_agreement=np.nanmean(sig["agreement"]) if cfg["xai"] else np.nan,
                       ambiguous_conformal=(sig["set_size"] == 2).mean())
        sync(device); t_trust = time.perf_counter() - t1

        # ---- adaptation-safety bookkeeping (true labels used for LOGGING only) ----
        wrong_label = labels != yb
        n_acc = int(accept.sum())
        rec.update(
            n_accept=n_acc, n_quarantine=int((action == QUARANTINE).sum()), n_review=int((action == REVIEW).sum()),
            coverage=n_acc / len(pred),
            accepted_precision=float((~wrong_label[accept]).mean()) if n_acc else np.nan,
            contamination_rate=float((wrong_label & accept).sum() / len(pred)),
            error_capture=float(((pred != yb) & ~accept).sum() / max((pred != yb).sum(), 1)),
            accepted_pred_attack_rate=float(pred[accept].mean()) if n_acc else np.nan,
            held_pred_attack_rate=float(pred[~accept].mean()) if n_acc < len(pred) else np.nan,
            held_true_normal_frac=float((yb[~accept] == 0).mean()) if n_acc < len(pred) else np.nan,
            true_normals_accepted=float(accept[yb == 0].mean()) if (yb == 0).any() else np.nan,
            true_attacks_accepted=float(accept[yb == 1].mean()) if (yb == 1).any() else np.nan,
        )
        tot["n"] += len(pred); tot["acc"] += n_acc
        tot["wrong"] += int((pred != yb).sum())
        tot["wrong_acc"] += int((wrong_label & accept).sum()); tot["correct_acc"] += int((~wrong_label & accept).sum())
        tot["quar"] += rec["n_quarantine"]; tot["rev"] += rec["n_review"]
        if grp is not None:                                       # evaluation-only view of the held-out group
            gm = grp[b_idx]
            ng = int(gm.sum())
            ga = accept & gm
            rec.update(grp_n=ng,
                       grp_flagged=float((pred[gm] == 1).mean()) if ng else np.nan,   # family: recall; benign: FPR
                       grp_accepted=float(ga.sum() / ng) if ng else np.nan,
                       grp_absorbed_as_normal=float((ga & (labels == 0)).sum() / ng) if ng else np.nan,
                       grp_quarantined=float(((action == QUARANTINE) & gm).sum() / ng) if ng else np.nan,
                       grp_reviewed=float(((action == REVIEW) & gm).sum() / ng) if ng else np.nan,
                       nongrp_stream_acc=float((pred[~gm] == yb[~gm]).mean()) if (~gm).any() else np.nan)
            gtot["n"] += ng; gtot["flagged"] += int((pred[gm] == 1).sum()); gtot["accepted"] += int(ga.sum())
            gtot["absorbed"] += int((ga & (labels == 0)).sum())
            gtot["quar"] += int(((action == QUARANTINE) & gm).sum()); gtot["rev"] += int(((action == REVIEW) & gm).sum())

        # ---- optional: re-score earlier QUARANTINE samples with the current model (--requeue) ----
        xq = None
        if requeue:
            if len(q_idx):
                xq_all = x_all[torch.as_tensor(q_idx, device=device)]
                out_q = dec.score(model, xq_all)
                sig_q = engine.assess(model, dec, out_q, xq_all, drift_info=sig["drift_info"])
                pred_q = out_q["pred"]
                if args.novelty_override > 0:
                    fl = (pred_q == 0) & (sig_q["novelty"] > args.novelty_override)
                    pred_q = pred_q.copy(); pred_q[fl] = 1
                    sig_q["conf"] = np.where(pred_q == 1, sig_q["p_cal"], 1.0 - sig_q["p_cal"])
                act_q = triage(sig_q["conf"], sig_q["D_t"], sig_q["novelty"], sig_q["agree_pct"], sig_q["disagree"],
                               gate=cfg["gate"], pred=pred_q)["action"]
                prom = act_q == ACCEPT
                yq = raw.y_train[q_idx]                                     # evaluation only
                n_prom, wrong_prom = int(prom.sum()), int((pred_q[prom] != yq[prom]).sum())
                rec.update(requeue_scored=len(q_idx), requeue_promoted=n_prom,
                           requeue_promoted_precision=float(1 - wrong_prom / n_prom) if n_prom else np.nan)
                tot["acc"] += n_prom; tot["promoted"] += n_prom
                tot["wrong_acc"] += wrong_prom; tot["correct_acc"] += n_prom - wrong_prom
                if n_prom:
                    xq = (xq_all[torch.as_tensor(prom, device=device)], pred_q[prom],
                          sig_q["conf"][prom] if cfg["controlled"] else np.ones(n_prom))
                keep = (act_q == QUARANTINE) & (q_age + 1 < args.requeue)
                q_idx, q_age = q_idx[keep], q_age[keep] + 1
            else:
                rec.update(requeue_scored=0, requeue_promoted=0, requeue_promoted_precision=np.nan)
            new_q = action == QUARANTINE
            q_idx = np.concatenate([q_idx, b_idx[new_q]])
            q_age = np.concatenate([q_age, np.zeros(int(new_q.sum()), dtype=np.int64)])

        # ---- controlled online update: ONLY accepted samples enter D (Eq. 8) ----
        t2 = time.perf_counter()
        acc_t = torch.as_tensor(accept, device=device)
        pool_x = torch.cat((pool_x, xb[acc_t]))
        pool_y_det = torch.cat((pool_y_det, torch.as_tensor(pred[accept], device=device, dtype=torch.long)))
        pool_y_train = torch.cat((pool_y_train, torch.as_tensor(labels[accept], device=device, dtype=torch.long)))
        pool_w = torch.cat((pool_w, torch.as_tensor(w_new[accept], dtype=torch.float64)))
        if xq is not None:                                          # promoted re-scored samples (--requeue)
            pq = torch.as_tensor(xq[1], device=device, dtype=torch.long)
            pool_x = torch.cat((pool_x, xq[0]))
            pool_y_det = torch.cat((pool_y_det, pq))
            pool_y_train = torch.cat((pool_y_train, pq))
            pool_w = torch.cat((pool_w, torch.as_tensor(xq[2], dtype=torch.float64)))
        if use_obs:
            obs_x = torch.cat((obs_x, xb))
            obs_y_det = torch.cat((obs_y_det, torch.as_tensor(pred, device=device, dtype=torch.long)))
        ds = TensorDataset(pool_x, pool_y_train)
        if cfg["controlled"]:
            w = pool_w.clone()
            yy = pool_y_train.cpu()
            for c in (0, 1):
                m = yy == c
                if m.any():
                    w[m] *= 0.5 / m.double().mean()                 # class-balanced sampling
            sampler = WeightedRandomSampler(w, num_samples=len(ds), replacement=True, generator=gen)
            loader = DataLoader(ds, batch_size=BS, sampler=sampler)
        else:
            loader = DataLoader(ds, batch_size=BS, shuffle=True)
        run_epochs(model, optimizer, criterion, loader, args.epoch_1)
        sync(device); t_upd = time.perf_counter() - t2
        rec.update(t_infer=t_inf, t_trust=t_trust, t_update=t_upd, pool_size=len(pool_x))
        rounds.append(rec)

        msg = (f"[seed {seed}] round {r + 1}/{n_rounds} stream_acc={rec['stream_acc']:.3f} "
               f"coverage={rec['coverage']:.2f} acc_prec={rec['accepted_precision']:.3f} "
               f"contam={rec['contamination_rate']:.3f}")
        if trust:
            msg += (f" accN={rec['true_normals_accepted']:.2f} accA={rec['true_attacks_accepted']:.2f}"
                    f" D_t={rec['D_t']:.3f} T=({rec['T_en']:.2f},{rec['T_de']:.2f})")
            if cfg["xai"]:
                msg += f" A_XAI={rec['mean_agreement']:.2f} R2={rec.get('surrogate_r2', np.nan):.2f}"
        print(msg)

        if args.log_samples:
            d = {"seed": seed, "round": r, "stream_index": b_idx, "y_true": yb, "pred": pred, "label_used": labels,
                 "branch": out["branch"], "llr_en": out["llr_en"], "llr_de": out["llr_de"], "s_G": out["s_G"],
                 "action": [ACTION_NAMES[a] for a in action], "rule": rule, "risk": risk}
            if sig is not None:
                for k in ("p_cal", "conf", "entropy", "credibility", "set_size", "disagree", "d_M", "novelty",
                          "agreement", "agree_pct"):
                    d[k] = sig[k]
                d["D_t"] = sig["D_t"]
            samples.append(pd.DataFrame(d))
        if trust and args.alerts_per_round:
            held = np.flatnonzero(action != ACCEPT)[: args.alerts_per_round]
            acc1 = np.flatnonzero(action == ACCEPT)[:1]
            for i in np.concatenate([held, acc1]):
                alerts.append(f"[round {r} | idx {b_idx[i]} | truth {'ATTACK' if yb[i] else 'NORMAL'}] "
                              + fmt_alert(i, pred, sig, action, rule, risk, raw.feature_names))

    # ------------------------- final test (paper protocol) ------------------------- #
    proto_en, proto_de = normal_prototypes(model, x_seed_normal)
    if use_obs:
        dec.fit(model, obs_x, obs_y_det, proto_en, proto_de)
    else:
        dec.fit(model, pool_x, pool_y_det, proto_en, proto_de)
    out_t = dec.score(model, x_test)
    res = {"seed": seed, "acc_test_repo_vote": float((out_t["pred"] == y_test).mean())}
    if trust:
        engine.refresh(model, dec, pool_x, 10**9, xai=False)                  # recalibrate for the final model
    pred_t = out_t["pred"]
    if trust and args.novelty_override > 0:
        nov_t = engine.novelty.percentile(engine.novelty.distance(out_t["z_en"]))
        res["acc_test_no_override"] = float((pred_t == y_test).mean())
        flip_t = (pred_t == 0) & (nov_t > args.novelty_override)
        pred_t = pred_t.copy(); pred_t[flip_t] = 1
        out_t["pred"] = pred_t
        res["n_override_test"] = int(flip_t.sum())
    res.update(acc_en_test=float(((out_t["llr_en"] > 0) == y_test).mean()),
               acc_de_test=float(((out_t["llr_de"] > 0) == y_test).mean()),
               frac_encoder_votes=float((out_t["branch"] == 0).mean()))
    res.update(detection_metrics(y_test, pred_t))
    res.update(ranking_metrics(y_test, out_t["llr"]))                     # detector score log L(att)/L(norm)
    p_raw = np.where(out_t["branch"] == 0, sigmoid(out_t["llr_en"]), sigmoid(out_t["llr_de"]))
    res["ece_raw"], res["brier_raw"] = expected_calibration_error(p_raw, y_test), brier(p_raw, y_test)
    if trust:
        p_cal, _, _ = engine._probs(out_t)
        res["ece_cal"], res["brier_cal"] = expected_calibration_error(p_cal, y_test), brier(p_cal, y_test)
        res.update(ranking_metrics(y_test, p_cal, prefix="cal_"))
        res["T_en"], res["T_de"] = engine.temp_en.T, engine.temp_de.T
        res["acc_en_holdout"], res["acc_de_holdout"] = engine.log["acc_en_holdout"], engine.log["acc_de_holdout"]
    if raw.family_test is not None:
        for fam in np.unique(raw.family_test):
            m = raw.family_test == fam
            key = "specificity_normal" if fam == "normal" else f"recall_{fam}"
            res[key] = float((pred_t[m] == (0 if fam == "normal" else 1)).mean())
    if grp is not None:
        if args.shift == "family":
            tm = raw.family_test == args.shift_group if raw.family_test is not None else np.zeros(len(y_test), bool)
        else:
            col = raw.feature_names.index(args.shift_group)
            tm = (raw.x_test[:, col] > 0) & (y_test == 0)
        res.update(test_grp_n=int(tm.sum()),
                   test_grp_flagged=float((pred_t[tm] == 1).mean()) if tm.any() else np.nan,
                   stream_grp_n=gtot["n"],
                   stream_grp_flagged=gtot["flagged"] / max(gtot["n"], 1),
                   stream_grp_accepted=gtot["accepted"] / max(gtot["n"], 1),
                   stream_grp_absorbed_as_normal=gtot["absorbed"] / max(gtot["n"], 1),
                   stream_grp_quarantined=gtot["quar"] / max(gtot["n"], 1),
                   stream_grp_reviewed=gtot["rev"] / max(gtot["n"], 1))
    res.update(
        stream_coverage=tot["acc"] / max(tot["n"], 1),
        stream_accepted_precision=tot["correct_acc"] / max(tot["acc"], 1),
        stream_contamination_rate=tot["wrong_acc"] / max(tot["n"], 1),
        stream_error_capture=1 - (tot["wrong_acc"] / max(tot["wrong"], 1)) if trust else 0.0,
        stream_quarantined=tot["quar"], stream_reviewed=tot["rev"], stream_promoted=tot["promoted"],
        time_initial_s=t_init, time_total_s=time.perf_counter() - t_start,
        time_per_round_s=float(np.mean([x["t_infer"] + x["t_trust"] + x["t_update"] for x in rounds])) if rounds else 0.0,
        final_pool=len(pool_x),
    )
    print(f"[seed {seed}] TEST acc={res['acc']:.4f} f1={res['f1']:.4f} macroF1={res['macro_f1']:.4f} "
          f"ECE_raw={res['ece_raw']:.4f}" + (f" ECE_cal={res['ece_cal']:.4f}" if trust else "")
          + f" | stream: coverage={res['stream_coverage']:.3f} acc_prec={res['stream_accepted_precision']:.4f}")

    pd.DataFrame(rounds).to_csv(out_dir / f"rounds_seed{seed}.csv", index=False)
    if samples:
        pd.concat(samples).to_csv(out_dir / f"samples_seed{seed}.csv.gz", index=False)
    if alerts:
        (out_dir / f"alerts_seed{seed}.txt").write_text("\n".join(alerts))
    return res


def main():
    args = parse_args()
    cfg = resolve_config(args)
    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")
    root = Path(__file__).resolve().parent
    raw = apply_input_transform(load_raw(args.dataset, root), args.input_tf)

    if args.quick:
        rng = np.random.default_rng(0)
        tr = rng.choice(len(raw.y_train), min(20000, len(raw.y_train)), replace=False)
        te = rng.choice(len(raw.y_test), min(5000, len(raw.y_test)), replace=False)
        raw.x_train, raw.y_train = raw.x_train[tr], raw.y_train[tr]
        raw.x_test, raw.y_test = raw.x_test[te], raw.y_test[te]
        if raw.family_test is not None:
            raw.family_test = raw.family_test[te]
        if raw.family_train is not None:
            raw.family_train = raw.family_train[tr]
        args.max_rounds = args.max_rounds or 3
        args.epochs = min(args.epochs, 3)
        args.seeds = min(args.seeds, 1)
        args.sample_interval = min(args.sample_interval, 1500)
        args.surrogate_max_train = min(args.surrogate_max_train, 4000)

    # seed0 is part of the stamp so parallel split-seed jobs started in the same second
    # cannot share (and overwrite) one folder; no underscore, so compare_runs --merge still pools them
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S") + f"-s{args.seed0}"
    name = f"{args.dataset}_{args.preset}{('_' + args.tag) if args.tag else ''}_{stamp}"
    out_dir = Path(args.out) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {"args": vars(args), "modules": cfg, "device": str(device),
              "torch": torch.__version__, "n_train": int(len(raw.y_train)), "n_test": int(len(raw.y_test)),
              "input_dim": int(raw.x_train.shape[1])}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
    print(json.dumps({"preset": args.preset, "modules": cfg, "dataset": args.dataset,
                      "epochs": args.epochs, "epoch_1": args.epoch_1, "interval": args.sample_interval,
                      "flip": args.flip_percent, "norm_fit": args.norm_fit, "crc": args.crc_variant,
                      "input_tf": args.input_tf}, indent=1))

    xtr_full = xte_full = None
    if args.norm_fit != "seed":
        xtr_full, xte_full = prepare_features(raw, args.norm_fit, args.scaler)

    per_seed = [run_seed(args.seed0 + k, args, cfg, raw, xtr_full, xte_full, device, out_dir)
                for k in range(args.seeds)]
    df = pd.DataFrame(per_seed)
    df.to_csv(out_dir / "per_seed.csv", index=False)
    num = df.drop(columns=["seed"]).select_dtypes("number")
    mean, sd = num.mean(), num.std(ddof=1) if len(df) > 1 else num.std(ddof=0)
    summary = {"name": name, "preset": args.preset, "dataset": args.dataset, "modules": cfg,
               "n_seeds": len(df), "mean": mean.to_dict(), "sd": sd.to_dict(), "per_seed": per_seed}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    pd.DataFrame({"mean": mean, "sd": sd}).to_csv(out_dir / "summary.csv")

    print("\n================ SUMMARY (mean ± SD over %d seeds) ================" % len(df))
    for k in ["acc", "precision", "recall", "f1", "macro_f1", "fpr", "ece_raw", "ece_cal",
              "stream_coverage", "stream_accepted_precision", "stream_contamination_rate",
              "stream_error_capture", "time_total_s"]:
        if k in mean:
            print(f"{k:28s} {mean[k]:.4f} ± {sd[k]:.4f}")
    print(f"results -> {out_dir}")


if __name__ == "__main__":
    main()
