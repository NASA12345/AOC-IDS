"""
trust_engine.py -- orchestrates the trust layer around the (unchanged) AOC-IDS core.

Per stream batch it produces, for every sample:
    S(x) = [s_G, Delta_ED, d_M]                       (score engine)
    U(x) = [p_cal, H(p), q_conformal, d_M, D_t]       (calibration / uncertainty / drift)
    A_XAI                                             (SHAP-surrogate vs Integrated Gradients)
which the fuzzy triage turns into ACCEPT / QUARANTINE / REVIEW.

Ground-truth labels are used ONLY on the held-out calibration split (carved
from the initial labelled seed), never on stream data.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from model_core import embed
from trust_layer import (ConformalScorer, DriftMonitor, LatentNovelty, StackedVote, SurrogateExplainer,
                         TemperatureScaler, ecdf, sigmoid, entropy, expected_calibration_error,
                         explanation_agreement)


def anomaly_score(model, proto_en: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Differentiable AOC-IDS score F(x) = 1 - cos(enc(x), normal prototype)."""
    return 1.0 - F.cosine_similarity(model.encoder(x), proto_en.reshape(1, -1), dim=1)


@torch.no_grad()
def anomaly_score_nograd(model, proto_en, x, bs=8192):
    was = model.training
    model.eval()
    out = torch.cat([anomaly_score(model, proto_en, x[i:i + bs]) for i in range(0, len(x), bs)])
    if was:
        model.train()
    return out


def integrated_gradients(model, proto_en, x, baseline, steps=32, chunk=256):
    """IG_i = (x_i - x'_i) * int_0^1 dF(x' + a(x - x'))/dx_i da  (trapezoid rule).
    baseline x' = mean of the trusted (initial labelled) normals, shape (1, d)."""
    was = model.training
    model.eval()
    proto = proto_en.detach()
    alphas = torch.linspace(0.0, 1.0, steps + 1, device=x.device).view(-1, 1, 1)
    outs = []
    with torch.enable_grad():
        for i in range(0, x.shape[0], chunk):
            xb = x[i:i + chunk].detach()
            diff = xb - baseline
            path = (baseline.unsqueeze(0) + alphas * diff.unsqueeze(0)).reshape(-1, xb.shape[1])
            path.requires_grad_(True)
            f = anomaly_score(model, proto, path)
            (g,) = torch.autograd.grad(f.sum(), path)
            g = g.view(steps + 1, xb.shape[0], -1)
            avg = (g[:-1] + g[1:]).sum(dim=0) / (2.0 * steps)
            outs.append((diff * avg).detach())
    if was:
        model.train()
    return torch.cat(outs) if outs else x.new_zeros((0, x.shape[1]))


class TrustEngine:
    def __init__(self, cfg: dict, args, x_seed_normal, x_cal, y_cal, seed: int):
        self.use_calib, self.use_drift, self.use_xai = cfg["calib"], cfg["drift"], cfg["xai"]
        self.args = args
        self.x_seed_normal = x_seed_normal
        self.x_cal = x_cal
        self.y_cal = np.asarray(y_cal)
        self.rng = np.random.default_rng(seed + 7)
        comp = getattr(args, 'calib_logit', 'compressed') == 'compressed'
        self.temp_en, self.temp_de = TemperatureScaler(comp), TemperatureScaler(comp)
        self.conformal = ConformalScorer()
        self.novelty = LatentNovelty()
        self.ig_baseline = x_seed_normal.mean(dim=0, keepdim=True)
        cal_normal = x_cal[torch.as_tensor(self.y_cal == 0, device=x_cal.device)]
        self.drift = None
        if self.use_drift:
            self.drift = DriftMonitor(window=args.drift_window, ema_alpha=args.drift_alpha,
                                      reservoir_cap=args.reservoir_cap, seed=seed)
            self.drift_mode = getattr(args, "drift_mode", "all")
            if self.drift_mode == "all":
                # frozen reference = the whole held-out split: never trained on and with the
                # same class mix as the stream, so an iid stream reads as no drift.
                self.drift.init(x_cal)
            else:  # legacy: held-out NORMALS vs predicted normals (biased by misclassified attacks)
                self.drift.init(cal_normal if len(cal_normal) >= 50 else x_seed_normal)
        self.surrogate = None
        if self.use_xai:
            self.surrogate = SurrogateExplainer(seed=seed)
            if not self.surrogate.available:
                print("[warn] neither lightgbm nor shap installed -> XAI disabled")
                self.use_xai = False
        self.vote = getattr(args, "vote_resolved", "repo")
        self.stack = StackedVote()
        self.gate_choice = "both"        # gated vote: both | en | de
        self.gate_margin = getattr(args, "gate_margin", 0.02)
        self.cal_agree_sorted = None
        self.last_refit = -10**9
        self.log = {}

    # ------------------------------------------------------------------ #
    def _probs(self, out):
        p_en = self.temp_en.prob(out["llr_en"])
        p_de = self.temp_de.prob(out["llr_de"])
        if "p_stack" in out:                      # stacked vote: fused probability
            return out["p_stack"], p_en, p_de
        p = np.where(out["branch"] == 0, p_en, p_de)
        return p, p_en, p_de

    def revote(self, out):
        """Uncertainty-aware encoder/decoder vote.

        The paper elects the branch with the larger RAW density gap |pdf_a - pdf_n|.
        Here each branch's evidence is first calibrated on held-out labelled data;
        the branch with the larger CALIBRATED confidence |p - 0.5| wins. A branch
        that has become confidently wrong (large T) is automatically down-weighted.
        Modifies `out` in place (branch, pred, llr, s_G)."""
        if self.vote == "gated":
            # judge health check: keep the paper's vote while both branches are
            # healthy on held-out labels; drop a branch that is clearly worse.
            if self.gate_choice == "both":
                return out
            use_en = np.full(len(out["pred"]), self.gate_choice == "en")
            out["branch"] = np.where(use_en, 0, 1)
            out["pred"] = np.where(use_en, out["llr_en"] > 0, out["llr_de"] > 0).astype(np.int64)
            out["llr"] = np.where(use_en, out["llr_en"], out["llr_de"])
            out["s_G"] = -out["llr"]
            return out
        if self.vote == "stacked" and self.stack.fitted:
            z = self.stack.logit(out["llr_en"], out["llr_de"])
            ce = self.stack.a_en * np.abs(StackedVote._g(out["llr_en"]))
            cd = self.stack.a_de * np.abs(StackedVote._g(out["llr_de"]))
            out["branch"] = np.where(ce > cd, 0, 1)          # dominant branch (for logging)
            out["pred"] = (z > 0).astype(np.int64)
            out["p_stack"] = sigmoid(z)
            out["llr"] = z
            out["s_G"] = -z
            return out
        p_en = self.temp_en.prob(out["llr_en"])
        p_de = self.temp_de.prob(out["llr_de"])
        use_en = np.abs(p_en - 0.5) > np.abs(p_de - 0.5)
        out["branch"] = np.where(use_en, 0, 1)
        out["pred"] = np.where(use_en, out["llr_en"] > 0, out["llr_de"] > 0).astype(np.int64)
        out["llr"] = np.where(use_en, out["llr_en"], out["llr_de"])
        out["s_G"] = -out["llr"]
        return out

    def _xai(self, model, proto_en, x):
        r_ig = integrated_gradients(model, proto_en, x, self.ig_baseline,
                                    steps=self.args.ig_steps).cpu().numpy()
        r_sh = self.surrogate.shap_values(x.detach().cpu().numpy())
        return r_ig, r_sh, explanation_agreement(r_ig, r_sh)

    def refresh(self, model, dec, pool_x, round_idx: int, xai: bool = True):
        """Refit calibration / conformal / novelty (and periodically the surrogate)
        for the CURRENT model. Called once per round, before assess()."""
        out_cal = dec.score(model, self.x_cal)
        if self.use_calib:
            self.temp_en.fit(out_cal["llr_en"], self.y_cal)
            self.temp_de.fit(out_cal["llr_de"], self.y_cal)
        acc_vote_repo = float((out_cal["pred"] == self.y_cal).mean())
        acc_en_h = float(((out_cal["llr_en"] > 0) == self.y_cal).mean())
        acc_de_h = float(((out_cal["llr_de"] > 0) == self.y_cal).mean())
        if self.vote == "gated":
            if acc_en_h < acc_de_h - self.gate_margin:
                self.gate_choice = "de"
            elif acc_de_h < acc_en_h - self.gate_margin:
                self.gate_choice = "en"
            else:
                self.gate_choice = "both"
        if self.vote == "stacked":
            self.stack.fit(out_cal["llr_en"], out_cal["llr_de"], self.y_cal,
                           init=(1.0 / self.temp_en.T, 1.0 / self.temp_de.T))
        if self.vote in ("calibrated", "stacked", "gated"):
            self.revote(out_cal)
        p_cal, _, _ = self._probs(out_cal)
        p_raw = np.where(out_cal["branch"] == 0, 1 / (1 + np.exp(-np.clip(out_cal["llr_en"], -500, 500))),
                         1 / (1 + np.exp(-np.clip(out_cal["llr_de"], -500, 500))))
        self.conformal.fit(p_cal, self.y_cal)
        z_seed_n = embed(model, self.x_seed_normal)[0].cpu().numpy().astype(np.float64)
        self.novelty.fit(z_seed_n, out_cal["z_en"][self.y_cal == 0])
        self.log = {"T_en": self.temp_en.T, "T_de": self.temp_de.T,
                    "acc_en_holdout": acc_en_h,
                    "acc_de_holdout": acc_de_h,
                    "vote_gate": {"both": 0, "en": 1, "de": 2}[self.gate_choice] if self.vote == "gated" else np.nan,
                    "acc_vote_repo_holdout": acc_vote_repo,
                    "acc_vote_holdout": float((out_cal["pred"] == self.y_cal).mean()),
                    "w_en": self.stack.a_en if self.vote == "stacked" else np.nan,
                    "w_de": self.stack.a_de if self.vote == "stacked" else np.nan,
                    "ece_holdout_raw": expected_calibration_error(p_raw, self.y_cal),
                    "ece_holdout_cal": expected_calibration_error(p_cal, self.y_cal)}

        if xai and self.use_xai and (round_idx - self.last_refit >= self.args.surrogate_every):
            n = len(pool_x)
            take = min(n, self.args.surrogate_max_train)
            sub = torch.as_tensor(self.rng.choice(n, take, replace=False), device=pool_x.device)
            xs = pool_x[sub]
            fs = anomaly_score_nograd(model, dec.proto_en, xs).cpu().numpy()
            fc = anomaly_score_nograd(model, dec.proto_en, self.x_cal).cpu().numpy()
            fid = self.surrogate.fit(xs.cpu().numpy(), fs, self.x_cal.cpu().numpy(), fc)
            _, _, a_cal = self._xai(model, dec.proto_en, self.x_cal)
            self.cal_agree_sorted = np.sort(a_cal)
            self.last_refit = round_idx
            self.log.update({"surrogate_r2": fid, "agree_holdout_mean": float(a_cal.mean())})
        elif self.use_xai:
            self.log.update({"surrogate_r2": self.surrogate.fidelity})

    def assess(self, model, dec, out, xb):
        n = len(out["pred"])
        pred = out["pred"]
        p, p_en, p_de = self._probs(out)
        sig = {
            "p_cal": p,
            "conf": np.where(pred == 1, p, 1.0 - p),          # confidence in the emitted pseudo-label
            "entropy": entropy(p),
            "credibility": self.conformal.pvalue(p, pred),    # q_conformal
            "set_size": self.conformal.set_size(p, self.args.conformal_alpha),
            "disagree": np.abs(p_en - p_de),                  # Delta_ED
        }
        d_m = self.novelty.distance(out["z_en"])
        sig["d_M"], sig["novelty"] = d_m, self.novelty.percentile(d_m)

        if self.use_drift:
            z_frozen = embed(model, self.drift.frozen_x)[0].cpu().numpy().astype(np.float64)
            z_slow = embed(model, self.drift.reservoir_x)[0].cpu().numpy().astype(np.float64)
            z_cur = out["z_en"] if self.drift_mode == "all" else out["z_en"][pred == 0]
            dinfo = self.drift.measure(z_frozen, z_slow, z_cur)
        else:
            dinfo = {"D_t": 0.0, "D_raw": 0.0, "psi_frozen": np.nan, "psi_slow": np.nan, "wasserstein": np.nan}
        sig["drift_info"] = dinfo
        sig["D_t"] = dinfo["D_t"]

        if self.use_xai:
            r_ig, r_sh, a = self._xai(model, dec.proto_en, xb)
            sig["r_ig"], sig["agreement"] = r_ig, a
            sig["agree_pct"] = ecdf(self.cal_agree_sorted, a)
        else:
            sig["r_ig"] = None
            sig["agreement"] = np.full(n, np.nan)
            sig["agree_pct"] = np.ones(n)            # neutral when XAI is off
        return sig

    def after_triage(self, xb, pred, accept_mask):
        if self.drift is not None:
            if self.drift_mode == "all":
                self.drift.update_reservoir(xb)       # slow reference = recent traffic (label-free)
            else:
                m = torch.as_tensor(accept_mask & (pred == 0), device=xb.device)
                self.drift.update_reservoir(xb[m])
