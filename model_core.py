"""
model_core.py -- the AOC-IDS representation learner and Gaussian decision,
kept paper-faithful and *instrumented* so the trust layer can read evidence.

Unchanged from the paper/repo:
  * AE architecture (utils.AE): [121,64,32,64,121] / [196,128,64,128,196]
  * CRC on encoder AND decoder outputs, L_final = L_en + L_de, tau = 0.02
  * prototype = mean normalised representation of the INITIAL labelled normals
    (paper Alg. 1 line 5), two-Gaussian MLE (Nelder-Mead) on cosine scores,
    encoder/decoder vote by |pdf_a - pdf_n|.

Changes:
  * PaperCRCLoss follows Eq. (2) exactly: positives j != i, averaged over
    l_n(l_n-1) pairs. The repo version keeps i == j with logit 0 among the
    positives; selectable with --crc_variant repo.
  * GaussianDecision is split into fit() / score(), so the fitted Gaussians are
    reused for stream, calibration and test sets, and score() returns the full
    evidence (cosine scores, log-likelihood ratios, per-branch votes, latents)
    instead of collapsing straight to a label.
  * Optional --logspace_decision: the repo compares float32 exp(log_prob)
    values; samples far from both Gaussians underflow to 0 vs 0 and are voted
    NORMAL. Default keeps repo behaviour for comparability; the trust layer
    always works from float64 log-likelihood ratios.
"""
from __future__ import annotations

import math

import numpy as np
import scipy.optimize as opt
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import AE, CRCLoss, log_likelihood, make_normal  # noqa: F401  (AE re-exported)

LOG_2PI = math.log(2.0 * math.pi)


class PaperCRCLoss(nn.Module):
    """Cluster Repelling Contrastive loss, Eq. (1)-(2) of AOC-IDS."""

    def __init__(self, temperature: float = 0.02, scale_by_temperature: bool = True):
        super().__init__()
        self.temperature = temperature
        # scale_by_temperature mirrors the released code (loss * tau); it only
        # rescales the gradient and is kept so lr=0.001 behaves as published.
        self.scale_by_temperature = scale_by_temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        z = F.normalize(features, p=2, dim=1)
        labels = labels.view(-1)
        normal = labels.eq(0)
        n_norm = int(normal.sum().item())
        if n_norm < 2:
            return z.sum() * 0.0
        zn, za = z[normal], z[~normal]
        pos = zn @ zn.T / self.temperature                       # h(i,j)/tau
        if za.shape[0] > 0:
            # sum over ALL normal anchors x ALL abnormal samples (dual repulsion)
            neg = torch.logsumexp((zn @ za.T / self.temperature).reshape(-1), dim=0)
            log_den = torch.logaddexp(pos, neg)
        else:
            log_den = pos
        log_prob = pos - log_den
        off_diag = ~torch.eye(n_norm, dtype=torch.bool, device=z.device)
        loss = -log_prob[off_diag].mean()                        # 1/(l_n(l_n-1)) sum_{j!=i}
        if self.scale_by_temperature:
            loss = loss * self.temperature
        return loss


def build_criterion(variant: str, device, tau: float):
    if variant == "repo":
        return CRCLoss(device, tau)
    if variant == "paper":
        return PaperCRCLoss(tau)
    raise ValueError("crc_variant must be paper | repo")


@torch.no_grad()
def embed(model, x: torch.Tensor, bs: int = 8192):
    """L2-normalised encoder and decoder representations, batched."""
    was = model.training
    model.eval()
    en, de = [], []
    for i in range(0, x.shape[0], bs):
        e, d = model(x[i:i + bs])
        en.append(F.normalize(e, p=2, dim=1))
        de.append(F.normalize(d, p=2, dim=1))
    if was:
        model.train()
    if not en:
        dim_e = model.encoder[-1].out_features
        return x.new_zeros((0, dim_e)), x.new_zeros((0, x.shape[1]))
    return torch.cat(en), torch.cat(de)


def normal_prototypes(model, x_normal: torch.Tensor):
    z_en, z_de = embed(model, x_normal)
    return z_en.mean(dim=0), z_de.mean(dim=0)


def _logpdf64(s: np.ndarray, mu: float, sd: float) -> np.ndarray:
    sd = max(abs(float(sd)), 1e-6)
    return -0.5 * ((s - mu) / sd) ** 2 - math.log(sd) - 0.5 * LOG_2PI


class GaussianDecision:
    """Autonomous two-Gaussian decision of AOC-IDS, with evidence exposed."""

    def __init__(self, logspace: bool = False):
        self.logspace = logspace
        self.params = {}

    @staticmethod
    def _fit_branch(s_all, s_norm, s_abn):
        init = np.array([np.mean(s_norm), np.std(s_norm), np.mean(s_abn), np.std(s_abn)])
        res = opt.minimize(log_likelihood, init, args=(s_all,), method="Nelder-Mead")
        m1, s1, m2, s2 = res.x
        # higher-mean component = normal (paper Sec. III-A)
        return (m1, s1, m2, s2) if m1 > m2 else (m2, s2, m1, s1)

    def fit(self, model, x_fit, y_init, proto_en, proto_de):
        """x_fit: pool used for MLE; y_init: labels used ONLY for the MLE start point."""
        self.proto_en, self.proto_de = proto_en, proto_de
        z_en, z_de = embed(model, x_fit)
        y = y_init.detach().cpu().numpy() if torch.is_tensor(y_init) else np.asarray(y_init)
        for name, z, p in (("en", z_en, proto_en), ("de", z_de, proto_de)):
            s = F.cosine_similarity(z, p.reshape(1, -1), dim=1).cpu().numpy()
            self.params[name] = self._fit_branch(s, s[y == 0], s[y == 1])
        return self

    def score(self, model, x):
        z_en, z_de = embed(model, x)
        out = {"z_en": z_en.cpu().numpy().astype(np.float64)}
        conf = {}
        for name, z, p in (("en", z_en, self.proto_en), ("de", z_de, self.proto_de)):
            c = F.cosine_similarity(z, p.reshape(1, -1), dim=1)
            mu_n, sd_n, mu_a, sd_a = self.params[name]
            c64 = c.cpu().numpy().astype(np.float64)
            llr = _logpdf64(c64, mu_a, sd_a) - _logpdf64(c64, mu_n, sd_n)   # log L(att)/L(norm)
            if self.logspace:
                pred = (llr > 0).astype(np.int64)
                cf = np.abs(llr)
            else:  # exact repo arithmetic (float32 pdfs)
                pdf_n = make_normal(mu_n, sd_n, c).log_prob(c).exp()
                pdf_a = make_normal(mu_a, sd_a, c).log_prob(c).exp()
                pred = (pdf_a > pdf_n).cpu().numpy().astype(np.int64)
                cf = torch.abs(pdf_a - pdf_n).cpu().numpy().astype(np.float32)
            out[f"cos_{name}"] = c64
            out[f"llr_{name}"] = llr
            out[f"pred_{name}"] = pred
            conf[name] = cf
        use_en = conf["en"] > conf["de"]          # strict '>' : ties go to decoder, as in repo
        out["branch"] = np.where(use_en, 0, 1)
        out["pred"] = np.where(use_en, out["pred_en"], out["pred_de"]).astype(np.int64)
        out["llr"] = np.where(use_en, out["llr_en"], out["llr_de"])
        out["s_G"] = -out["llr"]                  # log L(normal)/L(attack), PPT slide 10
        return out
