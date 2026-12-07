"""
trust_layer.py -- the NEW present-scope modules of UEFT-IDS (numpy / sklearn only).

  Calibration & uncertainty ... TemperatureScaler, entropy, ConformalScorer, ECE
  Score engine (novelty) ...... LatentNovelty  (Mahalanobis d_M, Ledoit-Wolf cov)
  Latent drift monitor ........ psi(), DriftMonitor (frozen + slow EMA reference)
  XAI agreement ............... SurrogateExplainer (LightGBM TreeSHAP), explanation_agreement
  Fuzzy pseudo-label triage ... FuzzyConfig, FuzzyTriage  (Accept / Quarantine / Review)

Torch-dependent parts (Integrated Gradients, orchestration) live in trust_engine.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import wasserstein_distance
from sklearn.covariance import LedoitWolf
from sklearn.metrics import r2_score

LN2 = math.log(2.0)
ACCEPT, QUARANTINE, REVIEW = 0, 1, 2
ACTION_NAMES = {ACCEPT: "ACCEPT", QUARANTINE: "QUARANTINE", REVIEW: "REVIEW"}


def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(x, dtype=np.float64)))


def ecdf(sorted_ref: np.ndarray, x) -> np.ndarray:
    """Fraction of reference values <= x (percentile rank in [0,1])."""
    if sorted_ref is None or len(sorted_ref) == 0:
        return np.zeros_like(np.asarray(x, dtype=np.float64))
    return np.searchsorted(sorted_ref, x, side="right") / len(sorted_ref)


# --------------------------------------------------------------------------- #
# Calibration & uncertainty  (PPT slide 12, report Sec. 5.5)
# --------------------------------------------------------------------------- #
class TemperatureScaler:
    """p_cal = sigmoid(g(z) / T) with z = log L(attack) - log L(normal).

    For two classes this is softmax([log L_n, log L_a] / T). T is one scalar fit
    by NLL on a held-out labelled split; T > 0 never changes the label.

    compress=True applies g(z) = sign(z) * log(1 + |z|) first. The CRC Gaussians
    are very narrow, so raw |z| reaches 1e3-1e4; a handful of confidently-wrong
    held-out samples then force T to be huge and squash every correct prediction
    to ~0.5 confidence. g() is monotone, so ranking and labels are unchanged."""

    def __init__(self, compress: bool = True):
        self.T = 1.0
        self.compress = compress

    def _g(self, llr):
        z = np.asarray(llr, dtype=np.float64)
        return np.sign(z) * np.log1p(np.abs(z)) if self.compress else z

    def fit(self, llr, y):
        g = self._g(llr)
        y = np.asarray(y, dtype=np.float64)

        def nll(log_t):
            z = g / math.exp(log_t)
            return np.mean(y * np.logaddexp(0.0, -z) + (1.0 - y) * np.logaddexp(0.0, z))

        res = minimize_scalar(nll, bounds=(-6.0, 14.0), method="bounded")
        self.T = float(math.exp(res.x))
        return self

    def prob(self, llr):
        return sigmoid(self._g(llr) / self.T)


class StackedVote:
    """Learned encoder/decoder fusion on the held-out labelled split.

    z = a_en * g(llr_en) + a_de * g(llr_de) + b,  a_en, a_de >= 0,  p = sigmoid(z)
    with g(z) = sign(z) log(1 + |z|). Fit by logistic NLL (3 parameters). A branch
    that is wrong on held-out data gets a weight near 0, so a degraded branch can
    no longer dominate the vote however extreme its likelihood ratios are."""

    def __init__(self):
        self.a_en, self.a_de, self.b = 1.0, 1.0, 0.0
        self.fitted = False

    @staticmethod
    def _g(z):
        z = np.asarray(z, dtype=np.float64)
        return np.sign(z) * np.log1p(np.abs(z))

    def fit(self, llr_en, llr_de, y, init=(1.0, 1.0)):
        from scipy.optimize import minimize
        ge, gd = self._g(llr_en), self._g(llr_de)
        y = np.asarray(y, dtype=np.float64)

        def nll(w):
            z = w[0] * ge + w[1] * gd + w[2]
            return np.mean(y * np.logaddexp(0.0, -z) + (1.0 - y) * np.logaddexp(0.0, z))

        res = minimize(nll, x0=[init[0], init[1], 0.0], method="L-BFGS-B",
                       bounds=[(0.0, None), (0.0, None), (None, None)])
        self.a_en, self.a_de, self.b = map(float, res.x)
        self.fitted = (self.a_en + self.a_de) > 1e-6
        return self

    def logit(self, llr_en, llr_de):
        return self.a_en * self._g(llr_en) + self.a_de * self._g(llr_de) + self.b


def entropy(p_attack) -> np.ndarray:
    """H(p) = -p_n log p_n - p_a log p_a, normalised to [0,1] by ln 2."""
    p = np.clip(np.asarray(p_attack, dtype=np.float64), 1e-12, 1 - 1e-12)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p)) / LN2


def expected_calibration_error(p_attack, y, n_bins: int = 15) -> float:
    p = np.asarray(p_attack, dtype=np.float64)
    y = np.asarray(y)
    pred = (p > 0.5).astype(int)
    conf = np.where(pred == 1, p, 1 - p)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def brier(p_attack, y) -> float:
    return float(np.mean((np.asarray(p_attack, dtype=np.float64) - np.asarray(y)) ** 2))


class ConformalScorer:
    """Split-conformal nonconformity s = 1 - p_cal(label) on the held-out split.

    pvalue(p, label) gives the credibility of a pseudo-label (q_conformal in
    U(x)); set_size(...) == 2 means both labels are plausible at level alpha."""

    def fit(self, p_attack_cal, y_cal):
        p = np.asarray(p_attack_cal, dtype=np.float64)
        y = np.asarray(y_cal)
        self.scores = np.sort(1.0 - np.where(y == 1, p, 1.0 - p))
        return self

    def pvalue(self, p_attack, label):
        p = np.asarray(p_attack, dtype=np.float64)
        s = 1.0 - np.where(np.asarray(label) == 1, p, 1.0 - p)
        n = len(self.scores)
        ge = n - np.searchsorted(self.scores, s, side="left")
        return (ge + 1.0) / (n + 1.0)

    def set_size(self, p_attack, alpha: float = 0.1):
        return (self.pvalue(p_attack, 0) > alpha).astype(int) + (self.pvalue(p_attack, 1) > alpha).astype(int)


# --------------------------------------------------------------------------- #
# Score engine: latent novelty d_M  (PPT slide 10)
# --------------------------------------------------------------------------- #
class LatentNovelty:
    """d_M(z) = sqrt((z-mu)^T Sigma^-1 (z-mu)) w.r.t. the trusted-normal cloud.

    mu / Sigma come from the initial labelled normals (Ledoit-Wolf shrinkage
    keeps Sigma invertible). The novelty *percentile* is taken against held-out
    labelled normals, so 0.99 means "farther than 99% of genuine normals"."""

    def fit(self, z_trusted_normal: np.ndarray, z_holdout_normal: np.ndarray):
        lw = LedoitWolf().fit(z_trusted_normal)
        self.mu, self.prec = lw.location_, lw.precision_
        self.ref = np.sort(self.distance(z_holdout_normal))
        return self

    def distance(self, z: np.ndarray) -> np.ndarray:
        d = np.asarray(z, dtype=np.float64) - self.mu
        return np.sqrt(np.clip(np.einsum("ij,jk,ik->i", d, self.prec, d), 0.0, None))

    def percentile(self, d_m: np.ndarray) -> np.ndarray:
        return ecdf(self.ref, d_m)


# --------------------------------------------------------------------------- #
# Latent drift monitor  (PPT slide 11, report Eq. 4)
# --------------------------------------------------------------------------- #
def psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10, eps: float = 1e-4,
        bias_correct: bool = True) -> float:
    """Mean over latent dimensions of PSI = sum_i (c_i - r_i) ln(c_i / r_i),
    with quantile bins taken from the reference.

    bias_correct: PSI of two samples from the SAME distribution is not 0; it is
    about (B-1)(1/n_ref + 1/n_cur) (chi-square approximation). That expectation is
    subtracted, and fewer bins are used when the reference is small, so that a
    tiny held-out split does not read as permanent drift."""
    if bias_correct:
        n_bins = int(min(n_bins, max(4, len(ref) // 25)))
    vals = []
    q = np.linspace(0, 1, n_bins + 1)
    for j in range(ref.shape[1]):
        edges = np.unique(np.quantile(ref[:, j], q))
        if len(edges) < 3:
            continue
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.clip(np.histogram(ref[:, j], edges)[0] / len(ref), eps, None)
        c = np.clip(np.histogram(cur[:, j], edges)[0] / len(cur), eps, None)
        v = float(np.sum((c - r) * np.log(c / r)))
        if bias_correct:
            v = max(0.0, v - (len(edges) - 2) * (1.0 / len(ref) + 1.0 / len(cur)))
        vals.append(v)
    return float(np.mean(vals)) if vals else 0.0


class DriftMonitor:
    """Per-batch drift D_t against two references:
         frozen : held-out labelled normals from day 1 (never changes)
         slow   : reservoir of ACCEPTED-normal inputs; each round only a
                  fraction `ema_alpha` of it is replaced (exponential decay),
                  so no single batch can redefine "normal".
       D_raw = min(PSI_frozen, PSI_slow)  -> a permanent, legitimate shift is
       eventually absorbed by the slow reference and stops alarming.
       D_t   = rolling mean of D_raw over `window` batches (sustained drift).
       Latents are recomputed with the current model every round, because the
       model itself is fine-tuned online.  Drift never flips a label; it only
       lowers trust inside the fuzzy triage."""

    def __init__(self, window=3, ema_alpha=0.1, reservoir_cap=5000, n_bins=10,
                 min_samples=50, seed=0):
        self.window, self.ema_alpha, self.cap = window, ema_alpha, reservoir_cap
        self.n_bins, self.min_samples = n_bins, min_samples
        self.rng = np.random.default_rng(seed)
        self.history = []

    def init(self, frozen_x):
        """frozen_x: tensor/array of trusted normal INPUTS (not latents)."""
        self.frozen_x = frozen_x
        idx = self.rng.permutation(len(frozen_x))[: self.cap]
        self.reservoir_x = frozen_x[idx].clone() if hasattr(frozen_x, "clone") else frozen_x[idx].copy()
        self.history = []

    def measure(self, z_frozen, z_slow, z_cur):
        if len(z_cur) < self.min_samples:
            raw = self.history[-1] if self.history else 0.0
            pf = ps = wd = float("nan")
        else:
            pf = psi(z_frozen, z_cur, self.n_bins)
            ps = psi(z_slow, z_cur, self.n_bins)
            raw = min(pf, ps)
            wd = float(np.mean([wasserstein_distance(z_frozen[:, j], z_cur[:, j])
                                for j in range(z_cur.shape[1])]))
        self.history.append(raw)
        d_t = float(np.mean(self.history[-self.window:]))
        return {"D_t": d_t, "D_raw": raw, "psi_frozen": pf, "psi_slow": ps, "wasserstein": wd}

    def update_reservoir(self, x_new):
        n_new, n_res = len(x_new), len(self.reservoir_x)
        k = min(int(round(self.ema_alpha * n_res)), n_new)
        if k <= 0:
            return
        dst = self.rng.choice(n_res, k, replace=False)
        src = self.rng.choice(n_new, k, replace=False)
        if hasattr(self.reservoir_x, "clone"):
            import torch
            dev = self.reservoir_x.device
            self.reservoir_x[torch.as_tensor(dst, device=dev)] = x_new[torch.as_tensor(src, device=x_new.device)].to(dev)
        else:
            self.reservoir_x[dst] = x_new[src]


# --------------------------------------------------------------------------- #
# XAI: SHAP via surrogate + agreement with IG  (PPT slide 13)
# --------------------------------------------------------------------------- #
class SurrogateExplainer:
    """Lightweight LightGBM surrogate that mimics the frozen AOC-IDS anomaly
    score F(x) = 1 - cos(enc(x), prototype); TreeSHAP attributions come from
    LightGBM's native pred_contrib (no `shap` package needed). Falls back to
    shap.TreeExplainer + sklearn GBR if LightGBM is missing."""

    def __init__(self, seed: int = 0, n_estimators: int = 200):
        self.seed, self.n_estimators = seed, n_estimators
        self.backend, self.model, self.fidelity = None, None, float("nan")
        try:
            import lightgbm  # noqa: F401
            self.backend = "lightgbm"
        except ImportError:
            try:
                import shap  # noqa: F401
                self.backend = "shap+sklearn"
            except ImportError:
                self.backend = None

    @property
    def available(self) -> bool:
        return self.backend is not None

    def fit(self, x, f, x_val, f_val) -> float:
        if self.backend == "lightgbm":
            import lightgbm as lgb
            self.model = lgb.LGBMRegressor(
                n_estimators=self.n_estimators, learning_rate=0.05, num_leaves=31,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                random_state=self.seed, verbose=-1)
            self.model.fit(x, f)
        elif self.backend == "shap+sklearn":
            import shap
            from sklearn.ensemble import GradientBoostingRegressor
            self.model = GradientBoostingRegressor(n_estimators=150, max_depth=4, subsample=0.8,
                                                   random_state=self.seed).fit(x, f)
            self._explainer = shap.TreeExplainer(self.model)
        else:
            raise RuntimeError("Install lightgbm (preferred) or shap for the XAI module")
        self.fidelity = float(r2_score(f_val, self.model.predict(x_val)))
        return self.fidelity

    def shap_values(self, x) -> np.ndarray:
        if self.backend == "lightgbm":
            return np.asarray(self.model.predict(x, pred_contrib=True))[:, :-1]
        return np.asarray(self._explainer.shap_values(x))


def explanation_agreement(r_ig: np.ndarray, r_shap: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """A_XAI = 1 - ||r_IG - r_SHAP||_1 / (||r_IG||_1 + ||r_SHAP||_1 + eps).

    Each attribution vector is first L1-normalised: IG (baseline = normal mean)
    and surrogate SHAP (baseline = E[f]) live on different scales, and without
    normalisation magnitude alone would drive the score."""
    a = r_ig / (np.abs(r_ig).sum(axis=1, keepdims=True) + eps)
    b = r_shap / (np.abs(r_shap).sum(axis=1, keepdims=True) + eps)
    num = np.abs(a - b).sum(axis=1)
    den = np.abs(a).sum(axis=1) + np.abs(b).sum(axis=1) + eps
    return 1.0 - num / den


def top_features(attr_row: np.ndarray, names, k: int = 3):
    idx = np.argsort(-np.abs(attr_row))[:k]
    return [names[i] for i in idx]


# --------------------------------------------------------------------------- #
# Fuzzy pseudo-label triage  (PPT slide 14, report Sec. 5.6, Table 2)
# --------------------------------------------------------------------------- #
def ramp_up(x, a, b):
    return np.clip((np.asarray(x, dtype=np.float64) - a) / (b - a), 0.0, 1.0)


def ramp_down(x, a, b):
    return 1.0 - ramp_up(x, a, b)


@dataclass
class FuzzyConfig:
    # membership breakpoints (manual for now; PSO/GA tuning is future work)
    conf_high: tuple = (0.85, 0.97)     # calibrated confidence of the pseudo-label
    conf_low: tuple = (0.60, 0.80)
    drift_high: tuple = (0.10, 0.25)    # PSI: <0.1 stable, >0.25 significant shift
    novelty_high: tuple = (0.90, 0.99)  # percentile of d_M vs held-out normals
    agree_high: tuple = (0.10, 0.40)    # percentile of A_XAI vs held-out split
    disagree_high: tuple = (0.20, 0.50)  # |p_enc - p_dec|
    weights: tuple = (0.4, 0.2, 0.2, 0.2)  # w_c, w_d, w_q, w_a in R
    r_max: float = 0.5                  # accept only if risk R <= r_max
    min_strength: float = 0.05          # below this no rule fires -> hold (quarantine)
    conf_gate: float = 0.95             # threshold for the calibrated-confidence-only ablation
    accept_cap: float = 1.0             # max fraction of a batch admitted (rate cap)
    accept_needs_agreeing_judges: bool = True
    # --- class-aware evidence (added after the UNSW signal analysis) ---
    # d_M measures distance from the NORMAL cloud, so its meaning depends on the
    # pseudo-label: a "normal" far from the cloud is suspicious, an "attack" that
    # sits close to it is suspicious. On UNSW: AUROC 0.925 (pred normal, high = bad)
    # and 0.917 (pred attack, LOW = bad) vs 0.36 when used class-blind.
    class_aware: bool = True
    novelty_low_attack: tuple = (0.90, 0.99)   # attack label suspicious if novelty pct below this ramp
    conf_high_attack: tuple = None             # None -> same as conf_high
    # A_XAI explains the anomaly score; for a "normal" verdict the score is ~0 and
    # attributions are noise (AUROC 0.22, inverted), for "attack" it works (0.83).
    agreement_for: str = "attack"              # attack | both


RULE_TEXT = {
    "A1": "high-confidence + low-drift + high-agreement -> ACCEPT",
    "Q1": "medium-confidence + high-novelty -> QUARANTINE",
    "R1": "high-confidence + high-drift -> REVIEW",
    "R2": "low-confidence + (high-novelty | judge-disagreement) -> REVIEW",
    "Q0": "no rule fired strongly -> QUARANTINE (hold)",
    "Q2": "accept rule fired but risk R > r_max -> QUARANTINE",
    "Q3": "batch admission cap reached -> QUARANTINE",
    "Q4": "confident but latent position contradicts the label -> QUARANTINE",
    "C1": "calibrated confidence >= gate -> ACCEPT",
    "C0": "calibrated confidence < gate -> QUARANTINE",
    "ALL": "unconditional admission (baseline)",
}


class FuzzyTriage:
    def __init__(self, cfg: FuzzyConfig):
        self.cfg = cfg

    def memberships(self, conf, drift, novelty, agreement, disagree, pred=None):
        c = self.cfg
        n = len(conf)
        aware = c.class_aware and pred is not None
        pred = np.zeros(n, dtype=int) if pred is None else np.asarray(pred)
        is_att = pred == 1
        ch_a = c.conf_high_attack or c.conf_high
        conf_high = ramp_up(conf, *c.conf_high)
        if aware:
            conf_high = np.where(is_att, ramp_up(conf, *ch_a), conf_high)
        nov_n = ramp_up(novelty, *c.novelty_high)
        susp = np.where(is_att, ramp_down(novelty, *c.novelty_low_attack), nov_n) if aware else nov_n
        agr = np.asarray(agreement, dtype=np.float64)
        agree_high = ramp_up(agr, *c.agree_high)
        if aware and c.agreement_for == "attack":
            agree_high = np.where(is_att, agree_high, 1.0)
        mu = {
            "conf_high": conf_high,
            "conf_low": ramp_down(conf, *c.conf_low),
            "drift_high": ramp_up(drift, *c.drift_high),
            "nov_high": susp,              # "latent position inconsistent with the label"
            "agree_high": agree_high,
            "dis_high": ramp_up(disagree, *c.disagree_high),
        }
        mu["conf_med"] = np.clip(1.0 - np.maximum(mu["conf_high"], mu["conf_low"]), 0.0, 1.0)
        return mu, aware

    def __call__(self, conf, drift, novelty, agreement, disagree, gate: str = "fuzzy", pred=None):
        c = self.cfg
        n = len(conf)
        drift = np.broadcast_to(np.asarray(drift, dtype=np.float64), (n,))
        mu, aware = self.memberships(conf, drift, novelty, agreement, disagree, pred)
        w_c, w_d, w_q, w_a = c.weights
        # Auditable risk score. NOTE: the PPT writes w_c*mu_conf; for R to be a
        # *risk*, the confidence term must be LOW confidence, i.e. 1 - mu_conf_high.
        risk = (w_c * (1.0 - mu["conf_high"]) + w_d * mu["drift_high"]
                + w_q * mu["nov_high"] + w_a * (1.0 - mu["agree_high"]))

        if gate == "all":
            action = np.full(n, ACCEPT)
            rule = np.full(n, "ALL", dtype=object)
        elif gate == "conf":
            ok = np.asarray(conf) >= c.conf_gate
            action = np.where(ok, ACCEPT, QUARANTINE)
            rule = np.where(ok, "C1", "C0").astype(object)
        elif gate == "fuzzy":
            acc_terms = [mu["conf_high"], 1.0 - mu["drift_high"], mu["agree_high"]]
            if c.accept_needs_agreeing_judges:
                acc_terms.append(1.0 - mu["dis_high"])
            if aware:
                acc_terms.append(1.0 - mu["nov_high"])
            strengths = [
                np.minimum.reduce(acc_terms),                                   # A1
                np.minimum(mu["conf_med"], mu["nov_high"]),                      # Q1
                np.minimum(mu["conf_high"], mu["drift_high"]),                   # R1
                np.minimum(mu["conf_low"], np.maximum(mu["nov_high"], mu["dis_high"])),  # R2
            ]
            acts, names = [ACCEPT, QUARANTINE, REVIEW, REVIEW], ["A1", "Q1", "R1", "R2"]
            if aware:
                strengths.append(np.minimum(mu["conf_high"], mu["nov_high"]))   # Q4
                acts.append(QUARANTINE); names.append("Q4")
            s = np.stack(strengths)
            best = s.argmax(axis=0)
            strength = s.max(axis=0)
            action = np.array(acts)[best]
            rule = np.array(names, dtype=object)[best]
            weak = strength < c.min_strength
            action[weak], rule[weak] = QUARANTINE, "Q0"
            risky = (action == ACCEPT) & (risk > c.r_max)
            action[risky], rule[risky] = QUARANTINE, "Q2"
        else:
            raise ValueError("gate must be all | conf | fuzzy")

        # rate cap: keep the lowest-risk accepted samples
        if c.accept_cap < 1.0:
            acc = np.flatnonzero(action == ACCEPT)
            max_acc = int(math.floor(c.accept_cap * n))
            if len(acc) > max_acc:
                drop = acc[np.argsort(risk[acc])[max_acc:]]
                action[drop], rule[drop] = QUARANTINE, "Q3"
        return {"action": action, "risk": risk, "rule": rule, "mu": mu}
