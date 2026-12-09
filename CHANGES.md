# UEFT-IDS: changes made to the AOC-IDS code (present scope only)

The original `online_training.py` and `utils.py` are left as they were, for reference.
All new work is in 8 new files:

| File | Role |
|---|---|
| `data_pipeline.py` | Leakage-safe normalisation, keeps feature names, sets paper defaults per dataset |
| `model_core.py` | AOC-IDS core, kept true to the paper: CRC loss (Eq. 1–2), and the two-Gaussian decision split into `fit()` / `score()` so it exposes its evidence |
| `trust_layer.py` | New modules (numpy/sklearn): temperature scaling, entropy, conformal, ECE, Mahalanobis novelty, PSI drift monitor, LightGBM SHAP surrogate, A_XAI, fuzzy triage |
| `trust_engine.py` | Integrated Gradients, plus wiring the trust layer into each stream round |
| `run_uefids.py` | One runner for the baseline and every ablation preset; logs and summaries over several seeds |
| `compare_runs.py` | Combines several runs into one ablation table |
| `analyze_signals.py` | Per-signal error AUROC, and an offline triage simulator / grid search for thresholds (training stream only) |
| `distill_check.py` | CPU-only check of a supervised "student" (LightGBM) trained on seed + trust-accepted pseudo-labels vs seed-only / all-noisy / oracle, scored on the test CSV |

**Out of scope** (listed as planned/future in the PPT and report): feature-stability screening, CTGAN/VAE augmentation, PSO/GA tuning, shifted-stream construction. None of these are implemented.

---

## 1. Baseline fixes (the paper is the reference)

| # | Problem found in the released code | Change | How to get the old behaviour |
|---|---|---|---|
| B1 | The CSVs are **not normalised** (values up to 6e9). `SplitData` fits a **separate MinMaxScaler on the test file**, so the test set is scaled with its own min/max (leakage + inconsistent scale) | Scaler is fit once and applied to both train and test. `train` (default) = fit on the training CSV. `seed` = fit on the initial labelled 20% only (report Eq. 1), with clipping | `--norm_fit legacy` |
| B2 | `CRCLoss` keeps i = j among the positive pairs (logit set to 0). Paper Eq. 2 sums over j ≠ i, divided by l_n(l_n−1) | `PaperCRCLoss` excludes the diagonal | `--crc_variant repo` |
| B3 | README runs UNSW with `--epochs 800 --epoch_1 1`. Paper Sec. IV-A-3 says epoch0 = 300, epoch1 = 3, λ = 5%, interval 2784 | Paper values are the defaults per dataset (NSL: 4 / 1 / 20% / 2000) | pass the flags yourself |
| B4 | No mean over seeds is computed (the paper reports the average of 5 rounds) | `per_seed.csv` and `summary.json` with mean ± SD over `--seeds` (default 5, seeds 5009–5013) | – |
| B5 | Vote compares float32 `exp(log_prob)`. A sample far from **both** Gaussians underflows to 0 vs 0 and is voted **normal** | Kept by default so comparisons stay fair. The trust layer always uses float64 log-likelihood ratios, so such samples get low confidence and go to REVIEW | `--logspace_decision` fixes it for both modes |
| B6 | On CPU, `torch.as_tensor` shares memory, so the random flip also corrupted `y_train_detection` (on GPU it is a copy) | Pool labels are kept as separate copies | – |

To reproduce the repo exactly, run `--preset baseline --norm_fit legacy --crc_variant repo`. Report the effect of B1/B2 on the baseline as a finding. Then run **every** comparison (baseline and ours) with the same `--norm_fit` / `--crc_variant`.

---

## 2. New modules → report / PPT mapping

| Report § / PPT slide | Implemented as | What it computes |
|---|---|---|
| 5.4 / slide 4: frozen CRC learner | `model_core.AE` + CRC, unchanged dims, τ = 0.02, SGD 0.001, batch 128 | Architecture and loss stay the same. It still fine-tunes, but **only on ACCEPT samples** |
| 5.5 / slide 10: score engine | `GaussianDecision.score`, `LatentNovelty` | `s_G = log L(normal)/L(attack)`; `Δ_ED = abs(p_enc − p_dec)` (calibrated); `d_M` = Mahalanobis of the L2-normalised encoder latent vs the initial labelled normals (Ledoit-Wolf covariance), turned into a percentile vs held-out normals |
| 5.5 / slide 11: drift monitor | `DriftMonitor` | Bias-corrected PSI per latent dimension (up to 10 quantile bins), averaged, on **all** batch samples. Two references: **frozen** = the whole held-out split; **slow** = reservoir of recent traffic where 10% is replaced per round (an EMA). See decision 5. `D_raw = min(PSI_frozen, PSI_slow)`, `D_t` = rolling mean over 3 rounds. Wasserstein is also logged |
| 5.5 / slide 12: calibration | `TemperatureScaler`, `entropy`, `ConformalScorer`, `expected_calibration_error` | `p_cal = sigmoid(g(llr)/T)` with g = sign·log1p(abs) (the two-class form of softmax(z/T); see decision 9). Separate T for encoder and decoder, refit **every round** on the held-out split. `H(p)` normalised by ln 2. Split-conformal credibility (`q_conformal`) and prediction-set size. ECE before and after calibration |
| 5.6 / slide 13: XAI | `SurrogateExplainer`, `integrated_gradients`, `explanation_agreement` | `F(x) = 1 − cos(enc(x), prototype)`. A LightGBM surrogate mimics F (refit every 5 rounds, R² fidelity logged) and gives TreeSHAP values through `pred_contrib`. IG on F: 32 steps, trapezoid rule, baseline x′ = mean of the trusted normals. A_XAI is computed on L1-normalised attributions |
| 5.6 / slide 14, Table 2: fuzzy triage | `FuzzyTriage` | Ramp memberships and min/max rules A1 / Q1 / R1 / R2 (from the PPT table), risk score R, risk gate (R ≤ 0.5), rate cap |
| 5.7: controlled update | `run_uefids.run_seed` | `D_{t+1} = D_t ∪ A_t`. QUARANTINE / REVIEW samples are logged and never trained on. With `full`: confidence-weighted, class-balanced `WeightedRandomSampler`, at most 80% of a batch admitted, and the labelled seed always stays in the pool (trusted replay) |
| 5.7: evaluation | `run_uefids` + `compare_runs` | Acc, P, R, F1, macro-F1, FPR/FNR, per-family recall (NSL), ECE / Brier raw vs calibrated, accepted-label precision, contamination rate, coverage, error capture, D_t curve, A_XAI, surrogate R², time per round, overhead vs baseline |

### Design decisions where the report/PPT were ambiguous (check these with your guide)
1. **Risk score sign.** The PPT writes `R = w_c·μ_conf + …`, but high confidence must *lower* risk. The code uses `w_c·(1 − μ_conf_high)`. Fix the formula in the report.
2. **Calibration data.** Temperature and conformal need held-out labels. In the trust presets, 10% of the 20% seed is carved out (`--calib_frac`), so ours trains on 18%, not 20%. This is a small handicap against the baseline. The baseline still uses the full 20%.
3. **Novelty and agreement as percentiles** against the held-out split. This makes the thresholds independent of scale, since raw d_M and A_XAI ranges change as the model is fine-tuned.
4. **Accept rule** = high confidence ∧ low drift ∧ high agreement (PPT) **∧ low encoder/decoder disagreement**. Slide 8 calls disagreement "genuinely ambiguous". Turn it off with `FuzzyConfig.accept_needs_agreeing_judges=False`.
5. **Drift monitor (bug found and fixed).** The original design compared the batch's *predicted normals* with held-out *true normals*. About 30% of predicted normals are misclassified attacks, so this read as permanent drift even in the iid stream: mean D_t was 0.159 at 20% labels, 0.248 at 5% and 0.344 at 2%, against an alarm level of 0.10. Rule R1 ("high confidence + high drift → REVIEW") then removed 28% of the stream at 20% and *everything* at 2%. Fix (`--drift_mode all`, default): compare **all** batch latents with the **whole** held-out split (same class mix as the stream); slow reference = reservoir of **all** recent traffic (label-free); PSI is bias-corrected by subtracting its null expectation (B−1)(1/n_ref + 1/n_cur), and uses fewer bins for small references. Synthetic check: the old monitor reads 0.13–0.18 on an iid stream, the new one 0.001–0.007, and the new one still detects a 0.5-SD shift (0.16–0.19). Old behaviour: `--drift_mode pred_normal`. **All trust-preset results above were produced with the old monitor.**
6. **Prototype** still comes from the initial labelled normals only (Alg. 1, line 5). For the MLE pool, see item 10.
7. **Encoder/decoder vote stays the paper's.** After the 5-seed UNSW run, three vote alternatives were tried on single seeds: calibrated confidence, a held-out-learned fusion, and a held-out accuracy gate (formerly `--vote calibrated|stacked|gated`). None is used, and the paper vote is the only one in the code: the alternatives were removed in the clean-up and remain in git history (commit `67e6bf6`). Reason: the held-out split comes from the TRAINING CSV, while UNSW's test CSV is distribution-shifted. The encoder scored about 0.92 on held-out data in every run, but fell to about 0.77 on test in the failing runs, so no held-out check could see the failure. Also, these alternatives were judged by looking at test results, so adopting one would amount to tuning on the test set. **Reported finding:** every run where the encoder branch degraded on test (FPR 13–33%) had held-out temperature T_en ≈ 4, against ≈ 0.6 in healthy runs. T_en needs no test labels, so it is an in-distribution early-warning signal for shift fragility under selective adaptation. A T_en-based gate may only be claimed if its rule is fixed in advance and evaluated on unseen seeds (5014–5018). Logged per run: `acc_en_*`, `acc_de_*`, `frac_encoder_votes`, `acc_test_repo_vote`, `T_en`, `T_de`.
8. **No reconstruction term r(x).** The baseline has no reconstruction loss, and the report says it is used only if an auxiliary head is added.
9. **Calibration on a compressed logit (fix after the first UNSW run).** The CRC Gaussians are so narrow that the raw log-likelihood ratio reaches ±1e3. A few confidently wrong held-out samples then forced T to around 100, which squashed all confidence to about 0.6. The results were calibrated ECE worse than raw (0.195 vs 0.149), only 47% coverage, and hard normals blocked, giving FPR of 31%. Temperature scaling now acts on sign(llr)·log(1+|llr|), which is monotone, so labels are unchanged. Old behaviour: `--calib_logit raw`.
10. **Gaussian MLE pool = all observed data** (`--gauss_pool all`, the default), as in paper Alg. 1. This is label-free statistics only; quarantined samples still never change a network weight. Old behaviour: `--gauss_pool trusted`.
11. **Class-aware evidence (after the UNSW signal analysis, seed 5009 training stream).** d_M measures distance from the *normal* cloud, so it means opposite things per pseudo-label. A "normal" far away is suspicious (AUROC 0.925); an "attack" close by is suspicious (AUROC 0.917 when flipped). Used class-blind it scored 0.36, and the old Q1 rule quarantined 45% of the stream. A_XAI works for attack labels (0.83) but not for normal ones (0.22): for a "normal" verdict the anomaly score is about 0, so both attributions are noise. So: novelty is suspicious when HIGH for normal labels and LOW for attack labels (`--novelty_low_attack`); agreement is used for attack labels only (`--agreement_for attack`); confidence has separate breakpoints per class (`--conf_high_attack`); new rule Q4 = confident but in the wrong latent region → QUARANTINE. The old behaviour is `--class_blind` (keep it as an ablation row). Thresholds are chosen with `analyze_signals.py --search` on the training stream, then fixed for all seeds and presets.
12. **Novelty override: decision-level evidence fusion (`--novelty_override θ`, trust presets, default off).** The triage uses label-aware novelty only to decide what to learn from. But on the UNSW training stream, attacks wrongly called normal (96% of all errors) have median novelty 0.927, against 0.487 for genuine normals. So a NORMAL verdict with novelty percentile > θ is re-labelled ATTACK, both for stream pseudo-labels and for final test decisions. θ is chosen with `analyze_signals.py` (section 5) on the TRAINING stream log and must look good in both halves of the stream. Logged: `n_override`, `override_precision` per round; `acc_test_no_override`, `n_override_test`.
14. **Optional log1p input transform (`--input_tf log1p`, default `none`).** Added after reviewing a parallel implementation whose UNSW gain came mainly from log1p inputs given to its method but not to its baseline. Here it is a preprocessing option for **every** arm (baseline included), so any gain from it is not attributed to the triage. Element-wise, so it uses no train or test statistics.
15. **Optional quarantine re-scoring (`--requeue K`, default 0).** Idea taken from the parallel implementation: a QUARANTINE sample is re-scored in up to K later rounds with the updated model and joins the pool if the triage now ACCEPTs it (REVIEW samples are never re-scored). Re-scoring passes this round's drift reading to `TrustEngine.assess(..., drift_info=...)`, so the drift monitor is measured once per round as before. Promoted samples count in coverage, accepted precision and contamination.
16. **Threshold-free test metrics (always logged, no behaviour change).** AUROC, AUPRC and FPR at 95% TPR of the detector score log L(attack)/L(normal); `cal_*` versions use the calibrated probability (trust presets).
17. **Shifted-stream evaluation (`--shift family|benign`, `--shift_group`, `--shift_at`; default `none`).** A group (an NSL attack family from `labels5`, or the normal rows of one one-hot service/protocol column) is removed from the labelled seed and from the first `shift_at` of the stream, then shuffled into the rest. Family labels are loaded as `RawData.family_train` and used only to choose rows, never as features. The helper `make_shifted_stream` uses its own RNG, so runs without `--shift` are bit-identical to before. Checked offline on the real CSVs: no group row in the seed or before the injection point, no rows lost or duplicated, deterministic per seed.
13. **What to expect from drift here.** In the random-order in-domain stream, seed and stream are iid, so expect `D_t` ≈ 0.01–0.03 and the drift rules to rarely fire. That is correct behaviour. The drift monitor pays off in the shifted-stream experiments (future work).

### ★★ FINAL UNSW-NB15 TABLE (5 seeds 5009–5013, official test CSV, paired t-tests vs AOC-IDS on identical seeds, fixed drift monitor)
| Labels | Method | F1 | Acc | FPR | Recall | ECE | Contamination | Time |
|---|---|---|---|---|---|---|---|---|
| 20% | AOC-IDS baseline | 90.35 ± 0.63 | 89.83 | 6.23% | 86.62% | 0.097 (raw) | 15.2% | 2249 s |
| | Supervised GBM (seed only) | 89.55 ± 0.20 | 87.37 | 26.0% | – | – | – | – |
| | **Ours: full triage** | 90.28 ± 0.48 (p = 0.85) | 89.75 | **6.31%** | 86.53% | **0.057** | **0.65%** | **1603 s (−29%)** |
| | Ours: triage + override | 90.47 ± 0.34 (p = 0.62) | 89.50 | 11.76% | 90.52% | 0.059 | 1.08% | 2074 s |
| 10% | AOC-IDS baseline | 88.95 ± 0.61 | 87.90 | 12.75% | 88.43% | 0.118 (raw) | 15.6% | 1976 s |
| | Supervised GBM (seed only) | 89.45 ± 0.12 | 87.23 | 26.4% | – | – | – | – |
| | **Ours: full triage** | 89.53 ± 0.82 (+0.58, p = 0.38) | 88.75 | **9.53%** | 87.36% | 0.085 | **0.62%** | 1428 s |
| | Ours: triage + override | **89.97 ± 0.27 (+1.02, p = 0.015)** | **89.06 (p = 0.016)** | 10.93% | 89.06% | 0.070 | 1.21% | 1926 s |
| 5% | AOC-IDS baseline | 85.99 ± 0.34 | 85.75 | 6.42% | 79.36% | 0.141 (raw) | 21.2% | 1835 s |
| | Supervised GBM (seed only) | 89.23 ± 0.38 | 86.96 | 26.6% | – | – | – | – |
| | **Ours: full triage** | **90.00 ± 0.31 (+4.01, p = 0.0001)** | **89.10 (+3.35, p = 0.001)** | 10.81% | **89.02% (+9.7)** | 0.084 | 0.82% | 1954 s |
| | Ours: triage + override | 89.50 ± 0.48 (+3.51, p = 0.0001) | 88.29 (p = 0.001) | 14.53% | 90.60% | 0.066 | 1.46% | 1781 s |

Reading: (1) **20%**: full triage matches AOC-IDS on every detection metric, *including FPR*, while cutting calibration error by 41%, learning 96% fewer wrong labels and running 29% faster. (2) **10%**: both variants gain; the override variant's +1.0 F1 / +1.2 acc is significant (5/5 seeds), and full triage's +0.6 is not (seed SD 0.82). (3) **5%**: both variants gain strongly (5/5 seeds), and full triage is best (+4.0 F1, +3.35 acc, recall +9.7 points). (4) The override variant consistently raises FPR. The two variants differ significantly only at 5% (full triage better: F1 p = 0.046, acc p = 0.007). Both variants are reported because the choice between them was made after seeing test results.

**UNSW 2% labels (added, 5 seeds):** AOC-IDS F1 78.69 ± 3.02 / acc 78.53 / FPR 14.7% / recall 73.0% / ECE 0.214 → **ours (full triage) F1 88.95 ± 0.55 (+10.26, p = 0.0015) / acc 88.35 (+9.82, p = 0.0002) / FPR 7.8% / recall 85.2% / ECE 0.091**; 5/5 seeds up; contamination 25.7% → 1.1%.

### ★★ NSL-KDD TABLE (5 seeds, official KDDTest+, full triage, no override; thresholds auto-tuned on the seed-5009 NSL training-stream log)
NSL thresholds (from `analyze_signals.py --search`, training stream only): `--conf_high 0.75 0.8 --conf_high_attack 0.84 0.89 --novelty_high 0.9 0.99 --novelty_low_attack 0.5 0.8 --agree_high 0.05 0.2 --r_max 0.6`

| Labels | AOC-IDS F1 | **Ours F1** | Δ F1 (p) | Acc (base → ours) | FPR (base → ours) | Seeds up | F1 SD (base → ours) | Contamination |
|---|---|---|---|---|---|---|---|---|
| 20% | 90.76 ± 0.79 | 90.59 ± 0.66 | −0.17 (p = 0.33) | 88.87 → 88.74 | 20.5% → 19.9% | 2/5 | 0.79 → 0.66 | 28.3% → 4.3% |
| 10% | 89.32 ± 2.20 | **90.88 ± 0.40** | +1.56 (p = 0.18) | 87.27 → 89.01 | 21.6% → 20.6% | 4/5 | 2.20 → 0.40 | 29.1% → 4.1% |
| 5% | 89.34 ± 2.71 | **90.71 ± 0.37** | +1.37 (p = 0.29) | 87.39 → 88.73 | 20.9% → 21.6% | 4/5 | 2.71 → 0.37 | 29.1% → 5.3% |
| 2% | 88.87 ± 2.16 | **90.66 ± 1.25** | +1.79 (p = 0.084); macro-F1 +1.98 (p = 0.042) | 86.88 → 88.85 (p = 0.054) | 20.4% → 19.5% | 5/5 | 2.16 → 1.25 | 29.5% → 4.1% |

Supervised GBM on the same labelled seed (NSL, 5 seeds, `reference_results/gbm_seed_only_nsl.csv`): F1 79.06 / 77.38 / 76.59 / 76.49 and acc 79.89 / 78.55 / 77.96 / 77.91 at 20 / 10 / 5 / 2%, FPR about 2.8%. That is about 11–14 F1 below ours. It agrees with the AOC-IDS paper's Table I (XGBoost on NSL: acc 77.95 / F1 76.62): on NSL, supervised models fail on the unseen test attacks.
Per attack family (recall, base → ours): R2L 90.6 → 98.9 (10%), 90.1 → 99.7 (5%), 82.6 → 94.4 (2%); U2R 96.3 → 99.1 / 95.5 → 99.9 / 94.0 → 98.8; at 20% R2L drops 98.9 → 94.4.
**Pooled evidence (all budgets ≤ 10%, both datasets, 30 paired seed comparisons):** F1 improves in 26/30 (sign test p = 6e-5), mean +3.26 F1. NSL alone: 13/15 (p = 0.007).
NSL notes: (1) pseudo-label errors run the *opposite* way to UNSW: on NSL 96% of errors are normals labelled attack (13.6k vs 0.5k), and class-aware evidence covers both directions (pred-attack novelty AUROC 0.98); (2) the novelty override never fires on NSL (it is not part of the method anyway); (3) temperature calibration on the held-out training split does *not* transfer to KDDTest+ (ECE cal 0.16–0.18 vs raw 0.11), because the test set contains attack types unseen in training. Raw ECE of ours is still ≤ baseline. (4) On NSL our runs take about 2× the baseline's time (the XAI surrogate dominates); on UNSW they were 0–29% faster.

### (Superseded by the final table above) MAIN RESULT (current method, UNSW-NB15, 5 seeds 5009–5013, official test CSV, paired t-tests on identical seeds)
Method = `--preset full` + frozen FLAGS + `--novelty_override 0.96` + fixed drift monitor (default). Nothing below was tuned on test data.

| Labels | Metric | AOC-IDS baseline | Supervised GBM (seed only) | **Ours** | Ours − baseline (p) |
|---|---|---|---|---|---|
| 20% | F1 | 90.35 ± 0.63 | 89.55 ± 0.20 | **90.47 ± 0.34** | +0.11 (p = 0.62, tie) |
| | Acc | 89.83 ± 0.45 | 87.37 | 89.50 ± 0.39 | −0.33 (p = 0.17) |
| | FPR | 6.2% | 26.0% | 11.8% | +5.5 pts (p = 0.008) |
| 10% | F1 | 88.95 ± 0.61 | 89.45 ± 0.12 | **89.97 ± 0.27** | **+1.02 (p = 0.015)**, 5/5 seeds up |
| | Acc | 87.90 ± 0.92 | 87.23 | **89.06 ± 0.42** | **+1.16 (p = 0.016)** |
| | FPR | 12.75% | 26.4% | 10.9% | −1.8 pts (p = 0.53) |
| 5% | F1 | 85.99 ± 0.34 | 89.23 ± 0.38 | **89.50 ± 0.48** | **+3.51 (p = 0.0001)**, 5/5 seeds up |
| | Acc | 85.75 ± 0.62 | 86.96 | **88.29 ± 0.59** | **+2.54 (p = 0.001)** |
| | FPR | 6.4% | 26.6% | 14.5% | +8.1 pts (p = 0.005) |

Also: ECE (calibrated) 0.059 / 0.070 / 0.066 vs baseline raw 0.097 / 0.118 / 0.141; pseudo-label contamination 1.1–1.5% vs 15.2–21.2%; accepted precision 97.9–98.6%; coverage 79% / 75% / 68%; D_t ≈ 0.001 (no false drift). No-adaptation control: F1 87.29 ± 2.24 (10%) and 86.03 ± 4.28 (5%); ours is higher on average and far more stable (p = 0.065 / 0.128 at n = 5). Supervised GBM = sklearn HistGradientBoosting on the same labelled seed (`reference_results/gbm_seed_only.csv`).
**Honest weaknesses:** (1) FPR is higher than the AOC-IDS baseline at 20% and 5%; ours trades FPR for recall. (2) The test-time half of the novelty override costs some accuracy on UNSW's shifted test set. Accuracy without the test-time step was 89.94 / 89.37 / 89.35 at 20 / 10 / 5%. But that variant was identified by looking at test results, so it may only be reported as an analysis, not as the method. (3) At 20% labels there is no detection gain.

### ★★ FINAL ABLATION at 5% labels (no override, 5 seeds 5009–5013, paired t-tests on identical seeds)
"No triage" = `full` with `--gate conf --conf_gate 0 --accept_cap 1.0`: every pseudo-label is accepted, the rest of the pipeline is unchanged, and (as in every trust preset) there is no random label flip. `fuzzy` = triage alone (no drift monitor, no XAI agreement, no controlled update). `--no_controlled`, `--no_xai`, `--class_blind` each remove one thing from `full`.

**UNSW-NB15**
| Variant | F1 | Acc | FPR | Recall | Contamination | vs AOC-IDS (F1) | vs full (F1) |
|---|---|---|---|---|---|---|---|
| AOC-IDS baseline (random flip λ = 5%) | 85.99 ± 0.34 | 85.75 | 6.4% | 79.4% | 21.2% | — | — |
| **No triage** (accept every pseudo-label) | 83.07 ± 1.66 | 83.87 | 1.7% | 72.0% | 21.3% | **−2.92 (p = 0.009), 0/5** | **−6.93 (p = 0.001)** |
| Triage alone (`fuzzy`) | 89.44 ± 0.81 | 88.64 | 9.9% | 87.5% | 0.77% | +3.45 (p = 0.002), 5/5 | −0.56 (p = 0.075) |
| Full, class-blind evidence | 89.08 ± 1.23 | 88.67 | 5.8% | 84.2% | 0.64% | +3.09 (p = 0.005), 5/5 | −0.92 (p = 0.13) |
| Full, no XAI | 89.65 ± 0.65 | 88.41 | 14.7% | 91.0% | 0.84% | +3.66 (p = 0.001), 5/5 | −0.35 (p = 0.10) |
| Full, no controlled update | 89.71 ± 0.24 | 89.07 | 7.9% | 86.6% | 0.75% | +3.73 (p = 0.0001), 5/5 | −0.28 (p = 0.27) |
| **Full triage** | **90.00 ± 0.31** | **89.10** | 10.8% | 89.0% | 0.82% | **+4.01 (p = 0.0001), 5/5** | — |

**NSL-KDD**
| Variant | F1 | Acc | Macro-F1 | FPR | Contamination | vs AOC-IDS (F1) | vs full (F1) |
|---|---|---|---|---|---|---|---|
| AOC-IDS baseline (random flip λ = 20%) | 89.34 ± 2.71 | 87.39 | 86.88 | 20.9% | 29.1% | — | — |
| **No triage** (accept every pseudo-label) | 82.47 ± 7.14 | 81.41 | 80.89 | 17.1% | 16.4% | −6.87 (p = 0.14), 1/5 | −8.23 (p = 0.058) |
| Triage alone (`fuzzy`) | 90.73 ± 0.36 | 88.78 | 88.26 | 21.3% | 5.2% | +1.39 (p = 0.28) | +0.02 (p = 0.87) |
| Full, class-blind evidence | 90.25 ± 0.25 | 88.04 | 87.38 | 24.2% | 10.0% | +0.91 (p = 0.50) | **−0.45 (p = 0.034)** |
| Full, no XAI | 90.72 ± 0.34 | 88.76 | 88.23 | 21.6% | 5.3% | +1.38 (p = 0.28) | +0.02 (p = 0.52) |
| **Full triage** | **90.71 ± 0.37** | **88.73** | **88.20** | 21.6% | 5.3% | +1.37 (p = 0.29), 4/5 | — |
(NSL "no controlled update" alone was not run: triage alone already equals full on NSL.)

Reading:
1. **The triage gate is essential.** Accepting every pseudo-label without AOC-IDS's random flip is *worse than the baseline* on both datasets (UNSW −2.92 F1, 0/5 seeds; NSL −6.87, very unstable with R2L recall 50% ± 45). Adding the triage on top of the same pipeline gives +6.9 (UNSW, p = 0.001) and +8.2 (NSL) F1. On UNSW the collapse is silent absorption: FPR drops to 1.7% and recall to 72% as mislabelled attacks are learned as normal. So the triage is a principled replacement for the random flip, which is what keeps AOC-IDS from collapsing.
2. **Class-aware evidence matters.** Class-blind is significantly worse than full on NSL (−0.45, p = 0.034, twice the contamination, FPR 24.2% vs 21.6%) and worse and 4× less stable on UNSW (SD 1.23 vs 0.31; two seeds at 87.5–88.1).
3. **Drift monitor, XAI agreement and controlled update are secondary for accuracy.** On UNSW each removal lowers mean F1 slightly (0.28–0.92, none significant on its own); pooled, full beats the ablated variant in 17/20 paired seed comparisons (sign test p = 0.003; the comparisons share the full-method seeds, so they are not independent). Removing XAI raises UNSW FPR from 10.8% to 14.7%. On NSL they change nothing (Δ ≈ +0.02). In the paper they should be presented for what they demonstrably give: calibrated confidence (ECE), per-alert explanations, a drift alarm that stays quiet on the iid stream (D_t ≈ 0.001), and a small, consistent stability gain on UNSW — not as accuracy sources.
4. Every triage variant cuts seed variance strongly versus the baseline on NSL (SD 0.25–0.37 vs 2.71).
5. Run times are not compared across these rows: they came from different Kaggle sessions with different parallel load.
6. Bookkeeping: seed 5013 of the UNSW no-controlled-update run was recovered from its log (two split-seed jobs had written to one folder; fixed, run folders now carry `-s<seed0>`).

### (Earlier) ablation at 5% labels **with** novelty override (UNSW)
| Variant | F1 | Acc | FPR | Recall | vs AOC-IDS baseline (F1) |
|---|---|---|---|---|---|
| Override, no triage (accept everything) | 86.26 ± 0.42 | 85.52 | 10.9% | 82.6% | +0.3 (p = 0.44) |
| Triage alone + override (`fuzzy`) | 88.08 ± 0.82 | 86.77 | 15.7% | 88.8% | +2.1 (p = 0.002) |
| Triage + override, class-blind | 88.30 ± 2.81 | 86.43 | 19.5% | 91.3% | +2.3 (p = 0.13), unstable |
| Full triage + override | 89.50 ± 0.48 | 88.29 | 14.5% | 90.6% | +3.5 (p = 0.0001) |

With the override, accept-everything ties with the baseline (the override relabels part of the absorbed attacks), and the gap between `fuzzy` and full is larger (−1.42, p = 0.008). The novelty override does **not** help on the official test: full without it has higher F1 (p = 0.046), accuracy and lower FPR. The earlier failure of `full` at 5% (86.49 ± 4.14) was the drift-monitor bug. Reporting rule: both variants are reported at every budget, because the choice between them was made after seeing test results.

### ★ Robustness to new attack families (NSL-KDD, `--shift family`)
**Setup.** To test whether UEFT-IDS can be fooled into learning a previously unseen attack as normal traffic, one attack family is held out of the labelled seed and out of the first half of the stream, and enters from the middle of the stream onward. NSL-KDD is used because it is the only one of the two datasets whose training data carries attack-family labels (`labels5`). Two families are evaluated: Probe (scanning, easy to separate) and R2L (remote-to-local, close to normal traffic). 20% labels, log(1+x) inputs, NSL thresholds as in the log1p main table, 5 seeds (5009–5013), paired against AOC-IDS on identical streams.

| New family | AOC-IDS F1 | UEFT-IDS F1 | Gain | New-family samples learned as normal (AOC-IDS → UEFT-IDS) | UEFT-IDS: quarantined / sent to review | Test detection of the family (AOC-IDS / UEFT-IDS) |
|---|---|---|---|---|---|---|
| Probe | 91.05 ± 0.40 | **92.78 ± 0.36** | **+1.73 F1 (p = 0.002), acc +2.14 (p = 0.003), 5/5 seeds** | 20.1% → **0%** | 3.4% / 0.2% | 100% / 100% |
| R2L | 90.88 ± 0.73 | **92.74 ± 0.40** | **+1.86 F1 (p = 0.005), acc +2.23 (p = 0.008), 5/5 seeds** | 30.5% → **0%** | 66.7% / 23.0% | 94.9% / 94.4% |

**Reading.** AOC-IDS silently trains on 20–30% of the new family as normal: part through its random label flip, part (for R2L) through confident mistakes. UEFT-IDS never does: Probe, which is clearly anomalous, is accepted with the correct attack label; R2L, which resembles normal traffic, is mostly withheld from training (quarantined) or routed to the analyst review queue. Overall detection improves by +1.7 to +1.9 F1 on all seeds, while test detection of the new family itself stays at the same level. Further shift scenarios, such as temporal drift and new benign services, are left for future work.

### ★★★ FINAL log1p RESULTS (all budgets, both datasets, 5 seeds; NSL thresholds re-tuned on seed 101; paired t-tests on seeds 5009–5013)
NSL threshold change, decided on the seed-101 training stream before any test run: `--novelty_low_attack 0.9 0.99` (was 0.5 0.8); accepted precision 91.6% → 95.7%, error capture 63% → 82% at coverage 49% → 47%. UNSW search offered only coverage at the cost of precision (99.5% → 95.1%), so UNSW thresholds are unchanged. Rule fixed in advance: the re-tuned results are reported whatever they show.

**Main table (F1, mean ± SD)**
| Dataset | Labels | AOC-IDS | AOC-IDS + log1p | **UEFT-IDS + log1p** | vs AOC-IDS (F1) | vs AOC-IDS (acc) | vs AOC-IDS + log1p | UEFT orig. inputs |
|---|---|---|---|---|---|---|---|---|
| UNSW | 20% | 90.35 ± 0.63 | 88.67 ± 4.19 (FPR 27.7%) | **91.08 ± 1.16** | +0.73 (p = 0.28, 3/5) | +0.60 (p = 0.22) | +2.41 (p = 0.23) | 90.28 |
| UNSW | 10% | 88.95 ± 0.61 | 87.52 ± 6.26 | **91.37 ± 0.65** | **+2.42 (p = 0.007, 5/5)** | **+2.74 (p = 0.006)** | +3.85 (p = 0.28, 4/5) | 89.53 |
| UNSW | 5% | 85.99 ± 0.34 | 85.68 ± 3.70 (FPR 38.0%) | **90.39 ± 1.09** | **+4.40 (p = 0.002, 5/5)** | **+3.67 (p = 0.003)** | **+4.71 (p = 0.045)** | 90.00 |
| UNSW | 2% | 78.69 ± 3.02 | 79.18 ± 4.12 | **88.17 ± 3.12** | **+9.49 (p = 0.004, 5/5)** | **+9.18 (p = 0.003)** | **+8.99 (p = 0.034, 4/5)** | 88.95 |
| NSL | 20% | 90.76 ± 0.79 | 90.76 ± 0.50 | **92.62 ± 0.61** | **+1.86 (p = 0.022, 5/5)** | **+2.26 (p = 0.032)** | **+1.86 (p = 0.004, 5/5)** | 90.59 |
| NSL | 10% | 89.32 ± 2.20 | 90.12 ± 0.83 | **91.80 ± 1.57** | **+2.48 (p = 0.023, 5/5)** | **+3.12 (p = 0.011)** | **+1.68 (p = 0.011, 5/5)** | 90.88 |
| NSL | 5% | 89.34 ± 2.71 | 90.31 ± 1.02 | **91.90 ± 0.27** | +2.56 (p = 0.085, 5/5) | **+2.92 (p = 0.049)** | **+1.59 (p = 0.015, 5/5)** | 90.71 |
| NSL | 2% | 88.87 ± 2.16 | 89.82 ± 2.03 | 89.13 ± 1.63 | +0.26 (p = 0.86, 3/5) | +0.54 | −0.69 (p = 0.58) | 90.66 |

UNSW 2% seed 5009 of UEFT + log1p first crashed (CUDA OOM, 5 jobs on one GPU) and was rerun alone (F1 89.64). Pooled vs AOC-IDS over all budgets: UNSW 18/20 seeds up (sign p = 4e-4), NSL 18/20 (p = 4e-4). Effect of log1p on UEFT-IDS itself (vs original inputs): +0.80 / +1.84 (p = 0.004) / +0.39 / −0.77 on UNSW 20/10/5/2%; +2.03 (p = 0.007) / +0.92 / +1.20 (p = 0.001) / −1.53 on NSL. So log1p helps at 20–5% and **hurts at 2%** on both datasets. The NSL re-tuned threshold changed little (new − old: +0.17 / +0.14 / +0.46 / −1.59 at 20/10/5/2%, none significant).

**Ablation at 5% labels, log1p inputs (F1)**
| Variant | UNSW | vs full | NSL | vs full |
|---|---|---|---|---|
| AOC-IDS + log1p | 85.68 ± 3.70 | −4.71 (p = 0.045) | 90.31 ± 1.02 | −1.59 (p = 0.015, 0/5) |
| No triage (accept all, no flip) | 85.04 ± **9.57** | −5.35 (1/5) | 83.42 ± **8.90** | −8.48 (0/5) |
| Confidence gate only (`calib`, conf ≥ 0.95) | 88.41 ± 3.52 | −1.98 (2/5) | 87.48 ± 3.45 | **−4.43 (p = 0.043)** |
| **Class-blind** evidence | 82.52 ± **7.25** | −7.87 (p = 0.078, **0/5**) | 90.70 ± 0.72 | **−1.21 (p = 0.029, 0/5)** |
| Triage only (`fuzzy`) | 90.26 ± 0.88 | −0.13 | 92.01 ± 0.53 | +0.10 |
| No XAI | 90.04 ± 0.88 | −0.35 | 91.96 ± 0.27 | +0.06 |
| No controlled update | 89.95 ± 0.90 | −0.44 | 91.96 ± 0.49 | +0.06 |
| **Full** | **90.39 ± 1.09** | — | **91.90 ± 0.27** | — |

Confidence gate admits almost no benign traffic (true normals accepted: UNSW 4.0%, NSL 2.3%; full: 50.0% / 15.7%), which makes its updates one-sided and unstable. Reading: (1) the class-aware triage gate is the essential component: without it, or with class-blind evidence, the online learner becomes unstable (SD 7–10) on log1p inputs; (2) a standard confidence gate is not a substitute; (3) drift monitor, XAI agreement and controlled update do not change F1 measurably (as with original inputs); their role is monitoring, explanation and calibration. Note: the UNSW full row came from an earlier session; its FPR (12.3%) is lower than the overnight ablation rows (~17.8%), so FPR differences across sessions should not be over-read.

### ★ log(1+x) inputs (`--input_tf log1p`), 5 seeds, both arms on the same inputs, triage thresholds NOT retuned
F1 (mean ± SD); paired t-tests on seeds 5009–5013 against AOC-IDS on the original inputs unless stated.

| Dataset | Labels | AOC-IDS | AOC-IDS + log1p | UEFT-IDS (orig. inputs) | **UEFT-IDS + log1p** | UEFT+log1p vs AOC-IDS | vs AOC-IDS+log1p (same inputs) |
|---|---|---|---|---|---|---|---|
| NSL | 20% | 90.76 ± 0.79 | 90.76 ± 0.47 | 90.59 ± 0.66 | **92.45 ± 0.68** | **+1.69 (p = 0.028), acc +1.94 (p = 0.047), 5/5** | +1.69 (p = 0.021), 5/5 |
| NSL | 10% | 89.32 ± 2.20 | 90.12 ± 0.83 | 90.88 ± 0.40 | **91.66 ± 0.66** | +2.34 (p = 0.051); **acc +2.60 (p = 0.025), macro-F1 +2.66 (p = 0.020)**, 5/5 | **+1.54 (p < 0.001), 5/5** |
| NSL | 5% | 89.34 ± 2.71 | 90.31 ± 1.02 | 90.71 ± 0.37 | **91.44 ± 0.38** | +2.10 (p = 0.16), 4/5 | +1.13 (p = 0.073), 5/5 |
| NSL | 2% | 88.87 ± 2.16 | 89.82 ± 2.03 | 90.66 ± 1.25 | **90.72 ± 1.35** | +1.84 (p = 0.10); macro-F1 +2.20 (p = 0.045), 5/5 | +0.90 (p = 0.43), 3/5 |
| UNSW | 20% | 90.35 ± 0.63 | 88.67 ± 4.19 (FPR 27.8%) | 90.28 ± 0.48 | **91.08 ± 1.16** | +0.73 (p = 0.28), 3/5 | +2.41 (p = 0.23) |
| UNSW | 5% | 85.99 ± 0.34 | 85.68 ± 3.70 (FPR 38.0%) | 90.00 ± 0.31 | **90.39 ± 1.09** | **+4.40 (p = 0.0016), 5/5** | +4.71 (p = 0.045); FPR −25.7 pts |

Reading: (1) UEFT-IDS + log1p is the best row in every setting. On NSL it improves on UEFT-IDS with original inputs at 20% (+1.87, p = 0.014) and 10% (+0.78, p = 0.008), and is neutral at 2%; on UNSW it is neutral (+0.39 at 5%, +0.80 at 20%, n.s.). (2) log1p alone does not explain the gain: on NSL 20% it leaves AOC-IDS unchanged (90.76 → 90.76). (3) On UNSW, log1p **destabilises AOC-IDS** (mean FPR 27.8% at 20% and 38.0% at 5%; worst seeds F1 81.8 / 81.8), while UEFT-IDS on the same inputs stays stable (contamination < 2%). (4) NSL pooled over the four budgets: UEFT-IDS + log1p beats AOC-IDS on 19/20 paired seeds (sign test p ≈ 4e-5). (5) Caveats: log1p was adopted after reviewing a parallel implementation and a 2-seed UNSW 20% check; NSL was its first independent test. Thresholds were tuned on the original inputs and not retuned. Not run: UNSW 10% / 2% with log1p, and the ablation with log1p. A `--requeue 2` pilot (UNSW 20%, 2 seeds) raised coverage but lowered accepted precision (98.7% → 95.8%) with no F1 gain, so it is not used.

### Frozen triage thresholds: UNSW-NB15
Tuned with `analyze_signals.py --search` on seed 5009's **training stream** (log `diag2`), then fixed for every seed and trust preset:
```
--conf_high 0.88 0.93 --conf_high_attack 0 0.01 --novelty_high 0.98 0.999 --novelty_low_attack 0.5 0.8 --agree_high 0.05 0.2 --r_max 0.6
```
Single-seed check (5009), baseline → tuned full: F1 90.64 → 90.29, FPR 5.28% → 4.85%, ECE 0.094 → 0.035 (cal), accepted precision 85.1% → 98.4%, contamination 14.9% → 0.85%, error capture 0% → 94.1%, coverage 53%, time −6%.
Findings: (a) about 96% of pseudo-label errors are attacks labelled normal, i.e. silent absorption into the normal profile; (b) confidence carries no signal for attack labels (AUROC 0.45), so it is switched off for them; (c) A_XAI is informative for attack labels (AUROC 0.82) but redundant with label-aware novelty, so `fuzzy` ≈ `fuzzy_xai` is expected.
NSL-KDD needs its own `diag` run and search (thresholds are tuned per dataset, on training data only).

### Label-budget sweep (UNSW, 5 seeds each, thresholds frozen at their 20%-tuned values)
| Labelled seed | Baseline F1 | Full F1 | No-adaptation F1 | Contamination baseline → full | Full coverage |
|---|---|---|---|---|---|
| 20% | 90.35 ± 0.63 | 90.13 ± 0.64 | — | 15.2% → 0.73% | 56% |
| 10% | 88.95 ± 0.61 | 88.87 ± 2.13 | 87.29 ± 2.24 | 15.6% → 0.52% | 45% ± 29 |
| 5% | 85.99 ± 0.34 | 86.49 ± 4.14 | 86.03 ± 4.28 | 21.2% → 0.17% | 13% ± 16 |

**Correction:** with 3 seeds, full looked +1.0 / +2.0 F1 ahead at 10% / 5%; with 5 seeds that gap disappears. Conclusions: (1) detection ties at every budget, and full varies more across seeds; (2) contamination falls by 95–99% at every budget; (3) on UNSW the baseline's 15–21% wrong pseudo-labels do not measurably hurt it (at 5%, baseline ≈ no-adaptation), so cleaning them cannot show up as accuracy; (4) the thresholds frozen at 20% labels do not transfer to fewer labels (at least one seed per low budget accepted nothing). A detection gain therefore needs a setting where absorption actually harms the baseline, such as a new or unseen attack family entering the stream, or poisoning ("boiling-frog") of the online learner. NSL-KDD, whose training CSV carries attack families (labels5), is the natural testbed.

### Novelty override result (UNSW, θ = 0.96 chosen from the seed-5009 training-stream log `diag3`, frozen before testing)
| Labelled seed | Baseline F1 | Full F1 | **Full + override F1** | Acc baseline → override | FPR baseline → override | ECE baseline (raw) → override (cal) |
|---|---|---|---|---|---|---|
| 20% | 90.35 ± 0.63 | 90.13 ± 0.64 | **90.41 ± 0.30** | 89.83 → 89.49 | 6.2% → 11.0% | 0.097 → 0.052 |
| 10% | 88.95 ± 0.61 | 88.87 ± 2.13 | **89.97 ± 0.23** | 87.90 → 88.94 | 12.75% → 12.3% | 0.118 → 0.087 |

Reading: (1) at 10% labels, +1.0 F1 and +1.0 accuracy over the baseline with 2.7× lower seed variance, equal FPR, better calibration and 95% less contamination; (2) at 20%, an F1 tie with half the variance, but FPR +4.8 points; (3) most of the gain comes from training on override-corrected pseudo-labels (`acc_test_no_override` is already ≥ baseline). The test-time relabelling itself costs a little accuracy at 20% because test normals are shifted, and mainly rescues weak runs at 10%; (4) the encoder no longer degraded in any seed (seed 5011: 0.903 vs 0.872 in Job A), hence the much lower variance. To do: 5% budget with override (completeness), a paired significance test, ablations at 10% (override without triage, without controlled update, class-blind), and NSL.

### Key finding: the UNSW official test split cannot measure label quality (`distill_check.py`, diag3 log, seed 5009, sklearn HistGradientBoosting student)
| Student trained on | Official test acc | In-distribution acc (2nd half of stream) |
|---|---|---|
| A: seed only (true labels) | 0.875 | 0.953 |
| B: seed + stream, network pseudo-labels (84–86% correct) | 0.901 | 0.869 |
| C: seed + triage-accepted (98% correct) | 0.893 | 0.949 |
| O: oracle, seed + stream with TRUE labels | 0.874 | 0.958 |
| The online AOC-IDS network itself | 0.898 (5-seed baseline) | 0.874 |

(1) On UNSW's official test CSV, the TRUE-label oracle scores **below** noisy pseudo-labels, so that split penalises label correctness. This is why no label-cleaning gain could appear there. (2) In-distribution, label quality decides everything: noisy self-labelling costs a supervised student 8.9 points, and triage recovers to within 0.9 of the oracle. (3) A supervised student is far stronger in-distribution than the contrastive network (about 0.95 vs 0.87). (4) Prequential (test-then-train) accuracy of the network itself is not improved by triage (20%: baseline 0.887 vs full 0.868), because the contrastive network tolerates pseudo-label noise. (5) At 20% labels the seed alone already saturates the student (A ≈ C). Pseudo-labels can only add value when labels are scarce. Next: `--log_samples` runs at 5% and 2% labels, then `distill_check.py` on each.

### Distillation at low label budgets (5% and 2% labels, logs `log_lab5` / `log_lab2`; triage replayed offline with drift off)
| Labels | Student: seed only (in-dist / official) | Student: seed + network labels | **Student: seed + triage labels** | Oracle | Online network itself (in-dist) |
|---|---|---|---|---|---|
| 5% | 0.946 / 0.875 | 0.878 / 0.882 | 0.938 / 0.808 | 0.957 / 0.874 | 0.919 |
| 2% | 0.940 / 0.872 | **0.711** / 0.776 | **0.940** / 0.871 | 0.957 / 0.873 | 0.738 |

Verdict: on UNSW, a gradient-boosting student trained on the labelled seed alone is already near the oracle, even at 2% (3.5k labels). So pseudo-labels, clean or not, add nothing to a supervised student, and distillation is **not** a route to an accuracy gain here. What it does show: unconditional self-labelling can **collapse** a student (2%: 0.711), while triage labels keep it at the seed-only level (0.940), i.e. self-training becomes "do no harm". Side note for reviewers: at low budgets a plain supervised model on the seed beats the AOC-IDS network (2%: 0.872 vs 0.796 on official test), so a supervised baseline should be reported.

---

## 3. How to run (Kaggle notebook: prefix each line with `!`)

```bash
pip install lightgbm          # usually already on Kaggle; needed for SHAP-surrogate
# 0) smoke test (~2 min): checks that everything runs end-to-end
python run_uefids.py --dataset nsl --preset full --quick

# 1) baseline reproduction
python run_uefids.py --dataset nsl --preset baseline --norm_fit legacy --crc_variant repo --tag repo_exact
python run_uefids.py --dataset nsl --preset baseline            # leakage-safe + paper CRC

# 2) ablation ladder (same preprocessing as step-1 second line)
for p in calib fuzzy fuzzy_xai full; do python run_uefids.py --dataset nsl --preset $p; done
python run_uefids.py --dataset nsl --preset full --flip_in_trust 0.2 --tag flip_vs_triage
python run_uefids.py --dataset nsl --preset baseline --flip_percent 0 --tag noflip

# 3) same for UNSW (300 initial epochs -> slower; use GPU)
python run_uefids.py --dataset unsw --preset baseline
python run_uefids.py --dataset unsw --preset full

# 4) table
python compare_runs.py results/*/summary.json --csv ablation.csv
```
Useful flags: `--seeds 1` while debugging, `--log_samples` (per-sample evidence CSV for plots), `--no_drift / --no_xai / --no_controlled / --gate conf|fuzzy|all` for single-module ablations, `--r_max`, `--accept_cap`, `--conf_gate`.

### Outputs (`results/<dataset>_<preset>[_<tag>]_<time>-s<seed0>/`)
- `config.json`: every setting, so a run can be reproduced
- `rounds_seed*.csv`: one row per stream batch: coverage, true-normal / true-attack acceptance rates (`true_normals_accepted`, `true_attacks_accepted`), accepted precision, contamination, error capture, D_t, PSI, T_en/T_de, holdout ECE, A_XAI, surrogate R², timings
- `alerts_seed*.txt`: analyst-style lines, e.g. `LABEL: ATTACK | CONFIDENCE: 0.94 | DRIFT: LOW … | TOP FEATURES: … | RULE: … | ADAPTATION: BLOCKED`
- `samples_seed*.csv.gz`: (with `--log_samples`) every signal for every stream sample
- `per_seed.csv`, `summary.json`, `summary.csv`: final test metrics, mean ± SD

### What to check after the first runs
- The `repo_exact` baseline should land near the paper (NSL Acc 88.90 / F1 90.81). If it is several points off, check the seed count and epochs before touching anything else.
- `T_en` / `T_de` roughly 0.5–5 (with the compressed logit), and `ece_cal` < `ece_raw` on test.
- `stream_accepted_precision` (ours) should be above the baseline's (≈ stream accuracy minus the flip damage). `stream_coverage` should be roughly 0.6–0.8. If coverage is very low, loosen `--r_max` or `FuzzyConfig.conf_high`. If precision barely moves, tighten them. **Tune on the stream/holdout logs only, never on the test set.**
- `surrogate_r2` ≥ 0.85 (the report's fidelity target). If it is lower, A_XAI is noisy: raise `--surrogate_max_train` or `n_estimators`.
