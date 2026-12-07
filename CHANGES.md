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
7. **Encoder/decoder vote stays the paper's.** After the 5-seed UNSW run, three vote alternatives were tried on single seeds: calibrated confidence, a held-out-learned fusion, and a held-out accuracy gate (`--vote calibrated|stacked|gated`). None is used, and default `--vote auto` = paper vote everywhere. Reason: the held-out split comes from the TRAINING CSV, while UNSW's test CSV is distribution-shifted. The encoder scored about 0.92 on held-out data in every run, but fell to about 0.77 on test in the failing runs, so no held-out check could see the failure. Also, these alternatives were judged by looking at test results, so adopting one would amount to tuning on the test set. **Reported finding:** every run where the encoder branch degraded on test (FPR 13–33%) had held-out temperature T_en ≈ 4, against ≈ 0.6 in healthy runs. T_en needs no test labels, so it is an in-distribution early-warning signal for shift fragility under selective adaptation. A T_en-based gate may only be claimed if its rule is fixed in advance and evaluated on unseen seeds (5014–5018). Logged per run: `acc_en_*`, `acc_de_*`, `frac_encoder_votes`, `acc_test_repo_vote`, `T_en`, `T_de`.
8. **No reconstruction term r(x).** The baseline has no reconstruction loss, and the report says it is used only if an auxiliary head is added.
9. **Calibration on a compressed logit (fix after the first UNSW run).** The CRC Gaussians are so narrow that the raw log-likelihood ratio reaches ±1e3. A few confidently wrong held-out samples then forced T to around 100, which squashed all confidence to about 0.6. The results were calibrated ECE worse than raw (0.195 vs 0.149), only 47% coverage, and hard normals blocked, giving FPR of 31%. Temperature scaling now acts on sign(llr)·log(1+|llr|), which is monotone, so labels are unchanged. Old behaviour: `--calib_logit raw`.
10. **Gaussian MLE pool = all observed data** (`--gauss_pool all`, the default), as in paper Alg. 1. This is label-free statistics only; quarantined samples still never change a network weight. Old behaviour: `--gauss_pool trusted`.
11. **Class-aware evidence (after the UNSW signal analysis, seed 5009 training stream).** d_M measures distance from the *normal* cloud, so it means opposite things per pseudo-label. A "normal" far away is suspicious (AUROC 0.925); an "attack" close by is suspicious (AUROC 0.917 when flipped). Used class-blind it scored 0.36, and the old Q1 rule quarantined 45% of the stream. A_XAI works for attack labels (0.83) but not for normal ones (0.22): for a "normal" verdict the anomaly score is about 0, so both attributions are noise. So: novelty is suspicious when HIGH for normal labels and LOW for attack labels (`--novelty_low_attack`); agreement is used for attack labels only (`--agreement_for attack`); confidence has separate breakpoints per class (`--conf_high_attack`); new rule Q4 = confident but in the wrong latent region → QUARANTINE. The old behaviour is `--class_blind` (keep it as an ablation row). Thresholds are chosen with `analyze_signals.py --search` on the training stream, then fixed for all seeds and presets.
12. **Novelty override: decision-level evidence fusion (`--novelty_override θ`, trust presets, default off).** The triage uses label-aware novelty only to decide what to learn from. But on the UNSW training stream, attacks wrongly called normal (96% of all errors) have median novelty 0.927, against 0.487 for genuine normals. So a NORMAL verdict with novelty percentile > θ is re-labelled ATTACK, both for stream pseudo-labels and for final test decisions. θ is chosen with `analyze_signals.py` (section 5) on the TRAINING stream log and must look good in both halves of the stream. Logged: `n_override`, `override_precision` per round; `acc_test_no_override`, `n_override_test`.
13. **What to expect from drift here.** In the random-order in-domain stream, seed and stream are iid, so expect `D_t` ≈ 0.01–0.03 and the drift rules to rarely fire. That is correct behaviour. The drift monitor pays off in the shifted-stream experiments (future work).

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

### Outputs (`results/<dataset>_<preset>_<time>/`)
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
