# UEFT-IDS: Uncertainty-Aware and Explainable Online Contrastive IDS with Fuzzy Pseudo-Label Triage

This repository extends **AOC-IDS** (Zhang et al., INFOCOM 2024) with a *trust layer* that decides which
pseudo-labels the online learner is allowed to learn from.

AOC-IDS labels its own stream traffic and retrains on all of it. Typically 15–29% of those labels are wrong,
and the original method relies on random label flipping as protection. UEFT-IDS instead scores every
pseudo-label with calibrated confidence, latent novelty, drift and explanation agreement. A fuzzy rule base
then sends each sample to **ACCEPT**, **QUARANTINE** or **REVIEW**, and only accepted samples update the
model.

The AOC-IDS architecture, loss and decision rule are kept as published. The original code is included
unchanged (`online_training.py`, `utils.py`) for reference.

## Key results

All results use 5 seeds (5009–5013) and the official test sets. Significance is a paired t-test against
AOC-IDS on the same seeds. "Labels" is the size of the labelled seed; the rest of the training set arrives
as an unlabelled stream.

| Dataset | Labels | AOC-IDS F1 | **UEFT-IDS F1** | Δ F1 (p) | Wrong pseudo-labels learned |
|---|---|---|---|---|---|
| UNSW-NB15 | 20% | 90.35 ± 0.63 | 90.28 ± 0.48 | tie (0.85) | 15.2% → 0.65% |
| UNSW-NB15 | 10% | 88.95 ± 0.61 | 89.53 ± 0.82 | +0.58 (0.38) | 15.6% → 0.62% |
| UNSW-NB15 | 5% | 85.99 ± 0.34 | **90.00 ± 0.31** | **+4.01 (0.0001)** | 21.2% → 0.82% |
| UNSW-NB15 | 2% | 78.69 ± 3.02 | **88.95 ± 0.55** | **+10.26 (0.0015)** | 25.7% → 1.1% |
| NSL-KDD | 20% | 90.76 ± 0.79 | 90.59 ± 0.66 | tie (0.33) | 28.3% → 4.3% |
| NSL-KDD | 10% | 89.32 ± 2.20 | 90.88 ± 0.40 | +1.56 (0.18) | 29.1% → 4.1% |
| NSL-KDD | 5% | 89.34 ± 2.71 | 90.71 ± 0.37 | +1.37 (0.29) | 29.1% → 5.3% |
| NSL-KDD | 2% | 88.87 ± 2.16 | 90.66 ± 1.25 | +1.79 (0.084) | 29.5% → 4.1% |

- **Pooled result.** At ≤ 10% labels, F1 improves in 26 of 30 paired seed comparisons across both datasets
  (sign test p = 6e-5).
- **At 20% labels on UNSW-NB15**, detection ties with AOC-IDS. Calibration error (ECE) is 41% lower and runs
  are 29% faster.

**Ablation (5% labels).**

- **Triage is required.** Accepting every pseudo-label without AOC-IDS's random flip falls *below* the
  baseline: UNSW −2.92 F1 (p = 0.009); NSL −6.87 F1 (unstable across seeds, p = 0.14). Adding the triage
  recovers the full gain.
- **Class-aware evidence matters.** The class-blind variant is significantly worse on NSL-KDD (p = 0.034) and
  four times less stable on UNSW-NB15.
- **The other modules add little accuracy.** Drift monitoring, XAI agreement and the controlled update give
  small, mostly non-significant F1 changes. Their value is calibration, explanations and monitoring.

Full tables, per-family recall, the supervised baseline, honest weaknesses and the reasoning behind every
design decision are in [`CHANGES.md`](CHANGES.md).

## How it works

```
stream batch ──► AOC-IDS encoder/decoder ──► pseudo-label + evidence
                                                    │
     ┌──────────────────────────────────────────────┤
     │ calibrated confidence   temperature scaling on the log-likelihood ratio
     │ uncertainty             entropy, split-conformal credibility
     │ latent novelty          Mahalanobis distance to the labelled normals (percentile)
     │ drift                   bias-corrected PSI of the latent space, two references
     │ explanation agreement   SHAP surrogate (LightGBM) vs Integrated Gradients
     └──────────────────────────────────────────────┤
                                                    ▼
                         fuzzy triage (class-aware rules + risk score)
                       ACCEPT ──► controlled update (only these train the model)
                       QUARANTINE / REVIEW ──► logged with an analyst-readable alert
```

**Class-aware evidence** is the key design choice. Novelty means the opposite thing for the two
pseudo-labels: a "normal" far from the normal cloud is suspicious, and so is an "attack" that sits inside
it. Explanation agreement is only informative for attack verdicts.

## Repository layout

| Path | Purpose |
|---|---|
| `run_uefids.py` | Main entry point: the AOC-IDS baseline and every UEFT-IDS variant, over several seeds |
| `model_core.py` | AOC-IDS core as in the paper: autoencoder, CRC contrastive loss, two-Gaussian decision |
| `trust_layer.py` | Trust modules (numpy / scikit-learn): calibration, conformal, novelty, drift, SHAP surrogate, fuzzy triage |
| `trust_engine.py` | Integrated Gradients and the per-round wiring of the trust layer |
| `data_pipeline.py` | Data loading, leakage-safe normalisation, per-dataset paper defaults |
| `compare_runs.py` | Summary table from several runs (`--merge` pools seeds split across jobs) |
| `analyze_signals.py` | Per-signal error AUROC and offline threshold search, on the **training** stream only |
| `distill_check.py` | Analysis: a supervised student trained on triage-accepted pseudo-labels |
| `reference_results/` | Supervised gradient-boosting baseline trained on the labelled seed (per seed) |
| `NSL_pre_data/`, `UNSW_pre_data/` | Preprocessed datasets shipped with AOC-IDS |
| `online_training.py`, `utils.py` | Original AOC-IDS code, unchanged |
| `CHANGES.md` | Detailed log: baseline fixes, design decisions, all result tables |

## Setup

Python ≥ 3.10. A GPU is strongly recommended for UNSW-NB15 (300 initial epochs).

```bash
pip install -r requirements.txt
```

`lightgbm` is needed for the XAI module. Without it, XAI is switched off with a warning. Both datasets are
included, so nothing needs to be downloaded.

## Quick start

```bash
# ~2-minute smoke test on a small subsample
python run_uefids.py --dataset nsl --preset full --quick

# AOC-IDS baseline and UEFT-IDS on NSL-KDD, 5 seeds each
python run_uefids.py --dataset nsl --preset baseline
python run_uefids.py --dataset nsl --preset full --conf_high 0.75 0.8 --conf_high_attack 0.84 0.89 \
    --novelty_high 0.9 0.99 --novelty_low_attack 0.5 0.8 --agree_high 0.05 0.2 --r_max 0.6

python compare_runs.py results/*/summary.json
```

## Reproducing the paper results

**Label budget.** `--percent` is the fraction of the training set streamed *without* labels:

| Labels | 20% | 10% | 5% | 2% |
|---|---|---|---|---|
| `--percent` | `0.8` | `0.9` | `0.95` | `0.98` |

**Frozen triage thresholds.** These were tuned once per dataset with `analyze_signals.py --search` on the seed-5009
*training* stream, then fixed for every seed, budget and variant:

```bash
UNSW_FLAGS="--conf_high 0.88 0.93 --conf_high_attack 0 0.01 --novelty_high 0.98 0.999 --novelty_low_attack 0.5 0.8 --agree_high 0.05 0.2 --r_max 0.6"
NSL_FLAGS="--conf_high 0.75 0.8 --conf_high_attack 0.84 0.89 --novelty_high 0.9 0.99 --novelty_low_attack 0.5 0.8 --agree_high 0.05 0.2 --r_max 0.6"
```

**Main table (one run per dataset × budget × method):**

```bash
python run_uefids.py --dataset unsw --preset baseline --percent 0.95 --tag lab5
python run_uefids.py --dataset unsw --preset full     --percent 0.95 --tag lab5 $UNSW_FLAGS
python run_uefids.py --dataset nsl  --preset baseline --percent 0.95 --tag lab5
python run_uefids.py --dataset nsl  --preset full     --percent 0.95 --tag lab5 $NSL_FLAGS
```

Paper hyper-parameters are the defaults: NSL-KDD 4 / 1 epochs, flip 20%, interval 2000; UNSW-NB15 300 / 3
epochs, flip 5%, interval 2784.

**Ablation rows.** Append these to the `full` command:

| Variant | Extra flags |
|---|---|
| No triage (accept every pseudo-label) | `--gate conf --conf_gate 0 --accept_cap 1.0` |
| Triage only (no drift, XAI or controlled update) | use `--preset fuzzy` instead of `--preset full` |
| Class-blind evidence | `--class_blind` |
| No XAI | `--no_xai` |
| No controlled update | `--no_controlled` |
| With novelty override (reported variant) | `--novelty_override 0.96` (UNSW-NB15) |

**Input transform (experimental).** `--input_tf log1p` applies log(1 + x) to every raw feature before scaling. Both
CSVs hold heavy-tailed raw counts, which plain MinMax squashes to about 0. The transform is element-wise and label-free.
Always use the same value for the baseline and the method; the reported tables use the default (`none`).

**Quarantine re-scoring (experimental).** `--requeue K` (trust presets) re-scores each QUARANTINE sample in up to K
later rounds with the updated model; if the triage now accepts it, it joins the training pool. Logged per round as
`requeue_scored`, `requeue_promoted`, `requeue_promoted_precision`; per seed as `stream_promoted`. Default 0 (off), as in
all reported runs.

**Shifted-stream evaluation.** `--shift family --shift_group Probe` (NSL attack family) or
`--shift benign --shift_group service_domain_u` (normal traffic of one service; any one-hot column name works) removes the
group from the labelled seed and from the first `--shift_at` (default 0.5) of the stream, then lets it enter. Extra
outputs: per round `grp_flagged` (family: recall; benign: false-positive rate), `grp_accepted`, `grp_absorbed_as_normal`,
`grp_quarantined`, `grp_reviewed`; per seed `test_grp_flagged` and `stream_grp_*`. Default `none` = the standard stream.

**Splitting seeds across jobs or GPUs.** Use `--seed0` and `--seeds`, then pool the jobs with `--merge`. Jobs with
the same dataset, preset and tag are merged into one row.

```bash
python run_uefids.py --dataset unsw --preset full --percent 0.95 --tag lab5 --seed0 5009 --seeds 3 --cuda 0 $UNSW_FLAGS
python run_uefids.py --dataset unsw --preset full --percent 0.95 --tag lab5 --seed0 5012 --seeds 2 --cuda 1 $UNSW_FLAGS
python compare_runs.py results/*/summary.json --merge --csv table.csv
```

**Run times** (Kaggle T4, 5 seeds, several jobs in parallel) are about 1–3 h per UNSW-NB15 run and 0.5–1.5 h per
NSL-KDD run. On Kaggle, write outputs to `/kaggle/working` with `--out /kaggle/working/results` and download
them before the session ends.

## Outputs

Each run writes `results/<dataset>_<preset>[_<tag>]_<time>-s<seed0>/`:

| File | Content |
|---|---|
| `config.json` | Every setting, for exact reproduction |
| `per_seed.csv`, `summary.json`, `summary.csv` | Final test metrics per seed and mean ± SD: accuracy, F1, macro-F1, FPR/FNR, AUROC / AUPRC / FPR at 95% TPR (raw score; `cal_*` on calibrated probability), ECE/Brier (raw and calibrated), per-family recall (NSL-KDD), coverage, accepted precision, contamination, error capture, time |
| `rounds_seed*.csv` | One row per stream round: rule counts, coverage, contamination, drift D_t, temperatures, A_XAI, surrogate R², timings |
| `alerts_seed*.txt` | Analyst-style alerts: label, confidence, drift, top features, fired rule, adaptation decision |
| `samples_seed*.csv.gz` | Every signal for every stream sample (only with `--log_samples`; input to `analyze_signals.py` / `distill_check.py`) |

## Tuning thresholds for a new dataset

Tune on the training stream only; never look at the test set.

```bash
python run_uefids.py --dataset <ds> --preset full --seeds 1 --log_samples --tag diag
python analyze_signals.py results/<ds>_full_diag_*/samples_seed5009.csv.gz --search
```

`--search` prints the best flags. Freeze them, then run all seeds and budgets.

## Changes to the original AOC-IDS code

The released AOC-IDS code differs from the paper in a few places. `run_uefids.py` follows the paper and applies the
same settings to the baseline and to UEFT-IDS:

- The scaler is fit on training data instead of being refit on the test file.
- The CRC loss excludes i = j pairs, as in the paper's Eq. 2.
- Epochs and flip rates follow the paper.
- Results are averaged over 5 seeds.

`--norm_fit legacy --crc_variant repo` reproduces the released code exactly. See `CHANGES.md` §1.

## Limitations

- The gain is in the low-label regime (≤ 10%). At 20% labels detection ties with AOC-IDS.
- FPR is higher than AOC-IDS at 5% labels on UNSW-NB15 (10.8% vs 6.4%), because recall rises by 9.7 points.
- On NSL-KDD, temperature calibration fitted on the training distribution does not transfer to KDDTest+, which
  contains unseen attack types.
- Results use the standard random-order stream. Shifted streams and the remaining planned modules (feature-stability
  screening, CTGAN/VAE augmentation, PSO/GA tuning) are future work and are not implemented.

## Acknowledgement

The baseline, datasets and original code come from AOC-IDS:

```bibtex
@inproceedings{zhang2024aoc,
  author    = {Zhang, Xinchen and Zhao, Running and Jiang, Zhihan and Sun, Zhicong and Ding, Yulong and Ngai, Edith C.H. and Yang, Shuang-Hua},
  title     = {AOC-IDS: Autonomous Online Framework with Contrastive Learning for Intrusion Detection},
  booktitle = {IEEE INFOCOM 2024 - IEEE Conference on Computer Communications},
  pages     = {581--590},
  year      = {2024},
  doi       = {10.1109/INFOCOM52122.2024.10621346}
}
```
