# UEFT-IDS: Trust-Gated Online Learning for Intrusion Detection

**UEFT-IDS**, an uncertainty-aware, explainable online contrastive IDS with fuzzy pseudo-label triage, extends
[AOC-IDS](https://ieeexplore.ieee.org/document/10621346/) (Zhang et al., INFOCOM 2024), an online
contrastive intrusion detector that keeps adapting by labelling incoming traffic itself.

AOC-IDS retrains on all of its own pseudo-labels, and 15–29% of them are wrong. UEFT-IDS adds a **trust
layer** that checks every pseudo-label against several pieces of evidence: calibrated confidence, latent
novelty, drift, and explanation agreement. A class-aware fuzzy rule base then decides whether to
**ACCEPT** the label, **QUARANTINE** it, or send it to analyst **REVIEW**. Only accepted samples update
the model.

The AOC-IDS backbone, loss and decision rule are unchanged. The original AOC-IDS code is included
unchanged: `utils.py`, whose model and loss the new code imports, and the original training script
`online_training.py`, kept for reference.

---

## Architecture

![UEFT-IDS architecture](Docs/UEFT-IDS_architecture_landscape.png)

| Stage | Component | What it does |
|---|---|---|
| Preprocessing | Log transform, scaler | Optional `log(1+x)` on raw features (`--input_tf log1p`), then MinMax fitted on training data only |
| AOC-IDS core (unchanged) | Autoencoder + CRC loss, two-Gaussian decision | Produces the latent representation, the pseudo-label and its log-likelihood ratio (LLR) |
| Trust layer | Calibration | Temperature scaling on a log-compressed LLR gives a calibrated confidence |
| | Latent novelty | Mahalanobis distance of the encoder latent to the labelled normal traffic, as a percentile |
| | Drift monitor | Bias-corrected PSI between incoming latents and two references (frozen and slowly updated) |
| | XAI agreement | Agreement between Integrated Gradients and a LightGBM SHAP surrogate of the anomaly score |
| | **Fuzzy triage** (core contribution) | Class-aware rules and a risk score turn the evidence into ACCEPT / QUARANTINE / REVIEW |
| Controlled update | Trusted pool, weighted update | Accepted samples join the trusted pool; fine-tuning uses confidence-weighted, class-balanced batches |
| Output | Held-out log | Quarantined and review samples are logged with analyst-readable alerts and never trained on |

**Class-aware evidence** is the key design choice. Novelty means the opposite thing for the two
pseudo-labels: a "normal" verdict far from normal traffic is suspicious, and so is an "attack" verdict
that sits inside it.

---

## Results

All results use 5 seeds (5009–5013) and the official test sets. Significance comes from paired t-tests
against AOC-IDS on identical seeds. "Labels" is the share of the training set that is labelled; the
rest arrives as an unlabelled stream.

### Detection across label budgets (F1)

| Dataset | Labels | AOC-IDS | UEFT-IDS | **UEFT-IDS + log1p** |
|---|---|---|---|---|
| UNSW-NB15 | 20% | 90.35 | 90.28 | **91.08** |
| UNSW-NB15 | 10% | 88.95 | 89.53 | **91.37** (p = 0.007) |
| UNSW-NB15 | 5% | 85.99 | 90.00 | **90.39** (p = 0.002) |
| UNSW-NB15 | 2% | 78.69 | **88.95** | 88.17 (p = 0.004) |
| NSL-KDD | 20% | 90.76 | 90.59 | **92.62** (p = 0.022) |
| NSL-KDD | 10% | 89.32 | 90.88 | **91.80** (p = 0.023) |
| NSL-KDD | 5% | 89.34 | 90.71 | **91.90** (acc. p = 0.049) |
| NSL-KDD | 2% | 88.87 | **90.66** | 89.13 |

p-values compare UEFT-IDS + log1p with AOC-IDS.

- **Pooled over all budgets:** UEFT-IDS + log1p beats AOC-IDS on 18 of 20 paired seeds on each dataset
  (sign test p = 4·10⁻⁴).
- **Fewer wrong pseudo-labels:** the share of wrong labels learned falls from 15–29% to about 1–5%.
- **Better-calibrated confidence:** at 20% labels on UNSW-NB15, calibration error (ECE) is 41% lower.

### What makes it work (ablation, 5% labels, log1p inputs, F1)

| Variant | UNSW-NB15 | NSL-KDD |
|---|---|---|
| AOC-IDS | 85.68 | 90.31 |
| Without triage (accept every pseudo-label) | 85.04 ± 9.57 | 83.42 ± 8.90 |
| Confidence threshold instead of triage (conf ≥ 0.95) | 88.41 ± 3.52 | 87.48 ± 3.45 |
| Class-blind evidence | 82.52 ± 7.25 | 90.70 ± 0.72 |
| **UEFT-IDS** | **90.39 ± 1.09** | **91.90 ± 0.27** |

- **The class-aware triage is the essential component.** Without it, or with class-blind evidence,
  online learning becomes unstable.
- **A plain confidence threshold is not enough.** It accepts almost no normal traffic (2–4% of benign
  samples), so its updates are one-sided.
- **The other modules support monitoring, not accuracy.** Calibration, drift monitoring and XAI
  agreement supply calibrated confidence, drift monitoring and per-alert explanations.

### New attack families entering the stream (NSL-KDD, 20% labels, log1p)

In this test, one attack family is held out of the labelled seed and out of the first half of the
stream, then enters halfway through.

| New family | AOC-IDS F1 | UEFT-IDS F1 | New-family samples learned as normal (AOC-IDS → UEFT-IDS) |
|---|---|---|---|
| Probe | 91.05 | **92.78** (p = 0.002, 5/5 seeds) | 20.1% → **0%** |
| R2L | 90.88 | **92.74** (p = 0.005, 5/5 seeds) | 30.5% → **0%** |

UEFT-IDS never learns a new attack as normal. It accepts clearly anomalous samples with the correct
label, and holds back uncertain ones for quarantine or analyst review.

Full tables, per-family recall, the supervised baseline and all design decisions are in
[`CHANGES.md`](CHANGES.md).

---

## Repository layout

| Path | Purpose |
|---|---|
| `run_uefids.py` | Main entry point: AOC-IDS baseline and every UEFT-IDS variant, over several seeds |
| `model_core.py` | AOC-IDS core as published: autoencoder, CRC loss, two-Gaussian decision |
| `trust_layer.py` | Trust modules: calibration, novelty, drift, SHAP surrogate, fuzzy triage |
| `trust_engine.py` | Integrated Gradients and the per-round wiring of the trust layer |
| `data_pipeline.py` | Data loading, leakage-safe scaling, optional log transform, paper defaults |
| `compare_runs.py` | Builds summary tables from finished runs (`--merge` pools split seeds) |
| `analyze_signals.py` | Threshold search on the training stream (no test data) |
| `distill_check.py` | Analysis of a supervised student trained on accepted pseudo-labels |
| `reference_results/` | Supervised gradient-boosting baseline trained on the labelled seed |
| `Docs/` | Architecture diagram |
| `NSL_pre_data/`, `UNSW_pre_data/` | Preprocessed NSL-KDD and UNSW-NB15 (shipped with AOC-IDS) |
| `utils.py` | Original AOC-IDS helpers (autoencoder, CRC loss, seeding), unchanged; imported by the new code |
| `online_training.py` | Original AOC-IDS training script, unchanged; kept for reference |
| `CHANGES.md` | Detailed log: fixes to the original code, design decisions, all result tables |

---

## Setup

Python 3.10 or newer. A GPU is strongly recommended for UNSW-NB15.

```bash
git clone https://github.com/NASA12345/AOC-IDS.git
cd AOC-IDS
pip install -r requirements.txt
```

Both datasets are included in the repository. `lightgbm` is needed for the XAI module.

To check that everything runs, use the 2-minute smoke test on a small subsample:

```bash
python run_uefids.py --dataset nsl --preset full --quick
```

It should end with a `SUMMARY` block.

---

## Reproducing the results

### 1. Common settings

**Label budget.** `--percent` is the share of the training set streamed *without* labels:

| Labels | 20% | 10% | 5% | 2% |
|---|---|---|---|---|
| `--percent` | `0.8` | `0.9` | `0.95` | `0.98` |

**Triage thresholds.** These were chosen once per dataset on training-stream data and then kept fixed:

```bash
UNSW_FLAGS="--conf_high 0.88 0.93 --conf_high_attack 0 0.01 --novelty_high 0.98 0.999 --novelty_low_attack 0.5 0.8 --agree_high 0.05 0.2 --r_max 0.6"

# NSL-KDD, original inputs
NSL_FLAGS="--conf_high 0.75 0.8 --conf_high_attack 0.84 0.89 --novelty_high 0.9 0.99 --novelty_low_attack 0.5 0.8 --agree_high 0.05 0.2 --r_max 0.6"

# NSL-KDD, log1p inputs (only --novelty_low_attack differs)
NSL_LOG_FLAGS="--conf_high 0.75 0.8 --conf_high_attack 0.84 0.89 --novelty_high 0.9 0.99 --novelty_low_attack 0.9 0.99 --agree_high 0.05 0.2 --r_max 0.6"
```

**Paper hyper-parameters are the defaults:**

| Dataset | Initial epochs | Online epochs | Flip | Batch interval |
|---|---|---|---|---|
| NSL-KDD | 4 | 1 | 20% | 2000 |
| UNSW-NB15 | 300 | 3 | 5% | 2784 |

Every command runs 5 seeds (5009–5013) by default.

### 2. Main results table

For each dataset and budget, run AOC-IDS and UEFT-IDS. Here is the example for 5% labels:

```bash
# original inputs
python run_uefids.py --dataset unsw --preset baseline --percent 0.95 --tag lab5
python run_uefids.py --dataset unsw --preset full     --percent 0.95 --tag lab5 $UNSW_FLAGS
python run_uefids.py --dataset nsl  --preset baseline --percent 0.95 --tag lab5
python run_uefids.py --dataset nsl  --preset full     --percent 0.95 --tag lab5 $NSL_FLAGS

# log1p inputs (apply --input_tf log1p to both methods)
python run_uefids.py --dataset unsw --preset baseline --percent 0.95 --tag log_lab5 --input_tf log1p
python run_uefids.py --dataset unsw --preset full     --percent 0.95 --tag log_lab5 --input_tf log1p $UNSW_FLAGS
python run_uefids.py --dataset nsl  --preset baseline --percent 0.95 --tag log_lab5 --input_tf log1p
python run_uefids.py --dataset nsl  --preset full     --percent 0.95 --tag log_lab5 --input_tf log1p $NSL_LOG_FLAGS
```

Repeat with `--percent 0.8`, `0.9` and `0.98` for the other budgets.

### 3. Ablation (5% labels)

Each row is the `full` command from step 2 with one change:

| Variant | Change |
|---|---|
| Without triage | add `--gate conf --conf_gate 0 --accept_cap 1.0` |
| Confidence threshold only | use `--preset calib` (no triage flags needed) |
| Triage only | use `--preset fuzzy` |
| Class-blind evidence | add `--class_blind` |
| Without XAI | add `--no_xai` |
| Without controlled update | add `--no_controlled` |

### 4. New attack families (NSL-KDD)

```bash
for FAMILY in Probe R2L; do
  python run_uefids.py --dataset nsl --preset baseline --percent 0.8 --input_tf log1p --shift family --shift_group $FAMILY --tag shift_$FAMILY
  python run_uefids.py --dataset nsl --preset full     --percent 0.8 --input_tf log1p --shift family --shift_group $FAMILY --tag shift_$FAMILY $NSL_LOG_FLAGS
done
```

`--shift_at` (default `0.5`) sets where in the stream the family first appears.

### 5. Summary tables

```bash
python compare_runs.py results/*/summary.json --merge --csv table.csv
```

`--merge` pools runs with the same dataset, preset and tag. That lets you split seeds across jobs or
GPUs:

```bash
python run_uefids.py --dataset unsw --preset full --percent 0.95 --tag lab5 --seed0 5009 --seeds 3 --cuda 0 $UNSW_FLAGS
python run_uefids.py --dataset unsw --preset full --percent 0.95 --tag lab5 --seed0 5012 --seeds 2 --cuda 1 $UNSW_FLAGS
```

### Running on Kaggle

- **Setup:** use a GPU T4 x2 notebook with Internet enabled. Clone the repository, then run the
  commands above prefixed with `!`.
- **Outputs:** write results to the working directory (`--out /kaggle/working/results`), zip them, and
  download before the session ends.
- **Parallel jobs:** run at most about 5 jobs in parallel across the two GPUs (`--cuda 0` / `--cuda 1`).
  UNSW-NB15 jobs need roughly 35–50 minutes per seed, and NSL-KDD jobs 10–20 minutes.

---

## Outputs

Each run writes to `results/<dataset>_<preset>[_<tag>]_<time>-s<seed0>/`:

| File | Content |
|---|---|
| `config.json` | Every setting used, for exact reproduction |
| `per_seed.csv`, `summary.json`, `summary.csv` | Test metrics per seed and mean ± SD:<br>• accuracy, F1, macro-F1, FPR/FNR, AUROC, FPR at 95% TPR<br>• ECE (raw and calibrated)<br>• per-family recall (NSL-KDD)<br>• coverage, accepted-label precision, contamination, run time |
| `rounds_seed*.csv` | One row per stream round: triage decisions, coverage, contamination, drift D_t, temperatures, XAI agreement, timings |
| `alerts_seed*.txt` | Analyst-style alerts: label, confidence, drift, top features, fired rule, adaptation decision |
| `samples_seed*.csv.gz` | Every signal for every stream sample (only with `--log_samples`) |

---

## Tuning thresholds for another dataset

Thresholds are chosen on the training stream only; the test set is never used.

```bash
python run_uefids.py --dataset <ds> --preset full --percent 0.8 --seed0 101 --seeds 1 --log_samples --tag tune
python analyze_signals.py results/<ds>_full_tune_*/samples_seed101.csv.gz --search
```

`--search` prints the recommended flags. Fix them, then run all seeds and budgets.

---

## Changes to the original AOC-IDS code

`run_uefids.py` follows the AOC-IDS paper wherever the released code differs from it, and applies the
same settings to the baseline and to UEFT-IDS:

- **Scaling:** the scaler is fitted on training data only, instead of being refitted on the test file.
- **Loss:** the CRC loss excludes i = j pairs, as in the paper's Eq. 2.
- **Training settings:** epochs and flip rates follow the paper.
- **Averaging:** results are averaged over 5 seeds.

To reproduce the released code exactly, use `--norm_fit legacy --crc_variant repo`. `CHANGES.md` §1
lists every fix.

---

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
