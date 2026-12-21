# Cognitive impairment from overnight sleep recordings: a leakage audit

PhysioNet/CinC Challenge 2026 asks whether a full-night polysomnogram (PSG) can flag cognitive impairment. This project trained models on per-patient features from **616 patients at 3 sites** and tested them **leave-one-site-out**: train on two sites, test on the third.

**The main finding is about evaluation, not accuracy.** The first version of the pipeline scored a weighted AUC of about 0.60 across sites. That number was produced by **data leakage**: features were selected using the labels of all 616 patients, including the site being tested. With feature selection, filtering and model fitting all done inside each training fold, the AUC drops to **0.52 [95% CI 0.48, 0.57]**. That is indistinguishable from a label-permutation null. This repository contains the audit that shows this and the corrected pipeline.

## Results

**1. Leakage audit** ([`src/leakage_audit.py`](src/leakage_audit.py), output in [`results/leakage_audit_results.csv`](results/leakage_audit_results.csv)). The models and data are the same throughout; only where the top-50 features are chosen changes.

| Feature selection | RF | ExtraTrees | Logistic (L2) | Rank ensemble |
|---|---|---|---|---|
| **Leaky:** chosen once on all 616 patients | 0.605 | 0.630 | 0.625 | 0.632 |
| **Clean:** re-chosen inside each training fold | 0.541 | 0.527 | 0.521 | 0.531 |
| Clean, no site harmonisation | 0.524 | 0.512 | 0.514 | 0.521 |

Weighted AUC = per-site AUC weighted by site size. In this table, the label-free variance and correlation filters are still fit on all patients, as in the original audit.

**2. Fully nested baseline** ([`src/run_experiments.py`](src/run_experiments.py), output in [`results/summary_table.csv`](results/summary_table.csv)). Everything learned from data is fit on the training sites only.

| Experiment | Weighted AUC [95% CI] | I0002 (n=36) | I0006 (n=100) | S0001 (n=480) |
|---|---|---|---|---|
| **E0** random forest, top-50 selected in fold, site z-score | **0.524 [0.479, 0.570]** | 0.525 [0.33, 0.72] | 0.537 [0.43, 0.65] | 0.522 [0.47, 0.57] |
| E0 with model seeds 1 / 2 | 0.545 / 0.536 | | | |
| **E7** label-permutation null (E0 trained on shuffled labels, 20 runs) | 0.493 ± 0.023 (max 0.535) | | | |
| E2 shared channel names, features available at target site, z-score | 0.511 [0.465, 0.557] | 0.509 | 0.470 | 0.520 |
| E5 same as E2, **no** harmonisation | 0.512 [0.465, 0.557] | 0.585 | 0.490 | 0.511 |

How to read this:
- In 4 of the 20 permuted-label runs, the null scored at least as high as E0 (p ≈ 0.24).
- The seed-to-seed spread (about 0.02) is as large as any difference between pipelines.
- **Site harmonisation has no measurable effect.** E2 and E5 differ by 0.001. An early run had suggested that a per-site z-score raised the AUC from about 0.49 to 0.55, but that did not reproduce under the fully nested protocol.

## Validation protocol

- **Outer loop:** leave-one-site-out over S0001 (n=480), I0006 (n=100) and I0002 (n=36). Each site is 50% impaired, so the AUC is not driven by different base rates between sites.
- **Fit on training sites only:** variance and correlation filters, feature selection, imputation medians, and model choice.
- **Stated transductive steps (no labels involved):** the per-site z-score uses the test site's own feature means and SDs. The "available at the target site" rule uses the test site's missing-data pattern, i.e. which channels it records.
- **Uncertainty:** patient-level bootstrap, stratified by site and label (2,000 resamples). Each experiment is compared with E0 by a paired bootstrap on the same resamples.
- **Calibrating "chance":** a label-permutation null (labels shuffled within each training site, scored against the true labels), plus reruns with other seeds.
- **Decision rule, fixed before running:** a change beats E0 only if the paired 95% CI for the AUC difference excludes 0. None did.

## Data problems found during the audit

- Feature columns were keyed by raw channel label, and labels differ by site: chin EMG is `CHIN` / `CHIN1-CHIN2`, EOG is `E1` / `E1-M2`, airflow is `NPT` / `AIRFLOW` / `Nasal Pressure`. One site's "EMG" is a leg EMG. A model trained on two sites therefore sees mostly empty columns at the third. `canonicalise()` in [`src/loso_harness.py`](src/loso_harness.py) merges these aliases.
- **One site (I0006) has no EEG at all.** In the leaky pipeline, its top-ranked features were EEG columns that are 100% missing there, so they were imputed to constants.

## What is in this repository

| File | What it does |
|---|---|
| `src/loso_harness.py` | Shared leave-one-site-out tools: in-fold filters, channel canonicalisation, site normalisation, AUC, weighted AUC, stratified and paired bootstrap |
| `src/leakage_audit.py` | Leaky vs clean feature selection with four model families. `--filters-in-fold` also moves the label-free filters inside the fold |
| `src/run_experiments.py` | E0, E2, E5 and E7 under the nested protocol |
| `src/make_summary.py` | Collects experiment metrics into one table |
| `tests/test_synthetic.py` | Unit tests on made-up data. It includes a demonstration that leaky selection on **pure noise** gives a weighted AUC of about 0.86, while clean selection stays near chance |
| `results/*.csv` | Aggregate AUCs only. No patient-level rows |

Not included: recordings, the feature table, per-patient predictions, and the feature-extraction code. The extraction computes per-sleep-stage summaries of EEG spectral power, EOG/EMG amplitude and ECG heart-rate variability.

## How to run

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v          # no data needed; shows the leakage effect on noise
```

The scripts need a per-patient feature table (CSV) with the columns `patient_id`, `session`, `site`, `label` (0/1) and numeric feature columns named `<MODALITY>_<CHANNEL>_<feature>`. You have to build it yourself from your own copy of the challenge data, under PhysioNet's terms.

```bash
export PHYSIONET_FEATURES=/path/to/patient_features.csv
export PHYSIONET_RESULTS=/path/to/results          # per-patient predictions are written here: keep it private
python src/leakage_audit.py --features "$PHYSIONET_FEATURES" --out leakage_audit_results.csv
python src/run_experiments.py E0 E2 E5 E7          # E7 (20 permutations) takes about 12 minutes on a CPU
python src/make_summary.py
```

## Limitations

- **Only three sites, one of them with 36 patients.** Per-site AUCs at I0002 have CIs about 0.4 wide.
- **Reproducibility across machines:** the leakage-audit table above was re-run with the published code (scikit-learn 1.9, without LightGBM). The first audit, run on another machine, gave numbers that differed by up to 0.03. The leaky-versus-clean gap is the same in both runs.
- **This is a null result for these features, not for sleep and cognition in general.** The features cannot detect impairment in a way that transfers across sites. This repository does not test whether that is because the signal is absent or because it does not survive the differences between sites (channels, montages and possibly label definitions; see the data problems above).
- Compute limits meant the model was not built on raw signals or epoch-level data.

## Future work

Learning across sites despite site shift: shared channel sets, site-aware validation with more sites, and features that are defined the same way at every site.

## How this was made

This was a working collaboration between me and Claude (Anthropic's AI assistant). I wrote most of the code (roughly two-thirds) and ran the experiments. Claude suggested changes, reviewed my code and wrote parts of it, and I reviewed and tested what it wrote before keeping it. Claude also helped prepare this repository for publication: it refactored the scripts, wrote the synthetic-data tests and drafted this README, which I checked against the original results.

## Acknowledgement

This was a team course project at the University of Delhi, supervised by **Unmesh Shukla** (Assistant Professor, University of Delhi). The data comes from the PhysioNet/CinC Challenge 2026. It is used under the challenge's terms and is not redistributed here.

Contact: sachdevadhruv023@ce.du.ac.in

Licence: MIT (code only).
