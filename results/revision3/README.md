# Revision 3 (third review round): scripts and aggregate results

Inference-only analyses on saved models; no model was retrained in this round.

| File | Contents |
|---|---|
| `analysis_r4.py` | One predefined Holm family of all 20 external AUC comparisons (two-level class-stratified bootstrap, 5,000 resamples, per-seed t-test); the 28-test Grad-CAM faithfulness family |
| `external_comparisons_one_family.csv` | Output: the 20 external comparisons (Tables 26 and 28) |
| `faithfulness_tests_v3.csv` | Output: the 28 faithfulness comparisons (Table 17) |
| `r2_ttests.py`, `r2_comparisons_t.csv` | Per-seed t-tests for the internal revision-2 comparisons |
| `pdisj_ext.py`, `pdisj_external_*.csv` | Patient-disjoint checkpoints on COVIDGR-1.0: AUC per seed and seed-matched comparisons (descriptive, outside the 20-comparison family) |
| `ig_baselines.csv` | Integrated Gradients with mean and blurred baselines, seed-0 models, 600 test images: means and IG − Grad-CAM differences with 95 % bootstrap intervals (Table 19) |
| `mask_ablation_r3.csv` | Ground-truth versus U-Net masks at test time, seeds 3–4 (Table 22; seeds 0–2 are in the revision-2 results) |
| `border_reference_crop.json` | Crop-specific border-energy reference (Section 4.7) |
| `source_probe.json` | Source probe on frozen RAD-DINO features (BIMCV-COVID19+ / NIH / Kermany), applied to COVIDGR: aggregate shares only (Section 5.3) |
| `deposit.json` | Location of the public checkpoints and COVID-QU-Ex predictions |

The code that produced the Kaggle outputs is `sgcxr/review3.py` (tasks `border_ref`, `ig`, `source`), with the sampled probe labels in `data/source_probe_labels.csv`.

Trained checkpoints and per-image COVID-QU-Ex predictions: https://www.kaggle.com/datasets/solomonrajan/seg-guided-cxr-models-and-covid-qu-ex-predictions (CC BY-SA 4.0).

Per-image COVIDGR-1.0 labels and predictions are not published, because that dataset states no licence; the scripts that read them (`analysis_r4.py`, `pdisj_ext.py`) therefore need a local copy of the COVIDGR predictions to run. The scripts use the absolute paths of the analysis workspace; adjust them to your copy.
