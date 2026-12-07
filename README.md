# Segmentation-Guided Explainable Deep Learning Framework for Multi-Class Thoracic Disease Classification from Chest Radiographs

Code and result files for an M.Tech (Computer Science and Engineering) study at Karunya Institute of Technology and Sciences, Coimbatore, India.

The study tests whether a lung segmentation mask helps a chest X-ray classifier in three ways:
- **accuracy** on the same dataset;
- **explanations**, measured as Grad-CAM localisation and faithfulness;
- **generalisation** to a hospital that contributed no training images.

The pipeline:
1. A **U-Net** segments the lungs.
2. An **EfficientNet-B0** classifies the image as COVID-19, non-COVID pneumonia or normal. It uses the predicted mask in one of four ways:
   - `none`: the mask is not used;
   - `crop`: the image is cropped to the lungs;
   - `channel`: the mask is added as an extra input channel;
   - `attention`: features are re-weighted by the mask.
3. **Grad-CAM** explanations are scored against ground-truth masks.

> **Research prototype.** It has not been clinically validated and must not be used for diagnosis.

## Main results

All values are mean ± SD over 3 seeds. Every number below is in `results/`.

| | Value |
|---|---|
| U-Net lung segmentation, test Dice (COVID-QU-Ex) | 0.9797 (95 % CI 0.9793–0.9801) |
| Test macro-F1, EfficientNet-B0, no guidance | 0.9629 ± 0.0053 |
| Test macro-F1, crop / channel / attention | 0.9557 ± 0.0038 / 0.9626 ± 0.0043 / 0.9603 ± 0.0007 |
| Grad-CAM lung energy, none → attention | 0.41 → 0.64 |
| Insertion AUC (faithfulness), none / channel / attention | 0.774 / 0.811 / 0.704 |
| Macro-F1 with the lungs removed from the image (shortcut test) | 0.9477 ± 0.0048 |
| External COVID-19 AUC on COVIDGR-1.0, no guidance → crop | 0.685 ± 0.012 → 0.779 ± 0.017 |

In short:
- Guidance did not improve accuracy on the internal test set.
- The most lung-focused heat maps were not the most faithful.
- The dataset carries strong class signals outside the lungs.
- Cropping to the lungs transferred best to the external hospital.

## Repository layout

| Path | Content |
|---|---|
| `sgcxr/` | Python package with all components (see the table below) |
| `run_pipeline.py` | Runs every stage in order. Resumable: finished runs are skipped |
| `notebooks/kaggle_runner.ipynb` | Notebook used to run the pipeline on Kaggle GPUs |
| `results_overview.ipynb` | Shows every result table and figure from the files in `results/`. No GPU needed |
| `results/internal/` | Kaggle run 1: data checks, U-Net, classifiers, Grad-CAM scores, duplicate audit |
| `results/session2/` | Kaggle run 2: all 30 classifier runs (`all_runs.csv`), faithfulness, mask ablation, cost, paired tests |
| `results/external/` | Kaggle run 3: external test on COVIDGR-1.0 (summary tables only) |
| `results/figures/` | Figures plotted from the result files |
| `docs/RUNBOOK.md` | Step-by-step instructions for Kaggle |
| `tests/`, `tools/` | Unit tests and a synthetic dataset generator for smoke tests |

| Stage | Module | What it does |
|---|---|---|
| Data checks | `manifest.py`, `cache.py`, `dedup.py` | Checks file counts against the published split. Finds near-duplicate images across splits (perceptual hash and thumbnail correlation) |
| Segmentation | `unet.py`, `train_seg.py`, `predict_masks.py` | Trains the U-Net and predicts masks for all splits, with a mask quality check |
| Classification | `classifier.py`, `train_cls.py`, `data.py` | Backbones `resnet50`, `densenet121`, `efficientnet_b0`, `convnext_tiny` and `swin_tiny`, with each guidance mode and the lungs-only / lungs-removed inputs |
| Explanation | `gradcam_eval.py`, `faithfulness.py` | Grad-CAM lung energy, infection pointing game, IoU and pixel AUROC. Deletion/insertion faithfulness |
| Ablations | `mask_ablation.py`, `cost.py` | Ground-truth vs predicted masks at test time. Parameters, FLOPs, latency and memory |
| Statistics | `metrics.py`, `compare.py`, `report_extra.py`, `figures.py` | Bootstrap CIs, paired bootstrap, McNemar test, Holm correction |
| External test | `external_eval.py` | Scores every trained checkpoint once on COVIDGR-1.0 |

## Integrity rules built into the code

- Checkpoints and model choices are selected on the **validation** split only. The test split is predicted once per run.
- The classifier always receives **predicted** lung masks. Grad-CAM is scored against **ground-truth** masks.
- Nothing is tuned on the external data.
- COVID-QU-Ex has no patient identifiers, so patient-level independence of its official split cannot be verified. The confidence intervals resample images. The duplicate audit is only a partial safeguard.

## Data (not included in this repository)

- **COVID-QU-Ex.** Tahir et al., *Computers in Biology and Medicine* 139:105002, 2021, doi:10.1016/j.compbiomed.2021.105002. Available on Kaggle as `anasmohammedtahir/covidqu` under the licence shown on that page.
- **COVIDGR-1.0.** Tabik et al., *IEEE Journal of Biomedical and Health Informatics* 24(12):3595–3605, 2020, doi:10.1109/JBHI.2020.3037127. `external_eval.py` downloads it from the authors' GitHub release (`ari-dasci/OD-covidgr`) and checks its MD5. No COVIDGR images or per-image labels are stored here, because no licence is stated for them.

Trained checkpoints (about 1.4 GB) are not stored in git.

## How to run

**On Kaggle (as used in the study).** Follow `docs/RUNBOOK.md`. It needs a GPU (T4 or P100) with Internet switched on.

**Locally.** Needs Python 3.10 or newer and a CUDA GPU.

```bash
pip install -r requirements.txt
python run_pipeline.py --data_root <path-to-covidqu> --runs runs --cache cache \
    --stages data,seg,masks,e2,e3,e5,e4,faith,maskabl,cost,e2seeds,report
python -m sgcxr.external_eval --runs runs --out runs/external_covidgr --data_dir /tmp/covidgr
```

**Smoke test on synthetic data (CPU, about 10 minutes).**

```bash
python tools/make_fake_dataset.py --out /tmp/fake/covidqu
python run_pipeline.py --data_root /tmp/fake/covidqu --runs /tmp/sm/runs --cache /tmp/sm/cache \
    --debug --epochs 2 --seg_epochs 2 --e2_backbones efficientnet_b0 --e3_backbone resnet18
python -m pytest -q tests
```

The synthetic numbers mean nothing. They only show that the code runs.

**View the results without running anything.** Open `results_overview.ipynb`. It shows all the tables and figures from `results/`.

## Citation

The paper describing this work is in preparation. A citation will be added here once it is published.

## Licence

The code is released under the MIT licence (see `LICENSE`). The datasets keep their own licences and are not covered.
