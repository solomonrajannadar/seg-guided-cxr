# Runbook: running the study on Kaggle

You need a Kaggle account with a **verified phone number**. Without verification, notebooks cannot use a GPU or the Internet.

## One-time setup

1. **Upload the code.** Zip this repository and go to *Create → New Dataset* on kaggle.com. Upload the zip (Kaggle unzips it) and keep the dataset **Private**.
2. **Create the notebook.** Go to *Create → New Notebook*, then *File → Import Notebook*, and choose `notebooks/kaggle_runner.ipynb`.
3. **Notebook settings** (right-hand panel):
   * *Accelerator*: GPU T4 x2 (or P100)
   * *Internet*: On
4. **Add inputs** with the *Add Input* button:
   * the **COVID-QU-Ex Dataset** by *anasmohammedtahir* (search for `covidqu`);
   * your uploaded code dataset.

## Each session

1. Click **Save Version → Save & Run All (Commit) → Save**. You can close the browser; a run may last up to 12 hours.
2. When it finishes, open the version and read the **last output cell**. It prints the dataset report, the U-Net scores, the chosen backbone, any failures and the result tables.
3. To continue in a new session, edit the notebook and choose *Add Input → Your Work →* this notebook (its latest version), then *Save & Run All* again. Runs that already finished are copied in and skipped.

The `STAGES` variable in the runner selects what to run:

| Stage(s) | What gets done |
|---|---|
| `data, seg, masks` | Data checks and duplicate audit; U-Net training; predicted masks for every split |
| `e2` | Five unguided backbones (seed 0) |
| `e2seeds` | Seeds 1 and 2 for the other backbones |
| `e3` | EfficientNet-B0 with guidance none / crop / channel / attention, 3 seeds each |
| `e5` | Lungs-only and lungs-removed inputs (shortcut test) |
| `e4` | Grad-CAM localisation against ground-truth masks |
| `faith`, `maskabl`, `cost` | Deletion/insertion faithfulness; ground-truth vs predicted masks at test time; compute cost |
| `report` | Tables, paired statistics and figures in `runs/report/` |

The external test is a separate command, run after training:
`python -m sgcxr.external_eval --runs /kaggle/working/runs --out /kaggle/working/runs/external_covidgr`.

Kaggle's weekly GPU quota is about 30 hours. The full study used about 18 GPU hours over three sessions.

## If something goes wrong

* *"Add the covidqu dataset and the code dataset as inputs"*: one of the inputs is missing.
* *CUDA out of memory*: check `runs/FAILED.md` to see which run failed, then lower the batch size for that backbone.
* *Cannot download weights / HTTP error*: Internet is switched off in the notebook settings.
* A run listed in `runs/FAILED.md` has a log in `runs/logs/`. Failed runs are reported, never silently dropped.
