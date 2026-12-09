"""Per-seed paired t-tests (second, simpler check next to the two-level bootstrap) for the external AUC
comparisons and the faithfulness comparisons. Adds a t_p_per_seed column to out_final/external_two_level.csv
and out_final/faithfulness_tests.csv, and writes the external new-configuration t-tests to out_r3."""
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

O = "/home/claude/revision/out_final"
CLS = "/home/claude/revision/bundle_final/files/runs/cls"
EP = "/home/claude/revision/bundle_r4/runs/external_covidgr/preds"


def ext_auc(cfg):
    out = {}
    for f in glob.glob(f"{EP}/{cfg}_s*.csv"):
        s = int(f.rsplit("_s", 1)[1][:-4]); d = pd.read_csv(f)
        out[s] = roc_auc_score(d.covid, d["p_COVID-19"])
    return out


def tpair(a, b):
    seeds = sorted(set(a) & set(b))
    if len(seeds) < 2:
        return np.nan, len(seeds)
    d = np.array([b[s] - a[s] for s in seeds])
    return float(stats.ttest_1samp(d, 0).pvalue), len(seeds)


M = {"crop - none": ("effb0_none_full", "effb0_crop_full"), "channel - none": ("effb0_none_full", "effb0_channel_full"),
     "attention - none": ("effb0_none_full", "effb0_attention_full"),
     "lung_only - full (unguided)": ("effb0_none_full", "effb0_none_lung_only"),
     "nonlung_only - full (unguided)": ("effb0_none_full", "effb0_none_nonlung_only"),
     "crop - lungs only (masked, unscaled)": ("effb0_none_lung_only", "effb0_crop_full")}
x2 = pd.read_csv(f"{O}/external_two_level.csv")
x2["t_p_per_seed"] = [tpair(ext_auc(M[c][0]), ext_auc(M[c][1]))[0] for c in x2.comparison]
x2.to_csv(f"{O}/external_two_level.csv", index=False)

r3 = pd.read_csv("/home/claude/revision/out_r3/external_comparisons_r3.csv")
r3["t_p_per_seed"] = [tpair(ext_auc(a), ext_auc(b))[0] for a, b in zip(r3.a, r3.b)]
r3.to_csv("/home/claude/revision/out_r3/external_comparisons_r3.csv", index=False)


def faith(g, col):
    out = {}
    for f in glob.glob(f"{CLS}/effb0_{g}_full_s*/faithfulness_per_image.csv"):
        s = int(f.split("_s")[-1].split("/")[0]); out[s] = pd.read_csv(f)[col].mean()
    return out


ft = pd.read_csv(f"{O}/faithfulness_tests.csv")
tp = []
for r in ft.itertuples():
    if ":" in r.a:
        g, ca = r.a.split(":"); _, cb = r.b.split(":")
        tp.append(tpair(faith(g, ca), faith(g, cb))[0])
    else:
        tp.append(tpair(faith(r.a, r.metric), faith(r.b, r.metric))[0])
ft["t_p_per_seed"] = tp
ft.to_csv(f"{O}/faithfulness_tests.csv", index=False)
print(x2.round(4).to_string()); print(ft[["a", "b", "metric", "diff_b_minus_a", "p_holm", "t_p_per_seed"]].round(4).to_string())
