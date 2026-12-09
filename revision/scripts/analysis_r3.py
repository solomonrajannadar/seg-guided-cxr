"""Revision-2 analyses that need the session-3 outputs: external comparisons of the new configurations,
the RAD-DINO probe, explain_extra (border energy, Integrated Gradients) and the mean-baseline faithfulness.
Writes /home/claude/revision/out_r3/*.csv. All bootstraps resample images (class-stratified for COVIDGR)
and seeds; seeds paired on common seed indices; Holm within each family.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis import holm  # noqa: E402

RNG = np.random.default_rng(20261209)
NB = 2000
OUT = "/home/claude/revision/out_r3"
B4 = "/home/claude/revision/bundle_r4/runs"
CLS = "/home/claude/revision/bundle_final/files/runs/cls"
os.makedirs(OUT, exist_ok=True)


def cfg_seed(name):
    return name.rsplit("_s", 1)[0], int(name.rsplit("_s", 1)[1])


# ---------------- external
E = {}
for f in sorted(glob.glob(f"{B4}/external_covidgr/preds/*.csv")):
    c, s = cfg_seed(os.path.basename(f)[:-4])
    E.setdefault(c, {})[s] = pd.read_csv(f).sort_values("image_id").reset_index(drop=True)
any_df = next(iter(next(iter(E.values())).values()))
y = any_df.covid.to_numpy()
pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
auc = lambda yy, p: roc_auc_score(yy, p)
rows = []
for c, d in sorted(E.items()):
    a = [auc(y, df["p_COVID-19"].to_numpy()) for df in d.values()]
    sp = [((df.pred.to_numpy()[y == 0]) != 0).mean() for df in d.values()]
    se = [((df.pred.to_numpy()[y == 1]) == 0).mean() for df in d.values()]
    rows.append(dict(config=c, seeds=len(a), auc_mean=np.mean(a), auc_sd=np.std(a, ddof=1) if len(a) > 1 else np.nan,
                     sens_mean=np.mean(se), spec_mean=np.mean(sp)))
pd.DataFrame(rows).to_csv(f"{OUT}/external_by_config_r3.csv", index=False)


def ext_diff(a, b):
    seeds = sorted(set(E[a]) & set(E[b]))
    Pa = [E[a][s]["p_COVID-19"].to_numpy() for s in seeds]; Pb = [E[b][s]["p_COVID-19"].to_numpy() for s in seeds]
    point = np.mean([auc(y, p) for p in Pb]) - np.mean([auc(y, p) for p in Pa])
    k = len(seeds); bs = np.empty(NB)
    for i in range(NB):
        ii = np.concatenate([RNG.choice(pos, len(pos)), RNG.choice(neg, len(neg))]); ss = RNG.integers(0, k, k)
        bs[i] = np.mean([auc(y[ii], Pb[j][ii]) for j in ss]) - np.mean([auc(y[ii], Pa[j][ii]) for j in ss])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(a=a, b=b, seeds=k, diff_b_minus_a=point, ci_lo=lo, ci_hi=hi, p=float(min(1, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))))


FAM = {
    "ext_guidance": [("effb0_none_full", f"effb0_{g}_full") for g in ["crop", "channel", "attention"]],
    "ext_controls": [("effb0_crop_full", "effb0_boxmask_full"), ("effb0_none_full", "effb0_boxmask_full"),
                     ("effb0_crop_full", "effb0_croplung_full"), ("effb0_none_lung_only", "effb0_croplung_full"),
                     ("effb0_none_lung_only", "effb0_crop_full"), ("effb0_none_full", "effb0_none_mask_only")],
    "ext_noped": [("effb0_none_full", "effb0_none_full_noped"), ("effb0_crop_full", "effb0_crop_full_noped"),
                  ("effb0_none_full_noped", "effb0_crop_full_noped")],
    "ext_fixb": [("effb0_attention_full", f"effb0_attnfix{b}_full") for b in ["0", "25", "75"]],
    "ext_convnext": [("cnxt_none_full", "cnxt_crop_full")],
}
out = []
for fam, pairs in FAM.items():
    rr = [ext_diff(a, b) for a, b in pairs if a in E and b in E]
    df = pd.DataFrame(rr); df["family"] = fam; df["p_holm"] = holm(df.p); out.append(df)
pd.concat(out).to_csv(f"{OUT}/external_comparisons_r3.csv", index=False)

# ---------------- RAD-DINO probe
P = os.path.join(B4, "probe")
pm = json.load(open(f"{P}/probe_metrics.json"))
pr = []
for mode in ["full", "crop"]:
    t = pd.read_csv(f"{P}/test_preds_{mode}.csv"); c = pd.read_csv(f"{P}/covidgr_preds_{mode}.csv").sort_values("image_id").reset_index(drop=True)
    assert (c.image_id.to_numpy() == any_df.image_id.to_numpy()).all()
    pc = c["p_COVID-19"].to_numpy()
    bs = [roc_auc_score(y[ii], pc[ii]) for ii in (np.concatenate([RNG.choice(pos, len(pos)), RNG.choice(neg, len(neg))]) for _ in range(NB))]
    # vs EfficientNet-B0 unguided (5 seeds): two-level over images and the CNN's seeds
    ref = [E["effb0_none_full"][s]["p_COVID-19"].to_numpy() for s in sorted(E["effb0_none_full"])]
    point = roc_auc_score(y, pc) - np.mean([roc_auc_score(y, r) for r in ref]); dd = []
    for _ in range(NB):
        ii = np.concatenate([RNG.choice(pos, len(pos)), RNG.choice(neg, len(neg))]); ss = RNG.integers(0, len(ref), len(ref))
        dd.append(roc_auc_score(y[ii], pc[ii]) - np.mean([roc_auc_score(y[ii], ref[j][ii]) for j in ss]))
    pred = c[["p_COVID-19", "p_Non-COVID", "p_Normal"]].to_numpy().argmax(1)
    pr.append(dict(mode=mode, C=pm[mode]["C"], val_macro_f1=pm[mode]["val_macro_f1"],
                   test_macro_f1=f1_score(t.label, t.pred, average="macro"), ext_auc=roc_auc_score(y, pc),
                   ext_auc_lo=np.percentile(bs, 2.5), ext_auc_hi=np.percentile(bs, 97.5),
                   ext_sens_argmax=(pred[y == 1] == 0).mean(), ext_spec_argmax=(pred[y == 0] != 0).mean(),
                   diff_vs_effb0_none=point, diff_lo=np.percentile(dd, 2.5), diff_hi=np.percentile(dd, 97.5),
                   diff_p=float(min(1, 2 * min((np.array(dd) <= 0).mean(), (np.array(dd) >= 0).mean())))))
pd.DataFrame(pr).to_csv(f"{OUT}/probe.csv", index=False)

# ---------------- explain_extra (seed 0) and mean-baseline faithfulness (seeds 0-2)
G = ["none", "crop", "channel", "attention"]
ex = []
for g in G:
    d = f"{CLS}/effb0_{g}_full_s0"
    j = json.load(open(f"{d}/explain_extra.json"))
    ig = pd.read_csv(f"{d}/ig_subset_per_image.csv")
    diff_ins = ig.ig_ins_auc - ig.cam_ins_auc; diff_del = ig.ig_del_auc - ig.cam_del_auc
    bi = [diff_ins.sample(len(ig), replace=True, random_state=int(RNG.integers(1e9))).mean() for _ in range(NB)]
    bd = [diff_del.sample(len(ig), replace=True, random_state=int(RNG.integers(1e9))).mean() for _ in range(NB)]
    ex.append(dict(guidance=g, cam_border=j["cam_border_energy"]["mean"], cam_border_lo=j["cam_border_energy"]["ci_low"], cam_border_hi=j["cam_border_energy"]["ci_high"],
                   uniform_border=j["uniform_border_reference"], ig_border=j["ig_border_energy"]["mean"], ig_lung=j["ig_lung_energy"]["mean"],
                   ig_ins=j["ig_ins_auc"]["mean"], cam_ins_sub=j["cam_ins_auc"]["mean"], ig_del=j["ig_del_auc"]["mean"], cam_del_sub=j["cam_del_auc"]["mean"],
                   ig_minus_cam_ins=diff_ins.mean(), ig_minus_cam_ins_lo=np.percentile(bi, 2.5), ig_minus_cam_ins_hi=np.percentile(bi, 97.5),
                   ig_minus_cam_del=diff_del.mean(), ig_minus_cam_del_lo=np.percentile(bd, 2.5), ig_minus_cam_del_hi=np.percentile(bd, 97.5), n_ig=len(ig)))
pd.DataFrame(ex).to_csv(f"{OUT}/explain_extra.csv", index=False)

fm = {g: [pd.read_csv(f"{CLS}/effb0_{g}_full_s{s}/faithfulness_mean_per_image.csv").sort_values("image_id").reset_index(drop=True) for s in range(3)] for g in G}
n = len(fm["none"][0])


def two(a_list, b_list, col_a, col_b):
    A = np.stack([d[col_a].to_numpy() for d in a_list]); Bm = np.stack([d[col_b].to_numpy() for d in b_list])
    point = Bm.mean() - A.mean(); k = A.shape[0]; bs = np.empty(NB)
    for i in range(NB):
        ii = RNG.integers(0, n, n); ss = RNG.integers(0, k, k)
        bs[i] = Bm[ss][:, ii].mean() - A[ss][:, ii].mean()
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return point, lo, hi, float(min(1, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))


rows = []
for g in G:
    for m in ["ins", "del"]:
        d, lo, hi, p = two(fm[g], fm[g], f"random_{m}_auc", f"cam_{m}_auc")
        rows.append(dict(test=f"{g}: Grad-CAM - random", metric=m, diff=d, ci_lo=lo, ci_hi=hi, p=p))
for g in G[1:]:
    for m in ["ins", "del"]:
        d, lo, hi, p = two(fm["none"], fm[g], f"cam_{m}_auc", f"cam_{m}_auc")
        rows.append(dict(test=f"{g} - none", metric=m, diff=d, ci_lo=lo, ci_hi=hi, p=p))
fmt = pd.DataFrame(rows); fmt["p_holm"] = holm(fmt.p); fmt.to_csv(f"{OUT}/faithfulness_mean_tests.csv", index=False)
summ = []
for g in G:
    for c in ["cam_del_auc", "cam_ins_auc", "random_del_auc", "random_ins_auc", "lung_del_auc", "lung_ins_auc"]:
        v = [d[c].mean() for d in fm[g]]
        summ.append(dict(guidance=g, metric=c, mean=np.mean(v), sd=np.std(v, ddof=1)))
pd.DataFrame(summ).to_csv(f"{OUT}/faithfulness_mean_summary.csv", index=False)

# perturbed mask channel (channel model, seed 0): compare with fixed-mask blur faithfulness on the same model
pm_ = pd.read_csv(f"{CLS}/effb0_channel_full_s0/faithfulness_pmask_per_image.csv").sort_values("image_id").reset_index(drop=True)
fx = pd.read_csv(f"{CLS}/effb0_channel_full_s0/faithfulness_per_image.csv").sort_values("image_id").reset_index(drop=True)
rows = []
for m in ["ins", "del"]:
    for lab, df in [("mask fixed", fx), ("mask perturbed", pm_)]:
        rows.append(dict(setting=lab, metric=m, cam=df[f"cam_{m}_auc"].mean(), random=df[f"random_{m}_auc"].mean(), cam_minus_random=(df[f"cam_{m}_auc"] - df[f"random_{m}_auc"]).mean()))
pd.DataFrame(rows).to_csv(f"{OUT}/faithfulness_pmask.csv", index=False)
print("done")
