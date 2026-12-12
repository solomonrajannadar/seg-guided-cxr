"""Third-round statistics (no new training, no new inference).

1. External AUC comparisons: ONE Holm family containing every external comparison reported in the paper, each
   comparison computed once (two-level bootstrap: class-stratified COVIDGR images x paired seed indices), with
   the seed-matched means of both configurations and a per-seed paired t-test. Includes RAD-DINO probe vs the
   unguided EfficientNet-B0 and vs ConvNeXt-T with cropping (probe is a single model; only the CNN seeds vary).
2. Faithfulness tests (blur baseline): the original between-variant and Grad-CAM-vs-random tests plus
   Grad-CAM-vs-lungs-first for insertion AND deletion, one Holm family, with per-seed t-tests.
Outputs go to out_r4/.
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata

from analysis import holm

RNG = np.random.default_rng(20261211)
NB = 5000
OUT = "/home/claude/revision/out_r4"
EP = "/home/claude/revision/bundle_r4/runs/external_covidgr/preds"
PROBE = "/home/claude/revision/bundle_r4/runs/probe/covidgr_preds_full.csv"
CLS = "/home/claude/revision/bundle_final/files/runs/cls"
os.makedirs(OUT, exist_ok=True)


def fauc(y, p):
    """Mann-Whitney AUC with average ranks (ties handled)."""
    r = rankdata(p)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


# ---------------- 1. external
E = {}
for f in sorted(glob.glob(f"{EP}/*.csv")):
    c, s = os.path.basename(f)[:-4].rsplit("_s", 1)
    E.setdefault(c, {})[int(s)] = pd.read_csv(f).sort_values("image_id").reset_index(drop=True)
ref = E["effb0_none_full"][0]
y = ref.covid.to_numpy()
for c in E:
    for s in E[c]:
        assert (E[c][s].image_id.to_numpy() == ref.image_id.to_numpy()).all()
pr = pd.read_csv(PROBE).sort_values("image_id").reset_index(drop=True)
assert (pr.image_id.to_numpy() == ref.image_id.to_numpy()).all()
E["raddino_probe"] = {None: pr}
pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]


def ext_cmp(a, b):
    sa, sb = set(E[a]), set(E[b])
    if None in sa or None in sb:                     # probe: single model, other side keeps its seeds
        seeds = sorted(sb - {None}) if None in sa else sorted(sa - {None})
        Pa = [E[a][None if None in sa else s]["p_COVID-19"].to_numpy() for s in seeds]
        Pb = [E[b][None if None in sb else s]["p_COVID-19"].to_numpy() for s in seeds]
    else:
        seeds = sorted(sa & sb)
        Pa = [E[a][s]["p_COVID-19"].to_numpy() for s in seeds]; Pb = [E[b][s]["p_COVID-19"].to_numpy() for s in seeds]
    k = len(seeds)
    aa = np.array([fauc(y, p) for p in Pa]); bb = np.array([fauc(y, p) for p in Pb])
    bs = np.empty(NB)
    for i in range(NB):
        ii = np.concatenate([RNG.choice(pos, len(pos)), RNG.choice(neg, len(neg))]); ss = RNG.integers(0, k, k); yy = y[ii]
        bs[i] = np.mean([fauc(yy, Pb[j][ii]) for j in ss]) - np.mean([fauc(yy, Pa[j][ii]) for j in ss])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    d = bb - aa
    tp = float(stats.ttest_1samp(d, 0).pvalue) if k >= 2 and d.std() > 0 else np.nan
    return dict(a=a, b=b, seeds=k, seed_list=" ".join(map(str, seeds)), a_mean=aa.mean(), b_mean=bb.mean(),
                diff_b_minus_a=float(d.mean()), ci_lo=lo, ci_hi=hi,
                p=float(max(1 / NB, min(1, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))), t_p_per_seed=tp)


PAIRS = [  # (table, a, b)
    ("guidance", "effb0_none_full", "effb0_crop_full"), ("guidance", "effb0_none_full", "effb0_channel_full"),
    ("guidance", "effb0_none_full", "effb0_attention_full"),
    ("shortcut", "effb0_none_full", "effb0_none_lung_only"), ("shortcut", "effb0_none_full", "effb0_none_nonlung_only"),
    ("controls", "effb0_crop_full", "effb0_boxmask_full"), ("controls", "effb0_none_full", "effb0_boxmask_full"),
    ("controls", "effb0_crop_full", "effb0_croplung_full"), ("controls", "effb0_none_lung_only", "effb0_croplung_full"),
    ("controls", "effb0_none_lung_only", "effb0_crop_full"), ("controls", "effb0_none_full", "effb0_none_mask_only"),
    ("noped", "effb0_none_full", "effb0_none_full_noped"), ("noped", "effb0_crop_full", "effb0_crop_full_noped"),
    ("noped", "effb0_none_full_noped", "effb0_crop_full_noped"),
    ("fixb", "effb0_attention_full", "effb0_attnfix0_full"), ("fixb", "effb0_attention_full", "effb0_attnfix25_full"),
    ("fixb", "effb0_attention_full", "effb0_attnfix75_full"),
    ("convnext", "cnxt_none_full", "cnxt_crop_full"),
    ("probe", "effb0_none_full", "raddino_probe"), ("probe", "cnxt_crop_full", "raddino_probe"),
]
rows = []
for tab, a, b in PAIRS:
    r = ext_cmp(a, b); r["table"] = tab; rows.append(r); print(tab, a, b, round(r["diff_b_minus_a"], 4), r["p"], flush=True)
X = pd.DataFrame(rows); X["p_holm"] = holm(X.p)
X.to_csv(f"{OUT}/external_comparisons_one_family.csv", index=False)

# ---------------- 2. faithfulness (blur baseline)
G = ["none", "crop", "channel", "attention"]
fa = []
for g in G:
    for d in sorted(glob.glob(f"{CLS}/effb0_{g}_full_s*")):
        f = f"{d}/faithfulness_per_image.csv"
        if os.path.exists(f):
            t = pd.read_csv(f).sort_values("image_id").reset_index(drop=True); t["run"] = os.path.basename(d)
            t["seed"] = int(t.run.iloc[0].rsplit("_s", 1)[1]); t["guidance"] = g; fa.append(t)
fa = pd.concat(fa)
runs = {g: sorted(fa[fa.guidance == g].run.unique()) for g in G}


def lvl2(ra, rb, ca, cb):
    A = [fa[fa.run == r][ca].to_numpy() for r in ra]; B = [fa[fa.run == r][cb].to_numpy() for r in rb]
    n = len(A[0]); bs = np.empty(NB)
    for i in range(NB):
        ii = RNG.integers(0, n, n); s = RNG.integers(0, len(A), len(A))
        bs[i] = np.mean([B[j][ii].mean() for j in s]) - np.mean([A[j][ii].mean() for j in s])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    d = np.array([b.mean() for b in B]) - np.array([a.mean() for a in A])
    return dict(diff_b_minus_a=float(d.mean()), ci_lo=lo, ci_hi=hi,
                p=float(max(1 / NB, min(1, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))),
                t_p_per_seed=float(stats.ttest_1samp(d, 0).pvalue), seeds=len(d))


fr = []
for ga, gb in [("none", "crop"), ("none", "channel"), ("none", "attention"), ("crop", "channel"), ("channel", "attention"), ("crop", "attention")]:
    assert [r.rsplit("_s", 1)[1] for r in runs[ga]] == [r.rsplit("_s", 1)[1] for r in runs[gb]]
    for m in ["cam_ins_auc", "cam_del_auc"]:
        fr.append(dict(kind="between", a=ga, b=gb, metric=m, **lvl2(runs[ga], runs[gb], m, m)))
for g in G:
    for m, refc in [("cam_ins_auc", "random_ins_auc"), ("cam_del_auc", "random_del_auc"),
                    ("cam_ins_auc", "lung_ins_auc"), ("cam_del_auc", "lung_del_auc")]:
        fr.append(dict(kind="vs_" + refc.split("_")[0], a=g, b=g, metric=m, **lvl2(runs[g], runs[g], refc, m)))
F = pd.DataFrame(fr); F["p_holm"] = holm(F.p)
F.to_csv(f"{OUT}/faithfulness_tests_v3.csv", index=False)
print(F.to_string())
print(X[["table", "a", "b", "seeds", "a_mean", "b_mean", "diff_b_minus_a", "ci_lo", "ci_hi", "p", "p_holm", "t_p_per_seed"]].to_string())
