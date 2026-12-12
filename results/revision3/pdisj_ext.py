"""Patient-disjoint models on COVIDGR (review 3). Descriptive comparison, separate from the 20-comparison Holm family.
Inputs: order-preserving dense ranks of p_COVID-19 per run (image_id-sorted), transferred from Kaggle session 381186630."""
import numpy as np, pandas as pd, json, glob, os
from scipy.stats import rankdata
from scipy import stats
RNG = np.random.default_rng(20261211); NB = 5000
EP = "/home/claude/revision/bundle_r4/runs/external_covidgr/preds"
L = open("out_r4/_pdisj_ranks_private.txt").read().split("\n")
hdr = L[0].split(); y_k = np.array([int(c) for c in hdr[-1]])
def djb(s):
    h = 5381
    for ch in s: h = ((h * 33) ^ ord(ch)) & 0xFFFFFFFF
    return h
ref = pd.read_csv(f"{EP}/effb0_none_full_s0.csv").sort_values("image_id").reset_index(drop=True)
assert len(ref) == 852 and djb("".join(ref.image_id)) == int(hdr[3]), "image ids differ"
y = ref.covid.to_numpy(); assert (y == y_k).all()
P = {}
for l in L[1:]:
    if not l.strip(): continue
    n, s = l.split(); assert len(s) == 1704, (n, len(s))
    P[n] = np.array([int(s[i:i+2], 36) for i in range(0, 1704, 2)], float)
def fauc(y, p):
    r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
E = {g: [P[f"effb0_{g}_full_pdisj_s{s}"] for s in range(3)] for g in ("none", "crop")}
for g in ("none", "crop"):
    E["off_" + g] = [pd.read_csv(f"{EP}/effb0_{g}_full_s{s}.csv").sort_values("image_id")["p_COVID-19"].to_numpy() for s in range(3)]
auc = {k: np.array([fauc(y, p) for p in v]) for k, v in E.items()}
for k, v in auc.items(): print(k, v.round(4), v.mean().round(4))
pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
def cmp(a, b):
    Pa, Pb = E[a], E[b]; k = 3; bs = np.empty(NB)
    for i in range(NB):
        ii = np.concatenate([RNG.choice(pos, len(pos)), RNG.choice(neg, len(neg))]); ss = RNG.integers(0, k, k); yy = y[ii]
        bs[i] = np.mean([fauc(yy, Pb[j][ii]) for j in ss]) - np.mean([fauc(yy, Pa[j][ii]) for j in ss])
    d = auc[b] - auc[a]; lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(a=a, b=b, a_mean=auc[a].mean(), b_mean=auc[b].mean(), diff=d.mean(), ci_lo=lo, ci_hi=hi,
                p=float(max(1/NB, min(1, 2*min((bs <= 0).mean(), (bs >= 0).mean())))), t_p=float(stats.ttest_1samp(d, 0).pvalue))
R = pd.DataFrame([cmp("none", "crop"), cmp("off_none", "none"), cmp("off_crop", "crop")])
print(R.round(4).to_string())
R.to_csv("out_r4/pdisj_external_comparisons.csv", index=False)
pd.DataFrame({k: v for k, v in auc.items()}, index=[0, 1, 2]).rename_axis("seed").to_csv("out_r4/pdisj_external_auc_by_seed.csv")
c = R.iloc[0]; o1 = R.iloc[1]; o2 = R.iloc[2]
f = lambda r: f"{r['diff']:+.3f} ({r.ci_lo:+.3f} to {r.ci_hi:+.3f}; bootstrap p {r.p:.3f}, t-test p {r.t_p:.3f})"
text = (f"The six patient-disjoint models were also tested on COVIDGR. Cropping again transferred better than the unguided input "
        f"(AUC {auc['crop'].mean():.3f} against {auc['none'].mean():.3f}; difference {f(c)}). "
        f"Compared seed by seed with the official-split models, patient-disjoint training changed the external AUC by {f(o1)} for the unguided model "
        f"and {f(o2)} for cropping. These three comparisons were added after the main analysis, are not part of the 20-comparison family, "
        f"and are reported as descriptive. ")
json.dump(dict(text=text, auc={k: v.tolist() for k, v in auc.items()}, comparisons=R.to_dict("records"),
               source="Kaggle notebook notebook2c0432effe v2, session 381186630"), open("out_r4/pdisj_external.json", "w"), indent=1)
print(text)
