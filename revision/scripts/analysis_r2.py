"""Revision-2 internal analyses: controls, no-paediatric training, extra seeds and other new runs.

Runs are read from several roots (later roots override earlier ones with the same run name).
Every comparison is a two-level bootstrap (images and seeds, seed indices paired on the seeds both
configurations have), Holm-corrected within its family. Writes OUT/r2_*.csv.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis import holm, probs, CLASSES  # noqa: E402

RNG = np.random.default_rng(20261209)
NB = 2000


def collect(roots):
    runs = {}
    for root in roots:
        for d in sorted(glob.glob(os.path.join(root, "*"))):
            if os.path.exists(os.path.join(d, "test_preds.csv")):
                runs[os.path.basename(d)] = d
    return runs


def config_of(name):
    return name.rsplit("_s", 1)[0], int(name.rsplit("_s", 1)[1])


def macro_f1(y, p):
    return f1_score(y, p.argmax(1), average="macro")


def table(runs, split="test", subset=None):
    out = {}
    for name, d in runs.items():
        cfg, s = config_of(name)
        df = pd.read_csv(os.path.join(d, f"{split}_preds.csv")).sort_values("image_id").reset_index(drop=True)
        if subset is not None:
            df = df[df.image_id.isin(subset)].reset_index(drop=True)
        out.setdefault(cfg, {})[s] = df
    return out


def diff(T, a, b, nb=NB):
    seeds = sorted(set(T[a]) & set(T[b]))
    ya = T[a][seeds[0]].label.to_numpy()
    for s in seeds:
        assert (T[a][s].image_id.to_numpy() == T[b][s].image_id.to_numpy()).all()
    Pa = [probs(T[a][s]) for s in seeds]; Pb = [probs(T[b][s]) for s in seeds]
    n, k = len(ya), len(seeds)
    point = np.mean([macro_f1(ya, p) for p in Pb]) - np.mean([macro_f1(ya, p) for p in Pa])
    bs = np.empty(nb)
    for i in range(nb):
        ii = RNG.integers(0, n, n); ss = RNG.integers(0, k, k)
        bs[i] = np.mean([macro_f1(ya[ii], Pb[j][ii]) for j in ss]) - np.mean([macro_f1(ya[ii], Pa[j][ii]) for j in ss])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(a=a, b=b, seeds=len(seeds), diff_b_minus_a=point, ci_lo=lo, ci_hi=hi,
                p=float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))))


def summary(T, label):
    rows = []
    for cfg, d in sorted(T.items()):
        f = [macro_f1(df.label.to_numpy(), probs(df)) for df in d.values()]
        rows.append(dict(subset=label, config=cfg, seeds=len(f), macro_f1_mean=np.mean(f), macro_f1_sd=np.std(f, ddof=1) if len(f) > 1 else np.nan))
    return pd.DataFrame(rows)


def main(roots, source_audit, OUT, families):
    os.makedirs(OUT, exist_ok=True)
    runs = collect(roots)
    sa = pd.read_csv(source_audit)
    adult = set(sa[~sa.paediatric_kermany].image_id)
    T = {"all test": table(runs), "adult test": table(runs, subset=adult), "val": table(runs, split="val")}
    pd.concat([summary(t, k) for k, t in T.items()]).to_csv(os.path.join(OUT, "r2_summary.csv"), index=False)
    allrows = []
    for fam, (subset, pairs) in families.items():
        rows = [diff(T[subset], a, b) for a, b in pairs if a in T[subset] and b in T[subset]]
        if not rows:
            continue
        df = pd.DataFrame(rows); df["family"] = fam; df["subset"] = subset; df["p_holm"] = holm(df.p)
        allrows.append(df)
    pd.concat(allrows).to_csv(os.path.join(OUT, "r2_comparisons.csv"), index=False)


FAMILIES = {
    "controls": ("all test", [("effb0_crop_full", "effb0_boxmask_full"), ("effb0_none_full", "effb0_boxmask_full"),
                              ("effb0_crop_full", "effb0_croplung_full"), ("effb0_none_lung_only", "effb0_croplung_full"),
                              ("effb0_none_full", "effb0_none_mask_only")]),
    "noped_adult": ("adult test", [("effb0_none_full", "effb0_none_full_noped"), ("effb0_crop_full", "effb0_crop_full_noped"),
                                   ("effb0_none_full_noped", "effb0_crop_full_noped")]),
    "noped_all": ("all test", [("effb0_none_full", "effb0_none_full_noped"), ("effb0_crop_full", "effb0_crop_full_noped")]),
    "guidance": ("all test", [("effb0_none_full", f"effb0_{g}_full") for g in ["crop", "channel", "attention"]]),
    "fixb": ("all test", [("effb0_attention_full", f"effb0_attnfix{b}_full") for b in ["0", "25", "75"]]
             + [("effb0_none_full", f"effb0_attnfix{b}_full") for b in ["0", "25", "75"]]),
    "convnext": ("all test", [("cnxt_none_full", "cnxt_crop_full")]),
    "schedule": ("all test", [("effb0_none_full_cos", "effb0_crop_full_cos"), ("effb0_none_full", "effb0_none_full_cos"),
                              ("effb0_crop_full", "effb0_crop_full_cos")]),
}

if __name__ == "__main__":
    main(sys.argv[2:], sys.argv[1], "/home/claude/revision/out_r2", FAMILIES)
