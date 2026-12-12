"""Per-seed paired t-tests for the internal r2 comparisons (all-test and adult-test macro-F1)."""
import glob, os
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import f1_score
ROOTS = ["bundle_raw/revision/files/runs/cls", "bundle_r2/runs/cls", "bundle_r3/runs/cls", "bundle_r5/runs/cls"]
ped = set(pd.read_csv("bundle_raw/revision/source_audit_per_image.csv").query("paediatric_kermany == True").image_id)
F = {}
for r in ROOTS:
    for d in glob.glob(f"{r}/*"):
        f = f"{d}/test_preds.csv"
        if not os.path.exists(f): continue
        n = os.path.basename(d); cfg, s = n.rsplit("_s", 1)
        t = pd.read_csv(f); ad = ~t.image_id.isin(ped)
        F.setdefault(cfg, {})[int(s)] = {"all test": f1_score(t.label, t.pred, average="macro"),
                                         "adult test": f1_score(t.label[ad], t.pred[ad], average="macro")}
C = pd.read_csv("out_r2/r2_comparisons.csv")
tp = []
for r in C.itertuples():
    sh = sorted(set(F[r.a]) & set(F[r.b]))
    d = np.array([F[r.b][s][r.subset] - F[r.a][s][r.subset] for s in sh])
    tp.append(float(stats.ttest_1samp(d, 0).pvalue) if len(d) > 1 else np.nan)
C["t_p_per_seed"] = tp
C.to_csv("out_r4/r2_comparisons_t.csv", index=False)
print(C[["a", "b", "family", "subset", "diff_b_minus_a", "p_holm", "t_p_per_seed"]].to_string())
