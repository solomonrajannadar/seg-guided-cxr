"""Collect the session-2 analyses into tables: faithfulness and mask ablation.

Writes faithfulness_summary.csv and mask_ablation_summary.csv into --out.

Usage:
  python -m sgcxr.report_extra --runs runs/cls --out runs/report
"""
import argparse
import glob
import os

import pandas as pd

from .common import load_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for f in sorted(glob.glob(os.path.join(a.runs, "*", "faithfulness.json"))):
        s = load_json(f)
        run = os.path.basename(os.path.dirname(f))
        for k in ["cam", "cam_pre", "random", "lung"]:
            if k in s:
                rows.append({"run": run, "map": k,
                             "deletion_auc": s[k]["deletion_auc"]["mean"],
                             "deletion_ci": f"[{s[k]['deletion_auc']['ci_low']:.4f}, {s[k]['deletion_auc']['ci_high']:.4f}]",
                             "insertion_auc": s[k]["insertion_auc"]["mean"],
                             "insertion_ci": f"[{s[k]['insertion_auc']['ci_low']:.4f}, {s[k]['insertion_auc']['ci_high']:.4f}]",
                             "cam_pre_lung_energy": s.get("cam_pre_lung_energy", {}).get("mean") if k == "cam_pre" else None})
    fa = pd.DataFrame(rows)
    if len(fa):
        fa.to_csv(os.path.join(a.out, "faithfulness_summary.csv"), index=False)
        print(fa.round(4).to_string())
    rows = []
    for f in sorted(glob.glob(os.path.join(a.runs, "*", "mask_ablation.json"))):
        s = load_json(f)
        d = s["gt_minus_pred_macro_f1"]
        rows.append({"run": os.path.basename(os.path.dirname(f)), **s["config"],
                     "macro_f1_pred_masks": s["pred_masks"]["macro_f1"], "macro_f1_gt_masks": s["gt_masks"]["macro_f1"],
                     "diff_gt_minus_pred": d["diff_b_minus_a"], "diff_ci": f"[{d['ci_low']:.4f}, {d['ci_high']:.4f}]",
                     "p": d["p_two_sided"], "qc_failed_n": s.get("qc_failed_n"),
                     "qc_failed_acc_pred": s.get("qc_failed_accuracy_pred_masks"),
                     "qc_failed_acc_gt": s.get("qc_failed_accuracy_gt_masks"),
                     "qc_passed_acc_pred": s.get("qc_passed_accuracy_pred_masks")})
    ma = pd.DataFrame(rows)
    if len(ma):
        ma.to_csv(os.path.join(a.out, "mask_ablation_summary.csv"), index=False)
        print(ma.round(4).to_string())


if __name__ == "__main__":
    main()
