"""E6: collect every finished run into tables and run the paired comparisons.

Outputs (in --out):
  all_runs.csv            one row per run (val and test metrics, params, time)
  summary_by_config.csv   mean +/- SD over seeds per configuration
  paired_vs_none.csv      each guidance variant vs 'none', same backbone and seed:
                          paired bootstrap on macro-F1 and macro-AUC, McNemar on accuracy,
                          Holm correction across the variants
  gradcam_summary.csv     E4 numbers for every run that has them
  RESULTS.md              the same tables in Markdown

Usage:
  python -m sgcxr.compare --runs runs/cls --out runs/report
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from .common import CLASSES, load_json, save_json
from .metrics import mcnemar, paired_bootstrap


def load_runs(root):
    rows = []
    for mj in sorted(glob.glob(os.path.join(root, "*", "metrics.json"))):
        r = load_json(mj)
        d = os.path.dirname(mj)
        c = r["config"]
        row = dict(run=os.path.basename(d), path=d, **c,
                   selected_epoch=r["selected_epoch"], params_M=r["params"] / 1e6,
                   train_minutes=r["train_minutes"], infer_ms=r["test_inference_ms_per_image"],
                   attention_b=r.get("attention_b_final"))
        for sp in ["val", "test"]:
            a = r[sp]["all"]
            for k in ["accuracy", "macro_f1", "macro_auc", "ece"]:
                row[f"{sp}_{k}"] = a[k]
            if sp == "test":
                for cn in CLASSES:
                    row[f"test_sens_{cn}"] = a[cn]["sensitivity"]
                    row[f"test_spec_{cn}"] = a[cn]["specificity"]
                for k in ["accuracy", "macro_f1", "macro_auc"]:
                    ci = r["test"]["ci95"][k]
                    row[f"test_{k}_ci"] = f"[{ci['ci_low']:.4f}, {ci['ci_high']:.4f}]"
                if "excluding_near_duplicates" in r["test"]:
                    row["test_macro_f1_no_neardup"] = r["test"]["excluding_near_duplicates"]["macro_f1"]
        rows.append(row)
    return pd.DataFrame(rows)


def probs(path, split="test"):
    df = pd.read_csv(os.path.join(path, f"{split}_preds.csv")).sort_values("idx")
    return df.label.to_numpy(), df[[f"p_{c}" for c in CLASSES]].to_numpy()


def md(df):
    try:
        return df.to_markdown(index=False)
    except ImportError:            # tabulate missing
        return "```\n" + df.to_string(index=False) + "\n```"


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def paired_vs_none(df):
    out = []
    key = ["backbone", "input_mode", "mask_source", "seed"]
    base = df[df.guidance == "none"].set_index(key)
    for r in df[df.guidance != "none"].itertuples():
        k = (r.backbone, r.input_mode, r.mask_source, r.seed)
        if k not in base.index:
            continue
        y, pa = probs(base.loc[k, "path"])
        y2, pb = probs(r.path)
        assert (y == y2).all()
        row = dict(backbone=r.backbone, guidance=r.guidance, input_mode=r.input_mode, seed=r.seed)
        for met in ["macro_f1", "macro_auc"]:
            pb_ = paired_bootstrap(y, pa, pb, met)
            row[f"d_{met}"] = pb_["diff_b_minus_a"]
            row[f"d_{met}_ci"] = f"[{pb_['ci_low']:.4f}, {pb_['ci_high']:.4f}]"
            row[f"p_{met}"] = pb_["p_two_sided"]
        mc = mcnemar(y, pa.argmax(1), pb.argmax(1))
        row["p_mcnemar_acc"] = mc["p_exact"]
        out.append(row)
    res = pd.DataFrame(out)
    if len(res):
        for col in ["p_macro_f1", "p_macro_auc", "p_mcnemar_acc"]:
            res[col + "_holm"] = res.groupby(["backbone", "input_mode", "seed"])[col].transform(lambda s: holm(s.values))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = load_runs(a.runs)
    if df.empty:
        print("No finished runs found.")
        return
    df.to_csv(os.path.join(a.out, "all_runs.csv"), index=False)
    cfg = ["backbone", "guidance", "input_mode", "mask_source"]
    mets = ["val_macro_f1", "test_accuracy", "test_macro_f1", "test_macro_auc", "test_ece"]
    g = df.groupby(cfg)
    summ = g[mets].agg(["mean", "std", "count"])
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(os.path.join(a.out, "summary_by_config.csv"), index=False)
    pv = paired_vs_none(df)
    pv.to_csv(os.path.join(a.out, "paired_vs_none.csv"), index=False)

    gc = []
    for r in df.itertuples():
        f = os.path.join(r.path, "gradcam_metrics.json")
        if os.path.exists(f):
            s = load_json(f)
            row = dict(run=r.run, backbone=r.backbone, guidance=r.guidance, input_mode=r.input_mode, seed=r.seed,
                       lung_energy=s["lung_energy"]["mean"], lung_area_baseline=s["lung_area_uniform_baseline"]["mean"])
            for k in ["inf_energy", "inf_area", "pointing_hit", "inf_iou", "inf_pixel_auc"]:
                if k in s:
                    row[k] = s[k]["mean"]
            gc.append(row)
    gc = pd.DataFrame(gc)
    if len(gc):
        gc.to_csv(os.path.join(a.out, "gradcam_summary.csv"), index=False)

    with open(os.path.join(a.out, "RESULTS.md"), "w") as f:
        f.write("# Results (generated from saved runs; do not edit by hand)\n\n")
        f.write("Test metrics are from a single test pass per run with the validation-selected checkpoint.\n")
        f.write("Confidence intervals resample images (no patient IDs are available).\n\n")
        f.write("## Mean +/- SD over seeds\n\n" + md(summ.round(4)) + "\n\n")
        if len(pv):
            f.write("## Guidance vs none (paired, same seed)\n\n" + md(pv.round(4)) + "\n\n")
        if len(gc):
            f.write("## Grad-CAM vs ground-truth masks\n\n" + md(gc.round(4)) + "\n\n")
        f.write("## All runs\n\n" + md(df.drop(columns=["path"]).round(4)) + "\n")
    print(summ.round(4).to_string())


if __name__ == "__main__":
    main()
