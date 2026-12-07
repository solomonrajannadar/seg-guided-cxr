"""Does mask quality matter? Re-score the test split of a guided run with ground-truth lung masks.

The model is the same checkpoint (trained with U-Net masks). Only the mask given at test
time changes: 'pred' (U-Net, as deployed) vs 'gt' (ground truth, an upper bound).
Also reports accuracy on the test images whose predicted mask failed the area check.

Usage:
  python -m sgcxr.mask_ablation --cache runs/cache --run runs/cls/effb0_crop_full_s0
"""
import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from .classifier import GuidedClassifier
from .common import CLASSES, get_device, save_json
from .data import CachedCXR
from .metrics import classification_metrics, paired_bootstrap
from .train_cls import run_inference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--bs", type=int, default=64)
    a = ap.parse_args()
    out_json = os.path.join(a.run, "mask_ablation.json")
    if os.path.exists(out_json):
        print("Already done:", out_json)
        return
    dev = get_device()
    amp = dev.type == "cuda"
    ck = torch.load(os.path.join(a.run, "best.pt"), map_location=dev)
    args = ck["args"]
    model = GuidedClassifier(args["backbone"], args["guidance"], len(CLASSES), pretrained=False).to(dev)
    model.load_state_dict(ck["model"])
    probs, ds = {}, None
    for src in ["pred", "gt"]:
        ds = CachedCXR(a.cache, "test", src)
        probs[src] = run_inference(model, DataLoader(ds, a.bs, num_workers=2), dev, amp, args["input_mode"])
    y = ds.labels
    res = {"config": {k: args[k] for k in ["backbone", "guidance", "input_mode", "seed"]},
           "pred_masks": classification_metrics(y, probs["pred"]),
           "gt_masks": classification_metrics(y, probs["gt"]),
           "gt_minus_pred_macro_f1": paired_bootstrap(y, probs["pred"], probs["gt"], "macro_f1")}
    if "pred_qc_ok" in ds.m:
        bad = ~ds.m.pred_qc_ok.to_numpy().astype(bool)
        res["qc_failed_n"] = int(bad.sum())
        if bad.sum() > 0:
            res["qc_failed_accuracy_pred_masks"] = float((probs["pred"][bad].argmax(1) == y[bad]).mean())
            res["qc_failed_accuracy_gt_masks"] = float((probs["gt"][bad].argmax(1) == y[bad]).mean())
            res["qc_passed_accuracy_pred_masks"] = float((probs["pred"][~bad].argmax(1) == y[~bad]).mean())
    save_json(res, out_json)
    print(a.run, "macro-F1 pred", round(res["pred_masks"]["macro_f1"], 4), "gt", round(res["gt_masks"]["macro_f1"], 4))


if __name__ == "__main__":
    main()
