"""Revision explanation analyses (inference only, no training).

For one trained run:
  * Grad-CAM border energy: share of the map in the outer 10 % frame of the image, on every test image
    (where burnt-in text and markers usually sit), next to lung energy;
  * Integrated Gradients (IG, 32 steps, black baseline) on a stratified subset of test images:
    lung energy, border energy, and insertion/deletion AUC with the IG ordering, compared with
    Grad-CAM on the same images (blur baseline, as in faithfulness.py).

Usage:
  python -m sgcxr.explain_extra --cache runs/cache --run runs/cls/effb0_none_full_s0 --n_per_class 200
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .classifier import GuidedClassifier
from .common import CLASSES, get_device, save_json
from .data import CachedCXR, apply_input_mode, prepare_batch
from .faithfulness import FRACS, auc, curves, gradcams
from .metrics import mean_ci


def frame_mask(h, w, frac=0.10, device="cpu"):
    fm = torch.ones(h, w, device=device)
    bh, bw = int(round(frac * h)), int(round(frac * w))
    fm[bh:h - bh, bw:w - bw] = 0
    return fm


def integrated_gradients(model, x, m, y, steps=32, input_mode="full"):
    base = torch.zeros_like(x)
    total = torch.zeros_like(x)
    for k in range(1, steps + 1):
        xi = (base + (k / steps) * (x - base)).detach().requires_grad_(True)
        with torch.enable_grad():
            lo = model(apply_input_mode(xi, m, input_mode), m)
            g, = torch.autograd.grad(lo.gather(1, y[:, None]).sum(), xi)
        total += g
    att = ((x - base) * total / steps)[:, 0].abs()
    att = F.avg_pool2d(att[:, None], 9, stride=1, padding=4)[:, 0]          # light smoothing for ranking ties
    mn = att.flatten(1).min(1)[0][:, None, None]; mx = att.flatten(1).max(1)[0][:, None, None]
    return (att - mn) / (mx - mn + 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--n_per_class", type=int, default=200)
    ap.add_argument("--ig_steps", type=int, default=32)
    a = ap.parse_args()
    out_json = os.path.join(a.run, "explain_extra.json")
    if os.path.exists(out_json):
        print("Already done:", out_json); return
    import torchvision.transforms.functional as TF
    dev = get_device(); amp = dev.type == "cuda"
    ck = torch.load(os.path.join(a.run, "best.pt"), map_location=dev); args = ck["args"]
    model = GuidedClassifier(args["backbone"], args["guidance"], len(CLASSES), pretrained=False).to(dev)
    model.load_state_dict(ck["model"]); model.eval()
    ds = CachedCXR(a.cache, "test", args["mask_source"])
    gt_lung = np.load(os.path.join(a.cache, "lung_gt_u8.npy"), mmap_mode="r")
    fm = None
    rows = []
    for b in DataLoader(ds, a.bs, num_workers=2):                         # 1. Grad-CAM border energy, all images
        x, m, y, _ = prepare_batch(b, dev, train=False)
        x = apply_input_mode(x, m, args["input_mode"])
        cam, _ = gradcams(model, x, m, y)
        if fm is None:
            fm = frame_mask(*cam.shape[-2:], device=dev)
        tot = cam.flatten(1).sum(1) + 1e-8
        for j, k in enumerate(b["k"].numpy()):
            rows.append({"image_id": ds.m.image_id[k], "label": int(ds.labels[k]),
                         "cam_border_energy": float((cam[j] * fm).sum() / tot[j])})
    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(a.run, "border_energy_per_image.csv"), index=False)
    rng = np.random.default_rng(0)                                         # 2. IG on a stratified subset
    sub = np.concatenate([rng.choice(np.where(ds.labels == c)[0], min(a.n_per_class, (ds.labels == c).sum()), replace=False)
                          for c in range(len(CLASSES))])
    dss = CachedCXR(a.cache, "test", args["mask_source"], rows=sorted(sub.tolist()))
    recs = {k: {"del": [], "ins": []} for k in ["ig", "cam"]}
    ig_rows = []
    for b in DataLoader(dss, max(4, a.bs // 4), num_workers=2):
        x, m, y, _ = prepare_batch(b, dev, train=False)
        xm = apply_input_mode(x, m, args["input_mode"])
        ig = integrated_gradients(model, x, m, y, a.ig_steps, args["input_mode"])
        cam, _ = gradcams(model, xm, m, y)
        lung = torch.from_numpy(np.stack([np.asarray(gt_lung[dss.idx[k]]) for k in b["k"].numpy()])).to(dev).float()
        for name, mp in (("ig", ig), ("cam", cam)):
            d, i = curves(model, xm, m, y, mp, TF.gaussian_blur(xm, kernel_size=31, sigma=10.0), amp)
            recs[name]["del"].append(d); recs[name]["ins"].append(i)
        t = ig.flatten(1).sum(1) + 1e-8
        for j, k in enumerate(b["k"].numpy()):
            ig_rows.append({"image_id": dss.m.image_id[k], "label": int(dss.labels[k]),
                            "ig_lung_energy": float((ig[j] * lung[j]).sum() / t[j]),
                            "ig_border_energy": float((ig[j] * fm).sum() / t[j])})
    igdf = pd.DataFrame(ig_rows)
    for name in recs:
        igdf[f"{name}_del_auc"] = auc(np.concatenate(recs[name]["del"]))
        igdf[f"{name}_ins_auc"] = auc(np.concatenate(recs[name]["ins"]))
    igdf.to_csv(os.path.join(a.run, "ig_subset_per_image.csv"), index=False)
    summ = {"border_frame": "outer 10 % of each side", "cam_border_energy": mean_ci(per.cam_border_energy),
            "uniform_border_reference": float(fm.mean()), "ig_steps": a.ig_steps, "ig_subset_n": int(len(igdf)),
            **{c: mean_ci(igdf[c]) for c in igdf.columns if c.endswith(("_auc", "_energy"))}}
    save_json(summ, out_json)
    print({k: (round(v["mean"], 4) if isinstance(v, dict) else v) for k, v in summ.items()})


if __name__ == "__main__":
    main()
