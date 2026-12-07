"""Predict lung masks for every image with the trained U-Net.

The classifier uses these predicted masks (not the ground truth) in every split, because
a deployed system would only have predicted masks. Note: masks for training images are
predicted by a U-Net that saw those images, so they are better than masks for test images;
the test-split Dice from train_seg is the honest measure.

Writes <cache>/pred_lung_u8.npy and adds pred_dice / pred_area / pred_qc_ok to the manifest.

Usage:
  python -m sgcxr.predict_masks --cache runs/cache --seg runs/seg_unet
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .common import get_device, save_json
from .data import CachedCXR, prepare_batch
from .metrics import dice_iou
from .unet import UNet, postprocess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--seg", required=True)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    out_path = os.path.join(a.cache, "pred_lung_u8.npy")
    done_flag = os.path.join(a.cache, "pred_masks_info.json")
    if os.path.exists(done_flag):
        print("Predicted masks already exist:", out_path)
        return
    dev = get_device()
    amp = dev.type == "cuda"
    ck = torch.load(os.path.join(a.seg, "best.pt"), map_location=dev)
    model = UNet(1, 1, ck["args"]["base"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    ds = CachedCXR(a.cache, None, "gt")
    dl = DataLoader(ds, a.bs, num_workers=a.workers)
    n, s = len(ds), ds.img.shape[-1]
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.uint8, shape=(n, s, s))
    with torch.no_grad():
        for b in dl:
            x, _, _, _ = prepare_batch(b, dev, train=False)
            with torch.autocast(dev.type, enabled=amp):
                p = torch.sigmoid(model(x)).float()[:, 0].cpu().numpy() > 0.5
            for k, pm in zip(b["k"].numpy(), p):
                out[ds.idx[k]] = postprocess(pm)
    out.flush()
    m = pd.read_csv(os.path.join(a.cache, "cache_manifest.csv"))
    gt = np.load(os.path.join(a.cache, "lung_gt_u8.npy"), mmap_mode="r")
    dice = np.empty(n)
    for s0 in range(0, n, 2048):
        dice[s0:s0 + 2048] = dice_iou(np.asarray(out[s0:s0 + 2048]), np.asarray(gt[s0:s0 + 2048]))[0]
    m["pred_dice"] = dice
    m["pred_area"] = np.asarray(out).reshape(n, -1).mean(1)
    lo, hi = np.percentile(m.lung_area[m.split == "train"], [0.5, 99.5])
    m["pred_qc_ok"] = (m.pred_area >= lo * 0.8) & (m.pred_area <= hi * 1.2)
    m.to_csv(os.path.join(a.cache, "cache_manifest.csv"), index=False)
    info = {"checkpoint": os.path.join(a.seg, "best.pt"),
            "dice_vs_gt_by_split": m.groupby("split").pred_dice.mean().to_dict(),
            "qc_fail_by_split": (~m.pred_qc_ok).groupby(m.split).sum().astype(int).to_dict(),
            "qc_rule": f"predicted lung area within [0.8 x {lo:.3f}, 1.2 x {hi:.3f}] (train GT 0.5-99.5th pct)",
            "note": "Train-split masks are predicted by a U-Net trained on them; only the test Dice is unbiased."}
    save_json(info, done_flag)
    print(info)
    save_examples(a.cache, m, os.path.join(a.seg, "pred_mask_examples.png"))


def save_examples(cache, m, png, k=8, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    img = np.load(os.path.join(cache, "images_u8.npy"), mmap_mode="r")
    gt = np.load(os.path.join(cache, "lung_gt_u8.npy"), mmap_mode="r")
    pr = np.load(os.path.join(cache, "pred_lung_u8.npy"), mmap_mode="r")
    t = m[m.split == "test"]
    rows = t.sample(min(k, len(t)), random_state=seed)      # random, not hand-picked
    fig, ax = plt.subplots(2, len(rows), figsize=(2 * len(rows), 4.2))
    ax = np.atleast_2d(ax).reshape(2, -1)
    for c, r in enumerate(rows.itertuples()):
        for rr, (mk, name) in enumerate([(gt, "GT"), (pr, "U-Net")]):
            ax[rr, c].imshow(img[r.idx], cmap="gray")
            ax[rr, c].contour(mk[r.idx], levels=[0.5], colors=["lime" if rr == 0 else "red"], linewidths=0.7)
            ax[rr, c].set_title(f"{name} {r.class_name}\nDice {r.pred_dice:.3f}" if rr else f"{name} {r.class_name}", fontsize=6)
            ax[rr, c].axis("off")
    fig.tight_layout()
    fig.savefig(png, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
