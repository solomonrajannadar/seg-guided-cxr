"""E1: train the U-Net lung segmenter on the official train split.

The checkpoint is chosen by mean Dice on the validation split. The test split is scored
once, after training, with the chosen checkpoint (raw threshold 0.5 and with the
connected-component post-processing that predict_masks uses).

Usage:
  python -m sgcxr.train_seg --cache runs/cache --out runs/seg_unet --epochs 25
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .common import env_info, get_device, save_json, set_seed
from .data import CachedCXR, prepare_batch
from .metrics import dice_iou, mean_ci
from .unet import UNet, dice_loss, postprocess


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    probs = []
    for b in loader:
        x, _, _, _ = prepare_batch(b, device, train=False)
        with torch.autocast(device.type, enabled=amp):
            p = torch.sigmoid(model(x)).float()
        probs.append((p[:, 0] * 255).round().byte().cpu().numpy())
    return np.concatenate(probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max_steps", type=int, default=0, help="debug: stop each epoch after N steps")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "seg_metrics.json")):
        print("E1 already done:", a.out)
        return
    set_seed(a.seed)
    dev = get_device()
    amp = dev.type == "cuda"
    tr = CachedCXR(a.cache, "train", "gt")
    va = CachedCXR(a.cache, "val", "gt")
    te = CachedCXR(a.cache, "test", "gt")
    g = torch.Generator().manual_seed(a.seed)
    dl_tr = DataLoader(tr, a.bs, shuffle=True, num_workers=a.workers, drop_last=True, generator=g, pin_memory=amp)
    dl_va = DataLoader(va, a.bs * 2, num_workers=a.workers, pin_memory=amp)
    dl_te = DataLoader(te, a.bs * 2, num_workers=a.workers, pin_memory=amp)

    model = UNet(1, 1, a.base).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (a.max_steps or len(dl_tr))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=amp)
    bce = torch.nn.BCEWithLogitsLoss()
    hist, best = [], -1
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        tl, n = 0.0, 0
        for s, b in enumerate(dl_tr):
            if a.max_steps and s >= a.max_steps:
                break
            x, m, _, _ = prepare_batch(b, dev, train=True)
            with torch.autocast(dev.type, enabled=amp):
                lo = model(x)
                loss = bce(lo, m) + dice_loss(lo.float(), m)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item(); n += 1
        pv = predict(model, dl_va, dev, amp)
        dv, iv = dice_iou(pv > 127, np.stack([va.mask[i] for i in va.idx]))
        row = {"epoch": ep + 1, "train_loss": tl / max(n, 1), "val_dice": float(dv.mean()),
               "val_iou": float(iv.mean()), "minutes": (time.time() - t0) / 60}
        hist.append(row)
        print(row, flush=True)
        if row["val_dice"] > best:
            best = row["val_dice"]
            torch.save({"model": model.state_dict(), "epoch": ep + 1, "args": vars(a)},
                       os.path.join(a.out, "best.pt"))
        pd.DataFrame(hist).to_csv(os.path.join(a.out, "history.csv"), index=False)

    # Test: once, with the validation-selected checkpoint.
    ck = torch.load(os.path.join(a.out, "best.pt"), map_location=dev)
    model.load_state_dict(ck["model"])
    pt = predict(model, dl_te, dev, amp)
    gt = np.stack([te.mask[i] for i in te.idx])
    raw = pt > 127
    post = np.stack([postprocess(p) for p in raw])
    d_raw, i_raw = dice_iou(raw, gt)
    d_post, i_post = dice_iou(post, gt)
    per = te.m[["image_id", "class_name"]].copy()
    per["dice"], per["iou"], per["dice_raw"], per["iou_raw"] = d_post, i_post, d_raw, i_raw
    per.to_csv(os.path.join(a.out, "test_per_image.csv"), index=False)
    res = {"selected_epoch": ck["epoch"], "val_dice_at_selection": best,
           "test_postprocessed": {"dice": mean_ci(d_post), "iou": mean_ci(i_post)},
           "test_raw_threshold_0.5": {"dice": mean_ci(d_raw), "iou": mean_ci(i_raw)},
           "test_by_class_postprocessed": {c: {"dice": mean_ci(g.dice), "iou": mean_ci(g.iou)}
                                           for c, g in per.groupby("class_name")},
           "params": sum(p.numel() for p in model.parameters()),
           "train_minutes": hist[-1]["minutes"] if hist else 0, "env": env_info(), "args": vars(a)}
    save_json(res, os.path.join(a.out, "seg_metrics.json"))
    print("Test Dice (post-processed):", res["test_postprocessed"]["dice"])


if __name__ == "__main__":
    main()
