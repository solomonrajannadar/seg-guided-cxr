"""Train and evaluate one classifier configuration (E2, E3, E5).

Rules enforced here:
  * the checkpoint is selected on validation macro-F1 only;
  * the test split is predicted once, after training, with that checkpoint;
  * probabilities for val and test are saved so every statistic can be recomputed later.

Usage:
  python -m sgcxr.train_cls --cache runs/cache --out runs/cls/effb0_none_s0 \
      --backbone efficientnet_b0 --guidance none --seed 0
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .classifier import GUIDANCE, GuidedClassifier, count_params
from .common import CLASSES, env_info, get_device, save_json, set_seed
from .data import CachedCXR, apply_input_mode, prepare_batch
from .metrics import bootstrap_ci, classification_metrics


def run_inference(model, loader, device, amp, input_mode):
    model.eval()
    probs = []
    with torch.no_grad():
        for b in loader:
            x, m, _, _ = prepare_batch(b, device, train=False)
            x = apply_input_mode(x, m, input_mode)
            with torch.autocast(device.type, enabled=amp):
                lo = model(x, m)
            probs.append(F.softmax(lo.float(), 1).cpu().numpy())
    return np.concatenate(probs)


def save_preds(ds, prob, path):
    df = ds.m[["idx", "image_id", "label", "class_name"]].copy()
    if "near_dup_of_train" in ds.m:
        df["near_dup_of_train"] = ds.m.near_dup_of_train.values
    for c, name in enumerate(CLASSES):
        df[f"p_{name}"] = prob[:, c]
    df["pred"] = prob.argmax(1)
    df.to_csv(path, index=False)


def summarize(ds, prob):
    y = ds.labels
    res = {"all": classification_metrics(y, prob), "ci95": bootstrap_ci(y, prob)}
    if "near_dup_of_train" in ds.m and ds.m.near_dup_of_train.any():
        keep = ~ds.m.near_dup_of_train.to_numpy().astype(bool)
        res["excluding_near_duplicates"] = classification_metrics(y[keep], prob[keep])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backbone", default="efficientnet_b0")
    ap.add_argument("--guidance", default="none", choices=GUIDANCE)
    ap.add_argument("--input_mode", default="full", choices=["full", "lung_only", "nonlung_only"])
    ap.add_argument("--mask_source", default="pred", choices=["pred", "gt"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--label_smoothing", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--max_steps", type=int, default=0, help="debug only")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "metrics.json")):
        print("Already done:", a.out)
        return
    set_seed(a.seed)
    dev = get_device()
    amp = dev.type == "cuda"
    tr = CachedCXR(a.cache, "train", a.mask_source)
    va = CachedCXR(a.cache, "val", a.mask_source)
    te = CachedCXR(a.cache, "test", a.mask_source)
    g = torch.Generator().manual_seed(a.seed)
    dl_tr = DataLoader(tr, a.bs, shuffle=True, num_workers=a.workers, drop_last=True, generator=g, pin_memory=amp)
    dl_va = DataLoader(va, a.bs * 2, num_workers=a.workers, pin_memory=amp)
    dl_te = DataLoader(te, a.bs * 2, num_workers=a.workers, pin_memory=amp)

    model = GuidedClassifier(a.backbone, a.guidance, len(CLASSES), pretrained=not a.no_pretrained).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_per_ep = a.max_steps or len(dl_tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * steps_per_ep, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=amp)
    crit = torch.nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)

    hist, best, bad = [], -1.0, 0
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        tl, n = 0.0, 0
        for s, b in enumerate(dl_tr):
            if a.max_steps and s >= a.max_steps:
                break
            x, m, y, _ = prepare_batch(b, dev, train=True)
            x = apply_input_mode(x, m, a.input_mode)
            with torch.autocast(dev.type, enabled=amp):
                loss = crit(model(x, m), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item(); n += 1
        pv = run_inference(model, dl_va, dev, amp, a.input_mode)
        mv = classification_metrics(va.labels, pv)
        row = {"epoch": ep + 1, "train_loss": tl / max(n, 1), "val_loss": mv["nll"],
               "val_acc": mv["accuracy"], "val_macro_f1": mv["macro_f1"], "val_macro_auc": mv["macro_auc"],
               "attention_b": model.attention_b, "minutes": (time.time() - t0) / 60}
        hist.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        pd.DataFrame(hist).to_csv(os.path.join(a.out, "history.csv"), index=False)
        if mv["macro_f1"] > best:
            best, bad = mv["macro_f1"], 0
            torch.save({"model": model.state_dict(), "epoch": ep + 1, "args": vars(a)},
                       os.path.join(a.out, "best.pt"))
        else:
            bad += 1
            if bad >= a.patience:
                print(f"Early stop at epoch {ep + 1}")
                break

    ck = torch.load(os.path.join(a.out, "best.pt"), map_location=dev)
    model.load_state_dict(ck["model"])
    pv = run_inference(model, dl_va, dev, amp, a.input_mode)
    t1 = time.time()
    pt = run_inference(model, dl_te, dev, amp, a.input_mode)       # the only test pass
    infer_ms = (time.time() - t1) / len(te) * 1000
    save_preds(va, pv, os.path.join(a.out, "val_preds.csv"))
    save_preds(te, pt, os.path.join(a.out, "test_preds.csv"))
    res = {"config": {k: getattr(a, k) for k in ["backbone", "guidance", "input_mode", "mask_source", "seed"]},
           "selected_epoch": ck["epoch"], "epochs_run": len(hist),
           "val": summarize(va, pv), "test": summarize(te, pt),
           "attention_b_final": model.attention_b,
           "params": count_params(model), "train_minutes": hist[-1]["minutes"],
           "test_inference_ms_per_image": infer_ms, "env": env_info(), "args": vars(a)}
    save_json(res, os.path.join(a.out, "metrics.json"))
    print(f"[{a.out}] val macro-F1 {res['val']['all']['macro_f1']:.4f} | "
          f"test macro-F1 {res['test']['all']['macro_f1']:.4f} acc {res['test']['all']['accuracy']:.4f}")


if __name__ == "__main__":
    main()
