"""Frozen foundation-model baseline: RAD-DINO [Pérez-García et al., Nat. Mach. Intell. 2025] features
+ multinomial logistic regression, on the same COVID-QU-Ex split, with the full image or the lung crop.

The encoder is not trained. The regularisation strength C is chosen on VALIDATION macro-F1 only;
the test split and COVIDGR are scored once with the chosen C.

Usage (needs Internet for the Hugging Face weights 'microsoft/rad-dino'):
  python -m sgcxr.probe --cache runs/cache --out runs/probe --covidgr_dir /tmp/covidgr --runs runs
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

from .classifier import mask_bbox_theta
from .common import CLASSES, get_device, save_json


def encode(model, img_u8, mask_u8, dev, mode, bs=64, size=518):
    mean = torch.tensor([0.5307, 0.5307, 0.5307], device=dev).view(1, 3, 1, 1)   # RAD-DINO processor values
    std = torch.tensor([0.2583, 0.2583, 0.2583], device=dev).view(1, 3, 1, 1)
    out = []
    for s in range(0, len(img_u8), bs):
        x = torch.from_numpy(np.asarray(img_u8[s:s + bs])).to(dev).float().unsqueeze(1) / 255
        m = torch.from_numpy(np.asarray(mask_u8[s:s + bs])).to(dev).float().unsqueeze(1)
        if mode == "crop":
            th = mask_bbox_theta(m)
            x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), mode="bilinear", align_corners=False)
        x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False).clamp(0, 1).expand(-1, 3, -1, -1)
        with torch.no_grad(), torch.autocast(dev.type, enabled=dev.type == "cuda"):
            o = model(pixel_values=(x - mean) / std)
        out.append(o.pooler_output.float().cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", default="", help="runs folder with seg_unet/ (for COVIDGR masks)")
    ap.add_argument("--covidgr_dir", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "probe_metrics.json")):
        print("Already done"); return
    from transformers import AutoModel
    dev = get_device()
    enc = AutoModel.from_pretrained("microsoft/rad-dino").to(dev).eval()
    m = pd.read_csv(os.path.join(a.cache, "cache_manifest.csv"))
    img = np.load(os.path.join(a.cache, "images_u8.npy"), mmap_mode="r")
    msk = np.load(os.path.join(a.cache, "pred_lung_u8.npy"), mmap_mode="r")
    ext = None
    if a.covidgr_dir:
        from .external_eval import fetch, load_all, predict_masks
        meta, _ = fetch(a.covidgr_dir)
        eimg, _ = load_all(meta.path.tolist(), os.cpu_count() or 2)
        emask = predict_masks(eimg, os.path.join(a.runs, "seg_unet"), dev, 64)
        ext = (meta, eimg, emask)
    res = {"encoder": "microsoft/rad-dino (frozen)", "head": "multinomial logistic regression, C chosen on validation macro-F1"}
    for mode in ["full", "crop"]:
        feats = {}
        for split in ["train", "val", "test"]:
            idx = m.idx[m.split == split].to_numpy()
            feats[split] = (encode(enc, img[idx], msk[idx], dev, mode), m.label[m.split == split].to_numpy(), m.image_id[m.split == split].to_numpy())
        mu, sd = feats["train"][0].mean(0), feats["train"][0].std(0) + 1e-6
        Z = {k: ((v[0] - mu) / sd, v[1], v[2]) for k, v in feats.items()}
        best = None
        for C in [0.001, 0.01, 0.1, 1.0]:
            clf = LogisticRegression(C=C, max_iter=3000).fit(Z["train"][0], Z["train"][1])
            f1 = f1_score(Z["val"][1], clf.predict(Z["val"][0]), average="macro")
            if best is None or f1 > best[0]:
                best = (f1, C, clf)
        f1v, C, clf = best
        pt = clf.predict_proba(Z["test"][0])
        df = pd.DataFrame({"image_id": Z["test"][2], "label": Z["test"][1], **{f"p_{c}": pt[:, i] for i, c in enumerate(CLASSES)}, "pred": pt.argmax(1)})
        df.to_csv(os.path.join(a.out, f"test_preds_{mode}.csv"), index=False)
        pv = clf.predict_proba(Z["val"][0])
        pd.DataFrame({"image_id": Z["val"][2], "label": Z["val"][1], **{f"p_{c}": pv[:, i] for i, c in enumerate(CLASSES)}, "pred": pv.argmax(1)}).to_csv(
            os.path.join(a.out, f"val_preds_{mode}.csv"), index=False)
        r = {"C": C, "val_macro_f1": float(f1v), "test_macro_f1": float(f1_score(df.label, df.pred, average="macro")),
             "test_accuracy": float((df.label == df.pred).mean())}
        if ext is not None:
            meta, eimg, emask = ext
            pe = clf.predict_proba((encode(enc, eimg, emask, dev, mode) - mu) / sd)
            y = meta.covid.to_numpy()
            r.update(ext_auc=float(roc_auc_score(y, pe[:, 0])), ext_sens=float((pe.argmax(1)[y == 1] == 0).mean()),
                     ext_spec=float((pe.argmax(1)[y == 0] != 0).mean()))
            ep = meta[["image_id", "covid", "severity"]].copy()
            for i, c in enumerate(CLASSES):
                ep[f"p_{c}"] = pe[:, i]
            ep.to_csv(os.path.join(a.out, f"covidgr_preds_{mode}.csv"), index=False)
        res[mode] = r
        print(mode, r, flush=True)
    save_json(res, os.path.join(a.out, "probe_metrics.json"))


if __name__ == "__main__":
    main()
