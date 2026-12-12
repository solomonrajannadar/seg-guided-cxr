"""Third-round inference-only analyses (no training).

  border_ref   Crop-specific border-energy reference: for each test image, a map that is uniform inside the crop box
               (ground-truth lung bounding box + 5 %, as box_mask) and zero outside; its share in the outer 10 % frame.
  ig           Integrated Gradients with non-black baselines ('mean': the image's mean value; 'blur': Gaussian blur,
               sigma 10, the same blurred copy as the faithfulness baseline) on the same stratified 600-image subset
               and seed-0 models as the black-baseline run; lung energy, border energy, deletion/insertion AUC.
  source       Source probe: frozen RAD-DINO features of COVID-QU-Ex training images labelled by source collection
               (BIMCV, NIH ChestX-ray14, Kermany) -> logistic regression (C chosen on a validation sample);
               then the share of COVIDGR positives and negatives assigned to each source.

Usage:
  python -m sgcxr.review3 border_ref --cache C --out O
  python -m sgcxr.review3 ig --cache C --run RUN --baseline mean --out O
  python -m sgcxr.review3 source --cache C --labels source_labels.csv --covidgr_dir D --out O
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .classifier import GuidedClassifier, box_mask
from .common import CLASSES, get_device, save_json
from .data import CachedCXR, apply_input_mode, prepare_batch
from .explain_extra import frame_mask
from .faithfulness import auc, curves, gradcams


def border_ref(a):
    m = pd.read_csv(os.path.join(a.cache, "cache_manifest.csv"))
    te = m[m.split == "test"]
    gt = np.load(os.path.join(a.cache, "lung_gt_u8.npy"), mmap_mode="r")
    fm = None; vals = []
    for s in range(0, len(te), 256):
        idx = te.idx.to_numpy()[s:s + 256]
        mk = torch.from_numpy(np.stack([np.asarray(gt[i]) for i in idx])).float().unsqueeze(1)
        bx = box_mask(mk)[:, 0]
        if fm is None:
            fm = frame_mask(*bx.shape[-2:])
        vals.append(((bx * fm).flatten(1).sum(1) / bx.flatten(1).sum(1).clamp(min=1)).numpy())
    v = np.concatenate(vals)
    out = {"n": int(len(v)), "crop_box_border_reference_mean": float(v.mean()), "sd": float(v.std()),
           "uniform_image_border_reference": float(fm.mean()),
           "definition": "map uniform inside GT lung box (+5 %), zero outside; share in outer 10 % frame"}
    os.makedirs(a.out, exist_ok=True); save_json(out, os.path.join(a.out, "border_reference_crop.json")); print(out)


def ig_attr(model, x, m, y, base, steps, input_mode):
    total = torch.zeros_like(x)
    for k in range(1, steps + 1):
        xi = (base + (k / steps) * (x - base)).detach().requires_grad_(True)
        with torch.enable_grad():
            lo = model(apply_input_mode(xi, m, input_mode), m)
            g, = torch.autograd.grad(lo.gather(1, y[:, None]).sum(), xi)
        total += g
    att = ((x - base) * total / steps)[:, 0].abs()
    att = F.avg_pool2d(att[:, None], 9, stride=1, padding=4)[:, 0]
    mn = att.flatten(1).min(1)[0][:, None, None]; mx = att.flatten(1).max(1)[0][:, None, None]
    return (att - mn) / (mx - mn + 1e-8)


def ig(a):
    import torchvision.transforms.functional as TF
    dev = get_device(); amp = dev.type == "cuda"
    ck = torch.load(os.path.join(a.run, "best.pt"), map_location=dev); args = ck["args"]
    model = GuidedClassifier(args["backbone"], args["guidance"], len(CLASSES), pretrained=False).to(dev)
    model.load_state_dict(ck["model"]); model.eval()
    ds = CachedCXR(a.cache, "test", args.get("mask_source", "pred"))
    gt_lung = np.load(os.path.join(a.cache, "lung_gt_u8.npy"), mmap_mode="r")
    rng = np.random.default_rng(0)                       # identical subset to explain_extra.py
    sub = np.concatenate([rng.choice(np.where(ds.labels == c)[0], min(a.n_per_class, (ds.labels == c).sum()), replace=False)
                          for c in range(len(CLASSES))])
    dss = CachedCXR(a.cache, "test", args.get("mask_source", "pred"), rows=sorted(sub.tolist()))
    rows, recs = [], {"del": [], "ins": []}; fm = None
    for b in DataLoader(dss, a.bs, num_workers=2):
        x, m, y, _ = prepare_batch(b, dev, train=False)
        xm = apply_input_mode(x, m, args.get("input_mode", "full"))
        blur = TF.gaussian_blur(x, kernel_size=31, sigma=10.0)
        base = x.mean((2, 3), keepdim=True).expand_as(x) if a.baseline == "mean" else blur
        att = ig_attr(model, x, m, y, base, a.steps, args.get("input_mode", "full"))
        if fm is None:
            fm = frame_mask(*att.shape[-2:], device=dev)
        d, i = curves(model, xm, m, y, att, TF.gaussian_blur(xm, kernel_size=31, sigma=10.0), amp)
        recs["del"].append(d); recs["ins"].append(i)
        lung = torch.from_numpy(np.stack([np.asarray(gt_lung[dss.idx[k]]) for k in b["k"].numpy()])).to(dev).float()
        t = att.flatten(1).sum(1) + 1e-8
        for j, k in enumerate(b["k"].numpy()):
            rows.append({"image_id": dss.m.image_id[k], "label": int(dss.labels[k]),
                         "ig_lung_energy": float((att[j] * lung[j]).sum() / t[j]),
                         "ig_border_energy": float((att[j] * fm).sum() / t[j])})
    df = pd.DataFrame(rows)
    df["ig_del_auc"] = auc(np.concatenate(recs["del"])); df["ig_ins_auc"] = auc(np.concatenate(recs["ins"]))
    os.makedirs(a.out, exist_ok=True)
    name = f"{os.path.basename(a.run.rstrip('/'))}_ig_{a.baseline}.csv"
    df.to_csv(os.path.join(a.out, name), index=False)
    print(name, df[["ig_lung_energy", "ig_border_energy", "ig_del_auc", "ig_ins_auc"]].mean().round(4).to_dict(), flush=True)


def source(a):
    from sklearn.linear_model import LogisticRegression
    from transformers import AutoModel
    from .external_eval import fetch, load_all
    from .probe import encode
    dev = get_device()
    enc = AutoModel.from_pretrained("microsoft/rad-dino").to(dev).eval()
    man = pd.read_csv(os.path.join(a.cache, "cache_manifest.csv")).set_index("image_id")
    img = np.load(os.path.join(a.cache, "images_u8.npy"), mmap_mode="r")
    lab = pd.read_csv(a.labels)                           # image_id, split, source (sampled rows)
    lab["idx"] = man.loc[lab.image_id, "idx"].to_numpy()
    feats = {}
    for sp in ["train", "val"]:
        L = lab[lab.split == sp].reset_index(drop=True)
        X = encode(enc, np.stack([np.asarray(img[i]) for i in L.idx]), np.ones((len(L), 256, 256), np.uint8), dev, "full", bs=16)
        feats[sp] = (X, L); print(sp, X.shape, flush=True)
    mu, sd = feats["train"][0].mean(0), feats["train"][0].std(0) + 1e-6
    Z = {k: ((v[0] - mu) / sd, v[1]) for k, v in feats.items()}
    best = None
    for C in [0.001, 0.01, 0.1, 1.0]:
        clf = LogisticRegression(C=C, max_iter=3000).fit(Z["train"][0], Z["train"][1].source)
        acc = float((clf.predict(Z["val"][0]) == Z["val"][1].source).mean())
        if best is None or acc > best[0]:
            best = (acc, C, clf)
    acc, C, clf = best
    meta, _ = fetch(a.covidgr_dir)
    gimg, _ = load_all(meta.path.tolist(), 4)
    Xg = (encode(enc, gimg, np.ones((len(gimg), 256, 256), np.uint8), dev, "full", bs=16) - mu) / sd
    pg = clf.predict_proba(Xg)
    out = pd.DataFrame(pg, columns=[f"p_{c}" for c in clf.classes_]); out["pred_source"] = clf.classes_[pg.argmax(1)]
    out["covid"] = meta.covid.to_numpy()
    res = {"C": float(C), "val_accuracy": acc, "val_n": int(len(Z["val"][1])), "train_n_by_source": {str(k): int(v) for k, v in feats["train"][1].source.value_counts().items()},
           "val_confusion": {str(r): {str(c): int(v) for c, v in row.items()} for r, row in pd.crosstab(Z["val"][1].source, clf.predict(Z["val"][0])).iterrows()},
           "covidgr_share_by_class": {str(k): {str(c): float(x) for c, x in v.pred_source.value_counts(normalize=True).items()} for k, v in out.groupby("covid")},
           "covidgr_mean_prob_by_class": {str(k): {c: float(x) for c, x in v[[c for c in out.columns if c.startswith("p_")]].mean().items()} for k, v in out.groupby("covid")},
           "covidgr_n_by_class": {str(k): int(v) for k, v in out.covid.value_counts().items()}}
    os.makedirs(a.out, exist_ok=True); save_json(res, os.path.join(a.out, "source_probe.json")); print(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["border_ref", "ig", "source"])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--baseline", default="mean", choices=["mean", "blur"])
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--n_per_class", type=int, default=200)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--labels", default="")
    ap.add_argument("--covidgr_dir", default="/tmp/covidgr")
    a = ap.parse_args()
    {"border_ref": border_ref, "ig": ig, "source": source}[a.task](a)


if __name__ == "__main__":
    main()
