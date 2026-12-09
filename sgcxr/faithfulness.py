"""Faithfulness of Grad-CAM maps: deletion and insertion curves (test split).

Why: a heat map can sit inside the lungs simply because the architecture forces it there
(cropping, mask re-weighting). A faithful map is one whose top-ranked pixels actually drive
the prediction. We therefore perturb the image in the order the map gives and watch the
probability of the true class:
  deletion  - replace the top-k% pixels with a blurred copy; a faster drop (lower AUC) = more faithful
  insertion - start from the blurred image and restore the top-k% pixels; a faster rise (higher AUC) = more faithful
Each run's maps are compared with three reference orderings on the same images:
  random - pixels in random order (fixed seed)
  lung   - ground-truth lung pixels first (random order inside), then the rest: tests whether
           the map adds anything beyond "look at the lungs"
  cam_pre (attention runs only) - Grad-CAM taken on the backbone features BEFORE the mask
           re-weighting, so the mask cannot shape it directly
The lung mask given to guided models is kept fixed (predicted from the original image).

Usage:
  python -m sgcxr.faithfulness --cache runs/cache --run runs/cls/effb0_none_full_s0
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .classifier import GuidedClassifier, uncrop
from .common import CLASSES, get_device, save_json
from .data import CachedCXR, apply_input_mode, prepare_batch
from .metrics import mean_ci

FRACS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]


def cam_from(model, feat, grad, x):
    cam = F.relu((grad.mean((2, 3), keepdim=True) * feat).sum(1, keepdim=True))
    side = model.input_size or x.shape[-1]
    cam = F.interpolate(cam, size=(side, side), mode="bilinear", align_corners=False)
    if side != x.shape[-1]:
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    if model.last_theta is not None:
        cam = uncrop(cam, model.last_theta, x.shape[-2:])
    cam = cam[:, 0]
    mn = cam.flatten(1).min(1)[0][:, None, None]
    mx = cam.flatten(1).max(1)[0][:, None, None]
    return (cam - mn) / (mx - mn + 1e-8)


def gradcams(model, x, m, y):
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        logits = model(x, m, keep_feat=True)
        logits.gather(1, y[:, None]).sum().backward()
    post = cam_from(model, model.feat.detach(), model.feat.grad.detach(), x)
    pre = None
    if model.guidance == "attention":
        pre = cam_from(model, model.feat_pre.detach(), model.feat_pre.grad.detach(), x)
    return post.detach(), (pre.detach() if pre is not None else None)


@torch.no_grad()
def curves(model, x, m, y, maps, base, amp, perturb_mask=False):
    """maps (B,H,W). Returns deletion and insertion probabilities of the true class, (B, len(FRACS))."""
    b, _, h, w = x.shape
    order = maps.reshape(b, -1).argsort(1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(h * w, device=x.device).expand(b, -1))
    rank = rank.view(b, 1, h, w)
    dele, ins = [], []
    for f in FRACS:
        sel = (rank < int(round(f * h * w))).float()
        for mode, out in (("del", dele), ("ins", ins)):
            xi = x * (1 - sel) + base * sel if mode == "del" else base * (1 - sel) + x * sel
            mi = m
            if perturb_mask:          # the mask input loses the same pixels as the image (channel model)
                mi = m * (1 - sel) if mode == "del" else m * sel
            with torch.autocast(x.device.type, enabled=amp):
                p = F.softmax(model(xi, mi).float(), 1).gather(1, y[:, None])[:, 0]
            out.append(p)
    return torch.stack(dele, 1).cpu().numpy(), torch.stack(ins, 1).cpu().numpy()


def auc(p):
    return np.trapezoid(p, FRACS, axis=1) if hasattr(np, "trapezoid") else np.trapz(p, FRACS, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max_images", type=int, default=0, help="debug only")
    ap.add_argument("--baseline", default="blur", choices=["blur", "mean"])
    ap.add_argument("--perturb_mask", action="store_true")
    a = ap.parse_args()
    suffix = ("" if a.baseline == "blur" else "_" + a.baseline) + ("_pmask" if a.perturb_mask else "")
    out_json = os.path.join(a.run, f"faithfulness{suffix}.json")
    if os.path.exists(out_json):
        print("Already done:", out_json)
        return
    import torchvision.transforms.functional as TF
    dev = get_device()
    amp = dev.type == "cuda"
    ck = torch.load(os.path.join(a.run, "best.pt"), map_location=dev)
    args = ck["args"]
    model = GuidedClassifier(args["backbone"], args["guidance"], len(CLASSES), pretrained=False).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    rows = None if not a.max_images else list(range(a.max_images))
    ds = CachedCXR(a.cache, "test", args["mask_source"], rows=rows)
    gt_lung = np.load(os.path.join(a.cache, "lung_gt_u8.npy"), mmap_mode="r")
    dl = DataLoader(ds, a.bs, num_workers=2)
    gen = torch.Generator(device="cpu").manual_seed(0)
    res = {k: {"del": [], "ins": []} for k in ["cam", "cam_pre", "random", "lung"]}
    pre_energy = []
    for b in dl:
        x, m, y, _ = prepare_batch(b, dev, train=False)
        x = apply_input_mode(x, m, args["input_mode"])
        if a.baseline == "blur":
            base = TF.gaussian_blur(x, kernel_size=31, sigma=10.0)
        else:                                     # per-image mean intensity
            base = x.mean((2, 3), keepdim=True).expand_as(x)
        cam, cam_pre = gradcams(model, x, m, y)
        lung = torch.from_numpy(np.stack([np.asarray(gt_lung[ds.idx[k]]) for k in b["k"].numpy()])).to(dev).float()
        rnd = torch.rand(x.shape[0], *x.shape[-2:], generator=gen).to(dev)
        maps = {"cam": cam, "random": rnd, "lung": lung + 0.5 * rnd}
        if cam_pre is not None:
            maps["cam_pre"] = cam_pre
            pre_energy += ((cam_pre * lung).flatten(1).sum(1) / (cam_pre.flatten(1).sum(1) + 1e-8)).cpu().tolist()
        for k, mp in maps.items():
            d, i = curves(model, x, m, y, mp, base, amp, a.perturb_mask)
            res[k]["del"].append(d)
            res[k]["ins"].append(i)
    summ = {"fracs": FRACS, "n_test": len(ds), "target": "true class probability",
            "perturbation": ("Gaussian blur (kernel 31, sigma 10)" if a.baseline == "blur" else "per-image mean value")
                            + ("; mask input perturbed with the image" if a.perturb_mask else "; lung mask input kept fixed")}
    per = pd.DataFrame({"image_id": ds.m.image_id, "label": ds.labels})
    for k, v in res.items():
        if not v["del"]:
            continue
        d, i = np.concatenate(v["del"]), np.concatenate(v["ins"])
        per[f"{k}_del_auc"], per[f"{k}_ins_auc"] = auc(d), auc(i)
        summ[k] = {"deletion_auc": mean_ci(auc(d)), "insertion_auc": mean_ci(auc(i)),
                   "deletion_curve": d.mean(0).tolist(), "insertion_curve": i.mean(0).tolist()}
    if pre_energy:
        summ["cam_pre_lung_energy"] = mean_ci(pre_energy)
    per.to_csv(os.path.join(a.run, f"faithfulness{suffix}_per_image.csv"), index=False)
    save_json(summ, out_json)
    print({k: (round(summ[k]["deletion_auc"]["mean"], 4), round(summ[k]["insertion_auc"]["mean"], 4))
           for k in res if k in summ})


if __name__ == "__main__":
    main()
