"""E4: quantitative Grad-CAM evaluation against ground-truth masks (test split).

For every test image (target = the true class):
  lung_energy   share of the heat map inside the ground-truth lung mask
  lung_area     share of the image covered by the lungs (what a uniform map would score)
For COVID-19 test images that have a non-empty ground-truth infection mask:
  inf_energy    share of the heat map inside the infection mask
  pointing_hit  1 if the hottest pixel lies inside the infection mask
  inf_iou       IoU between (heat map >= 0.5) and the infection mask
  inf_pixel_auc AUROC of the heat map as a pixel-level detector of infection
Ground-truth masks are used here (never the predicted ones), so the score is independent of
the U-Net. Images are drawn for the figure at random with a fixed seed, not hand-picked.

Usage:
  python -m sgcxr.gradcam_eval --cache runs/cache --run runs/cls/effb0_none_s0
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from .classifier import GuidedClassifier, uncrop
from .common import CLASSES, get_device, load_json, save_json
from .data import CachedCXR, apply_input_mode, prepare_batch
from .metrics import mean_ci


def gradcam(model, x, m, target):
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        logits = model(x, m, keep_feat=True)
        logits.gather(1, target[:, None]).sum().backward()
    f, gr = model.feat.detach(), model.feat.grad.detach()
    cam = F.relu((gr.mean((2, 3), keepdim=True) * f).sum(1, keepdim=True))
    side = model.input_size or x.shape[-1]
    cam = F.interpolate(cam, size=(side, side), mode="bilinear", align_corners=False)
    if model.last_theta is not None:
        if side != x.shape[-1]:
            cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = uncrop(cam, model.last_theta, x.shape[-2:])
    elif side != x.shape[-1]:
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam[:, 0]
    mn = cam.flatten(1).min(1)[0][:, None, None]
    mx = cam.flatten(1).max(1)[0][:, None, None]
    return ((cam - mn) / (mx - mn + 1e-8)).cpu().numpy(), logits.detach().float().softmax(1).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max_images", type=int, default=0, help="debug only")
    a = ap.parse_args()
    out_json = os.path.join(a.run, "gradcam_metrics.json")
    if os.path.exists(out_json):
        print("Already done:", out_json)
        return
    dev = get_device()
    ck = torch.load(os.path.join(a.run, "best.pt"), map_location=dev)
    args = ck["args"]
    model = GuidedClassifier(args["backbone"], args["guidance"], len(CLASSES), pretrained=False).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    rows = None if not a.max_images else list(range(a.max_images))
    ds = CachedCXR(a.cache, "test", args["mask_source"], with_infection=True, rows=rows)
    gt_lung = np.load(os.path.join(a.cache, "lung_gt_u8.npy"), mmap_mode="r")
    dl = DataLoader(ds, a.bs, num_workers=2)
    recs, keep_maps = [], {}
    rng = np.random.default_rng(0)
    covid_inf = ds.m.index[(ds.m.label == 0) & ds.m.infection_nonempty].to_numpy()
    show = set(rng.choice(covid_inf, size=min(8, len(covid_inf)), replace=False).tolist()) if len(covid_inf) else set()
    for b in dl:
        x, m, y, inf = prepare_batch(b, dev, train=False)
        x = apply_input_mode(x, m, args["input_mode"])
        cam, prob = gradcam(model, x, m, y)
        inf = inf[:, 0].cpu().numpy()
        for j, k in enumerate(b["k"].numpy()):
            i = ds.idx[k]
            lung = np.asarray(gt_lung[i]).astype(bool)
            c = cam[j]
            tot = c.sum() + 1e-8
            r = {"image_id": ds.m.image_id[k], "label": int(ds.labels[k]), "pred": int(prob[j].argmax()),
                 "lung_energy": float(c[lung].sum() / tot), "lung_area": float(lung.mean())}
            im = inf[j].astype(bool)
            if r["label"] == 0 and im.any():
                pk = np.unravel_index(c.argmax(), c.shape)
                th = c >= 0.5
                r.update(inf_energy=float(c[im].sum() / tot), inf_area=float(im.mean()),
                         pointing_hit=float(im[pk]),
                         inf_iou=float((th & im).sum() / max((th | im).sum(), 1)),
                         inf_pixel_auc=float(roc_auc_score(im.ravel(), c.ravel())) if not im.all() else np.nan)
            recs.append(r)
            if k in show:
                keep_maps[k] = (np.asarray(ds.img[i]), c, im, lung)
    df = pd.DataFrame(recs)
    df.to_csv(os.path.join(a.run, "gradcam_per_image.csv"), index=False)
    inf_df = df.dropna(subset=["inf_energy"]) if "inf_energy" in df else df.iloc[:0]
    summ = {"target": "true class", "n_test": int(len(df)),
            "lung_energy": mean_ci(df.lung_energy),
            "lung_area_uniform_baseline": mean_ci(df.lung_area),
            "lung_energy_by_class": {CLASSES[c]: mean_ci(g.lung_energy) for c, g in df.groupby("label")},
            "n_covid_with_infection_mask": int(len(inf_df))}
    if len(inf_df):
        for col in ["inf_energy", "inf_area", "pointing_hit", "inf_iou", "inf_pixel_auc"]:
            summ[col] = mean_ci(inf_df[col].dropna())
        corr = inf_df[inf_df.pred == inf_df.label]
        summ["correctly_classified_subset"] = {"n": int(len(corr)),
                                               "pointing_hit": mean_ci(corr.pointing_hit) if len(corr) > 1 else None,
                                               "inf_energy": mean_ci(corr.inf_energy) if len(corr) > 1 else None}
    save_json(summ, out_json)
    plot(keep_maps, os.path.join(a.run, "gradcam_examples.png"), title=os.path.basename(a.run.rstrip("/")))
    print({k: v for k, v in summ.items() if k in ("lung_energy", "lung_area_uniform_baseline", "pointing_hit")})


def plot(maps, png, title=""):
    if not maps:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, len(maps), figsize=(2 * len(maps), 4.2))
    ax = np.atleast_2d(ax).reshape(2, -1)
    for c, (img, cam, inf, lung) in enumerate(maps.values()):
        ax[0, c].imshow(img, cmap="gray")
        ax[0, c].contour(inf, levels=[0.5], colors="yellow", linewidths=0.6)
        ax[0, c].contour(lung, levels=[0.5], colors="cyan", linewidths=0.4)
        ax[1, c].imshow(img, cmap="gray")
        ax[1, c].imshow(cam, cmap="jet", alpha=0.45)
        ax[1, c].contour(inf, levels=[0.5], colors="white", linewidths=0.6)
        for r in range(2):
            ax[r, c].axis("off")
    fig.suptitle(f"{title}: GT lung (cyan), GT infection (yellow/white), Grad-CAM", fontsize=7)
    fig.tight_layout()
    fig.savefig(png, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
