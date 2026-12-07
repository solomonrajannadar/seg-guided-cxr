"""External test on COVIDGR-1.0 (Hospital Universitario Clinico San Cecilio, Granada, Spain).

COVIDGR-1.0: 426 RT-PCR-positive and 426 negative PA chest X-rays from one hospital
(Tabik et al., IEEE JBHI 24(12):3595-3605, 2020, doi:10.1109/JBHI.2020.3037127).
None of the COVID-QU-Ex sources (BIMCV, RSNA, Kermany, SIRM/GitHub/Kaggle/Twitter, ...) come
from this hospital, and a near-duplicate check against all COVID-QU-Ex images is run here.

The task differs from training: COVIDGR has two labels (COVID-19 positive / negative), so the
3-class models are scored as COVID-19 versus rest, using P(COVID-19) for AUC and the
arg-max class for sensitivity/specificity. Nothing is tuned on COVIDGR: no retraining,
no threshold choice, no model choice. Every trained checkpoint is scored once.

Outputs in --out:
  external_runs.csv          one row per checkpoint (AUC, sens, spec, 95% CIs, internal reference)
  external_by_config.csv     mean +- SD over seeds per configuration
  external_paired.csv        guided vs unguided EfficientNet-B0 (seed-averaged AUC difference, paired bootstrap)
  external_severity.csv      sensitivity by RALE severity grade for every configuration
  external_gradcam.csv       Grad-CAM lung energy with U-Net masks (no ground-truth masks exist)
  external_masks.json        U-Net mask area check on COVIDGR
  external_dedup.json        near-duplicate check against COVID-QU-Ex
  preds/<run>.csv            per-image probabilities
  fig/                       random mask examples, closest duplicate candidates
  RESULTS_EXTERNAL.md

Usage (Kaggle):
  python -m sgcxr.external_eval --runs /kaggle/input/<v2-output>/runs \
      --out /kaggle/working/runs/external_covidgr --data_dir /tmp/covidgr
"""
import argparse
import glob
import hashlib
import os
import urllib.request
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score

from .classifier import GuidedClassifier
from .common import CLASSES, get_device, load_json, save_json
from .data import apply_input_mode, prepare_batch
from .dedup import nearest_in, phash
from .unet import UNet, postprocess

URL = "https://github.com/ari-dasci/OD-covidgr/releases/download/1.0/COVIDGR_1.0.zip"
SEV_URL = "https://github.com/ari-dasci/OD-covidgr/releases/download/1.0/severity.csv"
ZIP_MD5 = "c357eb86e0e8763f84e10e986586bcfa"      # file downloaded on 2026-12-04
SIZE = 256
COVID = CLASSES.index("COVID-19")
SEV_ORDER = ["NORMAL-PCR+", "MILD", "MODERATE", "SEVERE"]


# ---------------------------------------------------------------- data
def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def fetch(data_dir, zip_path=""):
    os.makedirs(data_dir, exist_ok=True)
    zp = zip_path or os.path.join(data_dir, "COVIDGR_1.0.zip")
    if not os.path.exists(zp):
        print("Downloading", URL, flush=True)
        urllib.request.urlretrieve(URL, zp)
    got = md5_file(zp)
    print("zip md5", got, "(expected", ZIP_MD5 + ")")
    sev = os.path.join(data_dir, "severity.csv")
    if not os.path.exists(sev):
        urllib.request.urlretrieve(SEV_URL, sev)
    img_dir = os.path.join(data_dir, "images")
    if not os.path.isdir(img_dir):
        with zipfile.ZipFile(zp) as z:
            for n in z.namelist():           # extract only P/*.jpg and N/*.jpg (no path tricks)
                parts = n.split("/")
                if len(parts) == 2 and parts[0] in ("P", "N") and parts[1].lower().endswith(".jpg") \
                        and ".." not in n and not n.startswith("/"):
                    os.makedirs(os.path.join(img_dir, parts[0]), exist_ok=True)
                    with open(os.path.join(img_dir, parts[0], parts[1]), "wb") as f:
                        f.write(z.read(n))
    rows = []
    for lab, folder in [(1, "P"), (0, "N")]:
        for p in sorted(glob.glob(os.path.join(img_dir, folder, "*.jpg"))):
            rows.append({"image_id": os.path.splitext(os.path.basename(p))[0], "path": p, "covid": lab})
    m = pd.DataFrame(rows)
    s = pd.read_csv(sev).rename(columns={"Name": "image_id", "Severity": "severity"})
    m = m.merge(s, on="image_id", how="left")
    m.loc[m.covid == 0, "severity"] = "NEGATIVE"
    return m, got


def load_u8(path):
    im = Image.open(path)
    size = im.size
    im = im.convert("L")
    if im.size != (SIZE, SIZE):
        im = im.resize((SIZE, SIZE), Image.BILINEAR)          # same as sgcxr.cache
    return np.asarray(im, dtype=np.uint8), size


def load_all(paths, workers):
    with Pool(workers) as p:
        out = p.map(load_u8, paths, chunksize=32)
    return np.stack([o[0] for o in out]), [o[1] for o in out]


def _hash_path(p):
    return int(phash(load_u8(p)[0]))


# ---------------------------------------------------------------- duplicate check
def dedup_vs_qu(ext_img, qu_manifest, workers, fig_dir, threshold=4, corr_min=0.97):
    q = pd.read_csv(qu_manifest)
    paths = q.image_path.tolist()
    missing = sum(not os.path.exists(p) for p in paths[:50])
    if missing:
        return {"skipped": f"COVID-QU-Ex image paths not found ({missing}/50 checked missing)"}
    print(f"Hashing {len(paths)} COVID-QU-Ex images ...", flush=True)
    with Pool(workers) as p:
        ref = np.array(p.map(_hash_path, paths, chunksize=128), dtype=np.uint64)
    eh = np.array([phash(a) for a in ext_img], dtype=np.uint64)
    d, j = nearest_in(eh, ref)

    def thumb(a):
        t = np.asarray(Image.fromarray(a).resize((64, 64), Image.BILINEAR), dtype=np.float64).ravel()
        return (t - t.mean()) / (t.std() + 1e-8)

    corr = np.full(len(d), np.nan)
    for i in np.where(d <= 10)[0]:
        corr[i] = float((thumb(ext_img[i]) * thumb(load_u8(paths[j[i]])[0])).mean())
    flag = (d <= threshold) & (np.nan_to_num(corr) >= corr_min)
    rep = {"method": "64-bit pHash, nearest COVID-QU-Ex image (all splits); 64x64 thumbnail correlation for Hamming <= 10",
           "n_external": int(len(d)), "n_reference": int(len(ref)),
           "external_with_nearest_at_distance_le": {str(t): int((d <= t).sum()) for t in [0, 2, 4, 6, 8, 10]},
           "flag_rule": f"Hamming <= {threshold} AND thumbnail correlation >= {corr_min}",
           "flagged": int(flag.sum()),
           "hamming_min": int(d.min()), "hamming_median": float(np.median(d))}
    order = np.argsort(d)[:12]
    _pairs_png([(ext_img[i], load_u8(paths[j[i]])[0], int(d[i]), corr[i]) for i in order],
               os.path.join(fig_dir, "closest_qu_pairs.png"))
    return rep, flag, d


def _pairs_png(pairs, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, len(pairs), figsize=(1.6 * len(pairs), 3.6))
    for c, (a, b, d, r) in enumerate(pairs):
        ax[0, c].imshow(a, cmap="gray"); ax[0, c].set_title(f"COVIDGR\nham {d} r {r:.2f}", fontsize=6)
        ax[1, c].imshow(b, cmap="gray"); ax[1, c].set_title("nearest QU-Ex", fontsize=6)
        ax[0, c].axis("off"); ax[1, c].axis("off")
    fig.tight_layout(); fig.savefig(png, dpi=130); plt.close(fig)


# ---------------------------------------------------------------- masks
def predict_masks(img, seg_dir, dev, bs):
    ck = torch.load(os.path.join(seg_dir, "best.pt"), map_location=dev)
    model = UNet(1, 1, ck["args"]["base"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    out = np.zeros_like(img)
    with torch.no_grad():
        for s in range(0, len(img), bs):
            x = torch.from_numpy(img[s:s + bs]).to(dev).float().unsqueeze(1) / 255.0
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                p = torch.sigmoid(model(x)).float()[:, 0].cpu().numpy() > 0.5
            for k, pm in enumerate(p):
                out[s + k] = postprocess(pm)
    return out


def mask_figure(img, mask, meta, png, k=16, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = meta.sample(min(k, len(meta)), random_state=seed)        # random, not hand-picked
    fig, ax = plt.subplots(2, 8, figsize=(13, 3.6))
    for a, r in zip(ax.ravel(), rows.itertuples()):
        a.imshow(img[r.Index], cmap="gray")
        a.contour(mask[r.Index], levels=[0.5], colors=["red"], linewidths=0.6)
        a.set_title(f"{'COVID+' if r.covid else 'neg'} area {r.pred_area:.2f}", fontsize=6); a.axis("off")
    fig.tight_layout(); fig.savefig(png, dpi=140); plt.close(fig)


# ---------------------------------------------------------------- scoring
def safe_auc(y, s):
    return float(roc_auc_score(y, s)) if len(y) and len(set(y.tolist())) == 2 else float("nan")


def binary_metrics(y, p_covid, pred3):
    yp = (pred3 == COVID).astype(int)
    tp = int(((yp == 1) & (y == 1)).sum()); fn = int(((yp == 0) & (y == 1)).sum())
    tn = int(((yp == 0) & (y == 0)).sum()); fp = int(((yp == 1) & (y == 0)).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    return {"auc": safe_auc(y, p_covid),
            "sens": sens, "spec": spec, "bal_acc": (sens + spec) / 2,
            "acc": (tp + tn) / len(y), "tp": tp, "fn": fn, "tn": tn, "fp": fp}


def boot_ci(y, p_covid, pred3, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = {"auc": [], "sens": [], "spec": [], "bal_acc": []}
    for _ in range(n_boot):                       # stratified resampling keeps both classes
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        b = binary_metrics(y[i], p_covid[i], pred3[i])
        for k in vals:
            vals[k].append(b[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in vals.items()}


def infer(model, img, mask, dev, bs, input_mode):
    probs = []
    with torch.no_grad():
        for s in range(0, len(img), bs):
            b = {"image": torch.from_numpy(img[s:s + bs]), "mask": torch.from_numpy(mask[s:s + bs]),
                 "label": torch.zeros(len(img[s:s + bs]), dtype=torch.long)}
            x, m, _, _ = prepare_batch(b, dev, train=False)
            x = apply_input_mode(x, m, input_mode)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                lo = model(x, m)
            probs.append(F.softmax(lo.float(), 1).cpu().numpy())
    return np.concatenate(probs)


def cam_lung_energy(model, img, mask, dev, bs, input_mode, target):
    from .gradcam_eval import gradcam
    model.eval()
    e = []
    for s in range(0, len(img), bs):
        b = {"image": torch.from_numpy(img[s:s + bs]), "mask": torch.from_numpy(mask[s:s + bs]),
             "label": torch.zeros(len(img[s:s + bs]), dtype=torch.long)}
        x, m, _, _ = prepare_batch(b, dev, train=False)
        x = apply_input_mode(x, m, input_mode)
        cam, _ = gradcam(model, x, m, torch.as_tensor(target[s:s + bs], device=dev))
        mm = mask[s:s + bs].astype(np.float64)
        e.append((cam * mm).reshape(len(cam), -1).sum(1) / (cam.reshape(len(cam), -1).sum(1) + 1e-8))
    return np.concatenate(e)


def internal_reference(run_dir):
    p = os.path.join(run_dir, "test_preds.csv")
    if not os.path.exists(p):
        return {}
    t = pd.read_csv(p)
    y = (t.label.to_numpy() == COVID).astype(int)
    b = binary_metrics(y, t[f"p_{CLASSES[COVID]}"].to_numpy(), t.pred.to_numpy())
    return {f"int_{k}": b[k] for k in ["auc", "sens", "spec", "bal_acc"]}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="folder holding cls/ and seg_unet/ from training")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data_dir", default="/tmp/covidgr")
    ap.add_argument("--zip", default="")
    ap.add_argument("--qu_manifest", default="", help="default: <runs>/data/cache_manifest.csv")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 2))
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--max_images", type=int, default=0, help="debug only")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "preds"), exist_ok=True)
    fig_dir = os.path.join(a.out, "fig"); os.makedirs(fig_dir, exist_ok=True)
    dev = get_device()

    meta, zmd5 = fetch(a.data_dir, a.zip)
    if a.max_images:
        meta = pd.concat([meta[meta.covid == 1].head(a.max_images // 2),
                          meta[meta.covid == 0].head(a.max_images // 2)]).reset_index(drop=True)
    img, sizes = load_all(meta.path.tolist(), a.workers)
    meta["orig_w"] = [s[0] for s in sizes]; meta["orig_h"] = [s[1] for s in sizes]
    print(f"COVIDGR: {len(meta)} images ({int(meta.covid.sum())} positive)", flush=True)
    data_info = {"source": URL, "zip_md5": zmd5, "zip_md5_expected": ZIP_MD5, "zip_md5_match": zmd5 == ZIP_MD5,
                 "n": int(len(meta)), "n_positive": int(meta.covid.sum()), "n_negative": int((meta.covid == 0).sum()),
                 "severity_counts": meta.severity.value_counts().to_dict(),
                 "positives_without_severity": int(meta[(meta.covid == 1) & meta.severity.isna()].shape[0]),
                 "orig_size_median": [float(meta.orig_w.median()), float(meta.orig_h.median())],
                 "preprocessing": "grayscale, bilinear resize to 256x256 (as COVID-QU-Ex cache); no other change"}
    save_json(data_info, os.path.join(a.out, "external_data.json"))

    # 1. near duplicates against COVID-QU-Ex
    qm = a.qu_manifest or os.path.join(a.runs, "data", "cache_manifest.csv")
    flag = np.zeros(len(meta), bool)
    if os.path.exists(qm):
        r = dedup_vs_qu(img, qm, a.workers, fig_dir)
        if isinstance(r, tuple):
            rep, flag, ham = r
            meta["nearest_qu_hamming"] = ham
        else:
            rep = r
    else:
        rep = {"skipped": f"{qm} not found"}
    meta["near_dup_of_qu"] = flag
    save_json(rep, os.path.join(a.out, "external_dedup.json"))
    print("dedup:", rep, flush=True)

    # 2. U-Net lung masks (no ground truth on COVIDGR, so only an area check)
    mask = predict_masks(img, os.path.join(a.runs, "seg_unet"), dev, a.bs)
    meta["pred_area"] = mask.reshape(len(mask), -1).mean(1)
    mi = {"n": int(len(meta)), "area_mean": float(meta.pred_area.mean()),
          "area_p1_p50_p99": [float(x) for x in np.percentile(meta.pred_area, [1, 50, 99])]}
    if os.path.exists(qm):
        q = pd.read_csv(qm)
        lo, hi = np.percentile(q.lung_area[q.split == "train"], [0.5, 99.5])
        meta["mask_qc_ok"] = (meta.pred_area >= 0.8 * lo) & (meta.pred_area <= 1.2 * hi)
        mi["qc_rule"] = f"area within [0.8 x {lo:.3f}, 1.2 x {hi:.3f}] (COVID-QU-Ex train GT 0.5-99.5th pct), same rule as internal"
        mi["qc_failed"] = int((~meta.mask_qc_ok).sum())
        mi["qu_test_gt_area_mean"] = float(q.lung_area[q.split == "test"].mean())
    else:
        meta["mask_qc_ok"] = True
    save_json(mi, os.path.join(a.out, "external_masks.json"))
    mask_figure(img, mask, meta, os.path.join(fig_dir, "covidgr_pred_masks.png"))
    print("masks:", mi, flush=True)

    # 3. every trained checkpoint, scored once
    y = meta.covid.to_numpy()
    rows, sev_rows, gc_rows, probs_by_run = [], [], [], {}
    run_dirs = sorted(d for d in glob.glob(os.path.join(a.runs, "cls", "*"))
                      if os.path.exists(os.path.join(d, "best.pt")) and os.path.exists(os.path.join(d, "metrics.json")))
    print(f"{len(run_dirs)} checkpoints", flush=True)
    for d in run_dirs:
        name = os.path.basename(d)
        ck = torch.load(os.path.join(d, "best.pt"), map_location=dev)
        args = ck["args"]
        model = GuidedClassifier(args["backbone"], args["guidance"], len(CLASSES), pretrained=False).to(dev)
        model.load_state_dict(ck["model"]); model.eval()
        pr = infer(model, img, mask, dev, a.bs, args["input_mode"])
        pred3 = pr.argmax(1)
        probs_by_run[name] = pr
        pdf = meta[["image_id", "covid", "severity", "near_dup_of_qu", "mask_qc_ok"]].copy()
        for c, cn in enumerate(CLASSES):
            pdf[f"p_{cn}"] = pr[:, c]
        pdf["pred"] = pred3
        pdf.to_csv(os.path.join(a.out, "preds", name + ".csv"), index=False)
        b = binary_metrics(y, pr[:, COVID], pred3)
        ci = boot_ci(y, pr[:, COVID], pred3, a.n_boot)
        keep = ~meta.near_dup_of_qu.to_numpy()
        row = {"run": name, "backbone": args["backbone"], "guidance": args["guidance"],
               "input_mode": args["input_mode"], "seed": args["seed"], **b,
               **{f"{k}_ci": v for k, v in ci.items()},
               "auc_excl_near_dup": safe_auc(y[keep], pr[keep, COVID]),
               "auc_mask_qc_ok_only": safe_auc(y[meta.mask_qc_ok.to_numpy()], pr[meta.mask_qc_ok.to_numpy(), COVID]),
               "n_near_dup": int((~keep).sum()), "n_mask_qc_fail": int((~meta.mask_qc_ok.to_numpy()).sum()),
               "neg_pred_Non-COVID": float((pred3[y == 0] == CLASSES.index("Non-COVID")).mean()),
               "neg_pred_Normal": float((pred3[y == 0] == CLASSES.index("Normal")).mean()),
               **internal_reference(d)}
        rows.append(row)
        for sv in SEV_ORDER:
            s = (meta.severity == sv).to_numpy()
            if s.sum():
                sev_rows.append({"run": name, "backbone": args["backbone"], "guidance": args["guidance"],
                                 "input_mode": args["input_mode"], "seed": args["seed"], "severity": sv,
                                 "n": int(s.sum()), "sens": float((pred3[s] == COVID).mean())})
        if args["input_mode"] == "full" and args["backbone"] == "efficientnet_b0":
            # target = predicted class (the true 3-class label is unknown for COVIDGR negatives)
            le = cam_lung_energy(model, img, mask, dev, max(8, a.bs // 2), args["input_mode"], pred3)
            ok = meta.mask_qc_ok.to_numpy()
            gc_rows.append({"run": name, "guidance": args["guidance"], "seed": args["seed"],
                            "lung_energy_pred_mask": float(le[ok].mean()) if ok.any() else float("nan"),
                            "uniform_map_baseline": float(meta.pred_area[ok].mean()) if ok.any() else float("nan"),
                            "n": int(ok.sum())})
        print(f"{name}: AUC {b['auc']:.4f} sens {b['sens']:.3f} spec {b['spec']:.3f}", flush=True)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(a.out, "external_runs.csv"), index=False)
    sev = pd.DataFrame(sev_rows); sev.to_csv(os.path.join(a.out, "external_severity.csv"), index=False)
    gc = pd.DataFrame(gc_rows); gc.to_csv(os.path.join(a.out, "external_gradcam.csv"), index=False)
    meta.drop(columns=["path"]).to_csv(os.path.join(a.out, "external_manifest.csv"), index=False)

    cols = ["auc", "sens", "spec", "bal_acc", "int_auc", "int_sens", "int_spec", "neg_pred_Non-COVID", "neg_pred_Normal"]
    cols = [c for c in cols if c in runs]
    g = runs.groupby(["backbone", "guidance", "input_mode"])
    by = g[cols].agg(["mean", "std"])
    by.columns = [f"{c}_{s}" for c, s in by.columns]
    by["n_seeds"] = g.size()
    by = by.reset_index()
    by.to_csv(os.path.join(a.out, "external_by_config.csv"), index=False)
    if len(sev):
        sev.groupby(["backbone", "guidance", "input_mode", "severity"]).sens.agg(["mean", "std", "count"]) \
            .reset_index().to_csv(os.path.join(a.out, "external_severity_by_config.csv"), index=False)

    # 4. guided vs unguided EfficientNet-B0: seed-averaged AUC difference, paired over the same images
    paired = []
    def runs_for(gd):
        r = runs[(runs.backbone == "efficientnet_b0") & (runs.guidance == gd) & (runs.input_mode == "full")]
        return sorted(r.run)
    base = runs_for("none")
    rng = np.random.default_rng(0)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    boots = [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(a.n_boot)]
    for gd in ["crop", "channel", "attention"]:
        oth = runs_for(gd)
        if not base or not oth:
            continue
        def mean_auc(names, i):
            return np.mean([roc_auc_score(y[i], probs_by_run[n][i, COVID]) for n in names])
        allidx = np.arange(len(y))
        diff = mean_auc(oth, allidx) - mean_auc(base, allidx)
        bd = np.array([mean_auc(oth, i) - mean_auc(base, i) for i in boots])
        paired.append({"comparison": f"effb0 {gd} - none (mean over {len(oth)} vs {len(base)} seeds)",
                       "auc_diff": float(diff), "ci95": [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))],
                       "p_two_sided": float(min(1.0, 2 * min((bd <= 0).mean(), (bd >= 0).mean())))})
    pd.DataFrame(paired).to_csv(os.path.join(a.out, "external_paired.csv"), index=False)
    write_md(a.out, data_info, rep, mi, by, pd.DataFrame(paired), gc)
    print("External evaluation written to", a.out)


def write_md(out, data_info, rep, mi, by, paired, gc):
    L = ["# External test: COVIDGR-1.0", "",
         "Every trained checkpoint was scored once on COVIDGR-1.0. Nothing was tuned on it.",
         "COVID-19 vs rest: AUC from P(COVID-19); sensitivity/specificity from the arg-max class.", "",
         f"Data: {data_info['n']} images ({data_info['n_positive']} positive, {data_info['n_negative']} negative); "
         f"zip md5 match: {data_info['zip_md5_match']}.", "",
         f"Near-duplicate check vs COVID-QU-Ex: {rep}", "", f"U-Net masks: {mi}", "",
         "## By configuration (mean and SD over seeds)", "", by.round(4).to_markdown(index=False), ""]
    if len(paired):
        L += ["## Guided vs unguided EfficientNet-B0 (paired bootstrap, images resampled)", "",
              paired.round(4).to_markdown(index=False), ""]
    if len(gc):
        L += ["## Grad-CAM lung energy on COVIDGR (U-Net masks; no ground truth available)", "",
              gc.groupby("guidance")[["lung_energy_pred_mask", "uniform_map_baseline"]].agg(["mean", "std"]).round(4).to_markdown(), ""]
    with open(os.path.join(out, "RESULTS_EXTERNAL.md"), "w") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
