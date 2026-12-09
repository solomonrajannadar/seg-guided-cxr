"""Revision support (CPU only, no training, no model inference).

1. Collects every small result file that the earlier Kaggle sessions saved (histories,
   per-image predictions, Grad-CAM and faithfulness per-image tables, external predictions,
   environment records) into one zip, so that all statistics can be recomputed from a single
   set of files. Checkpoints (*.pt) and arrays (*.npy) are left out.
2. Source audit: matches every COVID-QU-Ex image against the Kermany paediatric chest X-ray
   collection (Kermany et al., Cell 2018; Kaggle "chest-xray-pneumonia") with the same rule as
   the duplicate audit (64-bit pHash Hamming <= 4 AND 64x64 thumbnail correlation >= 0.97).
   A match identifies the image as paediatric and gives its Kermany patient ID, so we can count
   paediatric images per class and split and check whether one Kermany patient appears in more
   than one split.
3. Lung fraction inside the ground-truth lung bounding box (+5 % margin) for every test image:
   the uniform-map reference for lung energy of the crop model, whose maps are zero outside
   the box by construction.

Usage (Kaggle, CPU session):
  python revision_bundle.py --inputs /kaggle/input --qu_root <covidqu root> \
      --kermany_root <chest_xray root> --out /kaggle/working/revision
"""
import argparse
import glob
import os
import re
import shutil
import zipfile

import numpy as np
import pandas as pd
from PIL import Image

import json
from scipy.fft import dctn


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount64(x):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    return _LUT[x.view(np.uint8)].reshape(x.shape + (8,)).sum(-1)


def phash(img_u8):                                    # identical to sgcxr.dedup.phash
    th = np.asarray(Image.fromarray(img_u8).resize((32, 32), Image.LANCZOS), dtype=np.float64)
    d = dctn(th, norm="ortho")[:8, :8]
    bits = (d > np.median(d)).ravel()
    return np.packbits(bits).view(">u8")[0].astype(np.uint64)


def nearest_in(query, ref, chunk=512):                # identical to sgcxr.dedup.nearest_in
    best_d = np.full(len(query), 65, dtype=np.int16)
    best_j = np.full(len(query), -1, dtype=np.int64)
    for s in range(0, len(query), chunk):
        q = query[s:s + chunk, None]
        d = popcount64(np.bitwise_xor(q, ref[None, :])).astype(np.int16)
        j = d.argmin(1)
        best_d[s:s + chunk] = d[np.arange(len(j)), j]
        best_j[s:s + chunk] = j
    return best_d, best_j

KEEP_EXT = {".csv", ".json", ".txt", ".md", ".log"}
MAX_BYTES = 60 * 2 ** 20


def collect(inputs, out):
    """Copy small result files from every runs/ (and external results) folder found under inputs."""
    roots = sorted({os.path.dirname(p) for p in glob.glob(os.path.join(inputs, "**", "runs", "cls"), recursive=True)})
    ext_roots = sorted({os.path.dirname(p) for p in glob.glob(os.path.join(inputs, "**", "external_runs.csv"), recursive=True)})
    copied, src_of = 0, {}
    for root in roots + ext_roots:
        tag = "runs" if root in roots else "external"
        for dirpath, _, files in os.walk(root):
            for f in files:
                p = os.path.join(dirpath, f)
                if os.path.splitext(f)[1].lower() not in KEEP_EXT or os.path.getsize(p) > MAX_BYTES:
                    continue
                rel = os.path.join(tag, os.path.relpath(p, root))
                dst = os.path.join(out, "files", rel)
                if os.path.exists(dst):               # several input versions: keep the newest copy
                    if os.path.getmtime(p) <= os.path.getmtime(dst):
                        continue
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(p, dst)
                src_of[rel] = p
                copied += 1
    save_json({"runs_roots": roots, "external_roots": ext_roots, "files_copied": copied},
              os.path.join(out, "collect_report.json"))
    pd.Series(src_of).rename("source").to_csv(os.path.join(out, "collected_sources.csv"))
    print(f"collected {copied} files from {len(roots)} runs roots and {len(ext_roots)} external roots", flush=True)


def load_u8(path, size=256):
    im = Image.open(path).convert("L")
    if im.size != (size, size):
        im = im.resize((size, size), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def thumb(a):
    t = np.asarray(Image.fromarray(a).resize((64, 64), Image.BILINEAR), dtype=np.float64).ravel()
    return (t - t.mean()) / (t.std() + 1e-8)


def qu_manifest(inputs, qu_root):
    hits = glob.glob(os.path.join(inputs, "**", "runs", "data", "manifest.csv"), recursive=True)
    m = pd.read_csv(sorted(hits)[0])
    def fix(p):                                       # re-root the saved absolute path
        if isinstance(p, str) and not os.path.exists(p):
            k = p.find("Lung Segmentation Data")
            if k >= 0:
                return os.path.join(qu_root, p[k:])
        return p
    m["image_path"] = m.image_path.map(fix)
    m["lung_mask_path"] = m.lung_mask_path.map(fix)
    return m


def kermany_files(root):
    out = {}
    for p in glob.glob(os.path.join(root, "**", "*.jpeg"), recursive=True):
        if "__MACOSX" in p:
            continue
        parts = p.split(os.sep)
        key = "/".join(parts[-3:])                    # split/CLASS/file (the archive holds two copies)
        out.setdefault(key, p)
    rows = []
    for key, p in sorted(out.items()):
        split, cls, f = key.split("/")
        if cls == "NORMAL":
            mm = re.match(r"((?:NORMAL2-)?IM-\d+)", f)
            pid = mm.group(1) if mm else f
        else:
            mm = re.match(r"(person\d+)", f)
            pid = mm.group(1) if mm else f
        kind = "bacteria" if "bacteria" in f else ("virus" if "virus" in f else "normal")
        rows.append({"k_split": split, "k_class": cls, "k_kind": kind, "k_file": f, "k_patient": pid, "k_path": p})
    return pd.DataFrame(rows)


def source_audit(inputs, qu_root, kermany_root, out, hamming=4, corr_min=0.97):
    m = qu_manifest(inputs, qu_root)
    k = kermany_files(kermany_root)
    print(f"COVID-QU-Ex images: {len(m)}, Kermany images: {len(k)}", flush=True)
    qa, kh, ka = [], np.empty(len(k), np.uint64), []
    qh = np.empty(len(m), np.uint64)
    for i, p in enumerate(m.image_path):
        a = load_u8(p); qh[i] = phash(a); qa.append(a)
        if (i + 1) % 5000 == 0:
            print(f"  hashed QU {i + 1}", flush=True)
    for i, p in enumerate(k.k_path):
        a = load_u8(p); kh[i] = phash(a); ka.append(a)
    d, j = nearest_in(qh, kh)
    m["k_hamming"] = d
    m["k_idx"] = j
    cand = d <= hamming
    corr = np.full(len(m), np.nan)
    for i in np.where(cand)[0]:
        corr[i] = float((thumb(qa[i]) * thumb(ka[j[i]])).mean())
    m["k_corr"] = corr
    m["paediatric_kermany"] = cand & (corr >= corr_min)
    for c in ["k_split", "k_class", "k_kind", "k_file", "k_patient"]:
        m[c] = np.where(m.paediatric_kermany, k[c].to_numpy()[j], None)
    keep = ["image_id", "split", "label", "class_name", "fname", "k_hamming", "k_corr",
            "paediatric_kermany", "k_split", "k_class", "k_kind", "k_file", "k_patient"]
    m[keep].to_csv(os.path.join(out, "source_audit_per_image.csv"), index=False)
    ped = m[m.paediatric_kermany]
    pat_splits = ped.groupby("k_patient").split.nunique()
    rep = {
        "rule": f"pHash Hamming <= {hamming} AND 64x64 thumbnail correlation >= {corr_min}",
        "n_qu": int(len(m)), "n_kermany": int(len(k)),
        "paediatric_by_split_class": {s: {c: int(((ped.split == s) & (ped.class_name == c)).sum())
                                          for c in sorted(m.class_name.unique())} for s in ["train", "val", "test"]},
        "total_by_split_class": {s: {c: int(((m.split == s) & (m.class_name == c)).sum())
                                     for c in sorted(m.class_name.unique())} for s in ["train", "val", "test"]},
        "hamming_le_4_candidates": int(cand.sum()),
        "kermany_patients_matched": int(ped.k_patient.nunique()),
        "kermany_patients_in_more_than_one_split": int((pat_splits > 1).sum()),
        "images_of_patients_in_more_than_one_split": int(ped.k_patient.isin(pat_splits[pat_splits > 1].index).sum()),
        "hamming_histogram_0_10": {str(t): int((d == t).sum()) for t in range(11)},
    }
    save_json(rep, os.path.join(out, "source_audit.json"))
    print(rep, flush=True)
    return m


def crop_reference(m, out, margin=0.05):
    rows = []
    t = m[m.split == "test"]
    for r in t.itertuples():
        g = load_u8(r.lung_mask_path) > 127
        h, w = g.shape
        ys, xs = np.where(g)
        if len(ys) == 0:
            continue
        y0, y1 = max(0, int((ys.min() / h - margin) * h)), min(h, int(np.ceil(((ys.max() + 1) / h + margin) * h)))
        x0, x1 = max(0, int((xs.min() / w - margin) * w)), min(w, int(np.ceil(((xs.max() + 1) / w + margin) * w)))
        box = np.zeros_like(g); box[y0:y1, x0:x1] = True
        rows.append({"image_id": r.image_id, "label": r.label, "lung_area": g.mean(), "box_area": box.mean(),
                     "lung_frac_in_box": g[box].mean()})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "crop_box_reference.csv"), index=False)
    print("crop-box lung fraction (mean):", df.lung_frac_in_box.mean(), "uniform image lung area:", df.lung_area.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="/kaggle/input")
    ap.add_argument("--qu_root", required=True)
    ap.add_argument("--kermany_root", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    collect(a.inputs, a.out)
    if a.kermany_root:
        m = source_audit(a.inputs, a.qu_root, a.kermany_root, a.out)
    else:
        m = qu_manifest(a.inputs, a.qu_root)
    crop_reference(m, a.out)
    z = a.out.rstrip("/") + ".zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for dirpath, _, files in os.walk(a.out):
            for f in files:
                p = os.path.join(dirpath, f)
                zf.write(p, os.path.relpath(p, os.path.dirname(a.out)))
    print("bundle:", z, round(os.path.getsize(z) / 2 ** 20, 1), "MB")


if __name__ == "__main__":
    main()
