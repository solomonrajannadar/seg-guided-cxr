"""Patient-overlap and split-composition audit for COVID-QU-Ex (CPU only; standalone for Kaggle).

1. BIMCV-COVID19+: COVID-QU-Ex keeps the BIDS file names of many BIMCV images
   (sub-<subject>_ses-<session>_...); the subject id is read from the name and checked across splits.
2. RSNA: the RSNA pneumonia challenge images are NIH ChestX-ray14 images. Every COVID-QU-Ex image is
   matched to NIH ChestX-ray14 with the duplicate-audit rule (pHash Hamming <= 4 and 64x64 thumbnail
   correlation >= 0.97); a match gives the NIH 'Patient ID', which is then checked across splits.
3. Simple image statistics (mean, SD, 5th/95th percentile of intensity, share of near-black and
   near-white pixels) per image, to look for differences between the validation and test splits.

Usage (Kaggle, CPU):
  python patient_audit.py --qu_manifest <runs/data/manifest.csv> --qu_root <covidqu root>
      --nih_root <nih-chest-xrays/data root> --out /kaggle/working/patient_audit
"""
import argparse
import glob
import json
import os
import re
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn

_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount64(x):
    return np.bitwise_count(x) if hasattr(np, "bitwise_count") else _LUT[x.view(np.uint8)].reshape(x.shape + (8,)).sum(-1)


def phash_arr(a):
    th = np.asarray(Image.fromarray(a).resize((32, 32), Image.LANCZOS), dtype=np.float64)
    d = dctn(th, norm="ortho")[:8, :8]
    return np.packbits((d > np.median(d)).ravel()).view(">u8")[0].astype(np.uint64)


def load256(p):
    im = Image.open(p).convert("L")
    if im.size != (256, 256):
        im = im.resize((256, 256), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def thumb(a):
    t = np.asarray(Image.fromarray(a).resize((64, 64), Image.BILINEAR), dtype=np.float64).ravel()
    return (t - t.mean()) / (t.std() + 1e-8)


def hash_and_thumb(p):
    try:
        a = load256(p)
        return phash_arr(a), thumb(a).astype(np.float32)
    except Exception:
        return np.uint64(0), None


def stats(p):
    a = load256(p).astype(np.float32)
    q5, q95 = np.percentile(a, [5, 95])
    return a.mean(), a.std(), q5, q95, (a < 10).mean(), (a > 245).mean()


def nearest(q, ref, chunk=256):
    bd = np.full(len(q), 65, np.int16); bj = np.full(len(q), -1, np.int64)
    for s in range(0, len(q), chunk):
        d = popcount64(np.bitwise_xor(q[s:s + chunk, None], ref[None, :])).astype(np.int16)
        j = d.argmin(1); bd[s:s + chunk] = d[np.arange(len(j)), j]; bj[s:s + chunk] = j
    return bd, bj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qu_manifest", required=True)
    ap.add_argument("--qu_root", required=True)
    ap.add_argument("--nih_root", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    m = pd.read_csv(a.qu_manifest)
    def fix(p):
        if isinstance(p, str) and not os.path.exists(p):
            k = p.find("Lung Segmentation Data")
            if k >= 0:
                return os.path.join(a.qu_root, p[k:])
        return p
    m["image_path"] = m.image_path.map(fix)
    rep = {}

    # 1. BIMCV subject ids from file names
    m["bimcv_subject"] = m.fname.map(lambda f: (re.match(r"(sub-S\d+)", str(f)) or [None])[0] if str(f).startswith("sub-S") else None)
    b = m.dropna(subset=["bimcv_subject"])
    ns = b.groupby("bimcv_subject").split.nunique()
    multi = ns[ns > 1].index
    rep["bimcv"] = {"images_with_subject_id": int(len(b)), "subjects": int(b.bimcv_subject.nunique()),
                    "subjects_in_more_than_one_split": int(len(multi)),
                    "images_of_those_subjects": int(b.bimcv_subject.isin(multi).sum()),
                    "images_of_those_subjects_by_split": b[b.bimcv_subject.isin(multi)].split.value_counts().to_dict(),
                    "images_per_subject_mean": float(b.groupby("bimcv_subject").size().mean())}
    print("BIMCV:", rep["bimcv"], flush=True)

    # 3. image statistics (all QU images)
    with Pool(a.workers) as pool:
        st = pool.map(stats, m.image_path.tolist(), chunksize=256)
    st = np.array(st)
    for i, c in enumerate(["mean", "sd", "p5", "p95", "frac_black", "frac_white"]):
        m[f"img_{c}"] = st[:, i]
    print("stats done", flush=True)

    # 2. NIH ChestX-ray14 matching (RSNA source)
    if a.nih_root:
        nih_paths = sorted(glob.glob(os.path.join(a.nih_root, "**", "images", "*.png"), recursive=True))
        de = glob.glob(os.path.join(a.nih_root, "**", "Data_Entry_2017*.csv"), recursive=True)
        nih = pd.DataFrame({"path": nih_paths}); nih["fname"] = nih.path.map(os.path.basename)
        if de:
            d = pd.read_csv(de[0])
            nih = nih.merge(d[["Image Index", "Patient ID"]].rename(columns={"Image Index": "fname", "Patient ID": "nih_patient"}), on="fname", how="left")
        print("NIH images:", len(nih), flush=True)
        with Pool(a.workers) as pool:
            nh = pool.map(hash_and_thumb, nih.path.tolist(), chunksize=128)
        nih_hash = np.array([h for h, _ in nh], dtype=np.uint64)
        nih_th = [t for _, t in nh]
        cand_rows = m.index[m.class_name.isin(["Normal", "Non-COVID"])].to_numpy()
        with Pool(a.workers) as pool:
            qh = pool.map(hash_and_thumb, m.image_path.iloc[cand_rows].tolist(), chunksize=128)
        q_hash = np.array([h for h, _ in qh], dtype=np.uint64)
        dist, j = nearest(q_hash, nih_hash)
        corr = np.array([float((qh[i][1] * nih_th[j[i]]).mean()) if dist[i] <= 4 and nih_th[j[i]] is not None else np.nan
                         for i in range(len(cand_rows))])
        ok = (dist <= 4) & (corr >= 0.97)
        m["nih_hamming"] = np.nan; m.loc[cand_rows, "nih_hamming"] = dist
        m["nih_match"] = False; m.loc[cand_rows, "nih_match"] = ok
        m["nih_patient"] = None
        m.loc[cand_rows[ok], "nih_patient"] = nih.nih_patient.to_numpy()[j[ok]] if "nih_patient" in nih else None
        mm = m[m.nih_match]
        ps = mm.groupby("nih_patient").split.nunique(); mp = ps[ps > 1].index
        rep["nih_rsna"] = {"nih_images": int(len(nih)), "qu_candidates": int(len(cand_rows)), "matched": int(ok.sum()),
                           "matched_by_split_class": mm.groupby(["split", "class_name"]).size().to_dict(),
                           "patients": int(mm.nih_patient.nunique()), "patients_in_more_than_one_split": int(len(mp)),
                           "images_of_those_patients": int(mm.nih_patient.isin(mp).sum()),
                           "images_of_those_patients_by_split": mm[mm.nih_patient.isin(mp)].split.value_counts().to_dict(),
                           "hamming_hist_0_10": {str(t): int((dist == t).sum()) for t in range(11)}}
        rep["nih_rsna"]["matched_by_split_class"] = {f"{k[0]}/{k[1]}": int(v) for k, v in rep["nih_rsna"]["matched_by_split_class"].items()}
        print("NIH:", rep["nih_rsna"], flush=True)
    keep = ["image_id", "split", "label", "class_name", "fname", "bimcv_subject"] + [c for c in m.columns if c.startswith(("img_", "nih_"))]
    m[keep].to_csv(os.path.join(a.out, "patient_audit_per_image.csv"), index=False)
    json.dump(rep, open(os.path.join(a.out, "patient_audit.json"), "w"), indent=2, default=str)
    print("done", flush=True)


if __name__ == "__main__":
    main()
