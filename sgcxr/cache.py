"""Resize every image and mask once and store them as uint8 memory-mapped arrays.

Why: decoding 34k PNG files every epoch would make the GPU wait on the CPU.
After this step training reads raw bytes from disk, which is fast.

Files written to --out:
  images_u8.npy   (N, S, S) grayscale 0-255
  lung_gt_u8.npy  (N, S, S) ground-truth lung mask, 0/1
  inf_gt_u8.npy   (N, S, S) ground-truth infection mask, 0/1 (zeros where none exists)
  cache_manifest.csv  manifest + row index + mask statistics
  cache_info.json

Usage:
  python -m sgcxr.cache --manifest runs/data/manifest.csv --out runs/cache --size 256
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image

from .common import save_json

_G = {}


def _load(path, size, is_mask):
    im = Image.open(path)
    im = im.convert("L")
    if im.size != (size, size):
        im = im.resize((size, size), Image.NEAREST if is_mask else Image.BILINEAR)
    a = np.asarray(im, dtype=np.uint8)
    if is_mask:
        a = (a > 127).astype(np.uint8)
    return a, im.size


def _init(out, n, size):
    _G["img"] = np.lib.format.open_memmap(os.path.join(out, "images_u8.npy"), mode="r+")
    _G["lung"] = np.lib.format.open_memmap(os.path.join(out, "lung_gt_u8.npy"), mode="r+")
    _G["inf"] = np.lib.format.open_memmap(os.path.join(out, "inf_gt_u8.npy"), mode="r+")
    _G["size"] = size


def _work(args):
    i, ip, lp, fp = args
    size = _G["size"]
    orig = Image.open(ip).size
    _G["img"][i] = _load(ip, size, False)[0]
    stats = {"orig_w": orig[0], "orig_h": orig[1]}
    if isinstance(lp, str):
        m = _load(lp, size, True)[0]
        _G["lung"][i] = m
        stats.update(mask_stats(m, "lung"))
    if isinstance(fp, str):
        m = _load(fp, size, True)[0]
        _G["inf"][i] = m
        stats["inf_area"] = float(m.mean())
    return i, stats


def mask_stats(m, prefix):
    from scipy import ndimage
    lab, n = ndimage.label(m)
    sizes = np.bincount(lab.ravel())[1:] if n else np.array([])
    return {f"{prefix}_area": float(m.mean()),
            f"{prefix}_n_components": int(n),
            f"{prefix}_largest2_frac": float(np.sort(sizes)[-2:].sum() / max(sizes.sum(), 1)) if n else 0.0}


def build(manifest, out, size=256, workers=4):
    m = pd.read_csv(manifest)
    n = len(m)
    os.makedirs(out, exist_ok=True)
    for name in ["images_u8.npy", "lung_gt_u8.npy", "inf_gt_u8.npy"]:
        np.lib.format.open_memmap(os.path.join(out, name), mode="w+", dtype=np.uint8, shape=(n, size, size))
    jobs = [(i, r.image_path, r.lung_mask_path, r.infection_mask_path) for i, r in enumerate(m.itertuples())]
    stats = [None] * n
    with Pool(workers, initializer=_init, initargs=(out, n, size)) as pool:
        for k, (i, s) in enumerate(pool.imap_unordered(_work, jobs, chunksize=64)):
            stats[i] = s
            if (k + 1) % 5000 == 0:
                print(f"  cached {k + 1}/{n}", flush=True)
    st = pd.DataFrame(stats)
    m = pd.concat([m.reset_index(drop=True), st], axis=1)
    m.insert(0, "idx", np.arange(n))
    m["has_infection_mask"] = m.infection_mask_path.notna()
    m["infection_nonempty"] = m.get("inf_area", pd.Series(0, index=m.index)).fillna(0) > 0
    m.to_csv(os.path.join(out, "cache_manifest.csv"), index=False)
    info = {"n": n, "size": size, "source_manifest": os.path.abspath(manifest),
            "orig_sizes": m.groupby(["orig_w", "orig_h"]).size().reset_index().values.tolist(),
            "lung_mask_qc": {
                "area_mean": float(m.lung_area.mean()), "area_min": float(m.lung_area.min()),
                "area_max": float(m.lung_area.max()),
                "n_components_counts": {str(int(k)): int(v) for k, v in
                                        m.lung_n_components.value_counts().sort_index().items()}},
            "infection_masks_nonempty_by_split_class": {
                f"{k[0]}/{k[1]}": int(v) for k, v in
                m[m.infection_nonempty].groupby(["split", "class_name"]).size().items()}}
    save_json(info, os.path.join(out, "cache_info.json"))
    print(f"Cache written: {n} images at {size}x{size} -> {out}")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    a = ap.parse_args()
    build(a.manifest, a.out, a.size, a.workers)


if __name__ == "__main__":
    main()
