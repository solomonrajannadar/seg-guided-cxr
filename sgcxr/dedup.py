"""Near-duplicate check across the official train / val / test splits.

COVID-QU-Ex does not release patient IDs, so patient independence cannot be verified
directly. As a partial check we look for images in val or test that are identical or
nearly identical to a training image (same radiograph re-exported, cropped or rescaled).

Method: a 64-bit perceptual hash (pHash: DCT of a 32x32 thumbnail, 8x8 low frequencies
compared with their median) and the Hamming distance between hashes. Exact duplicates
are found with an MD5 of the cached pixels. Counts are reported at several distance
thresholds, and a contact sheet of the closest pairs is saved so a person can judge
whether they really are the same radiograph. Nothing is removed silently: the manifest
gains a column `near_dup_of_train` and evaluation reports results with and without them.

Usage:
  python -m sgcxr.dedup --cache runs/cache --threshold 4
"""
import argparse
import hashlib
import os

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn

from .common import save_json

_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount64(x):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    return _LUT[x.view(np.uint8)].reshape(x.shape + (8,)).sum(-1)


def phash(img_u8):
    th = np.asarray(Image.fromarray(img_u8).resize((32, 32), Image.LANCZOS), dtype=np.float64)
    d = dctn(th, norm="ortho")[:8, :8]
    bits = (d > np.median(d)).ravel()
    return np.packbits(bits).view(">u8")[0].astype(np.uint64)


def compute_hashes(images):
    n = len(images)
    ph = np.empty(n, dtype=np.uint64)
    md5 = []
    for i in range(n):
        a = np.asarray(images[i])
        ph[i] = phash(a)
        md5.append(hashlib.md5(a.tobytes()).hexdigest())
        if (i + 1) % 5000 == 0:
            print(f"  hashed {i + 1}/{n}", flush=True)
    return ph, md5


def nearest_in(query, ref, chunk=512):
    """For every query hash, the minimum Hamming distance to ref and its index."""
    best_d = np.full(len(query), 65, dtype=np.int16)
    best_j = np.full(len(query), -1, dtype=np.int64)
    for s in range(0, len(query), chunk):
        q = query[s:s + chunk, None]
        d = popcount64(np.bitwise_xor(q, ref[None, :])).astype(np.int16)
        j = d.argmin(1)
        best_d[s:s + chunk] = d[np.arange(len(j)), j]
        best_j[s:s + chunk] = j
    return best_d, best_j


def contact_sheet(images, pairs, out_png, k=24):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pairs = pairs.head(k)
    if pairs.empty:
        return
    fig, ax = plt.subplots(len(pairs), 2, figsize=(4, 2 * len(pairs)))
    ax = np.atleast_2d(ax)
    for r, p in enumerate(pairs.itertuples()):
        for c, (i, lab) in enumerate([(p.idx, p.image_id), (p.train_idx, p.train_image_id)]):
            ax[r, c].imshow(images[i], cmap="gray")
            ax[r, c].set_title(f"{lab}\nd={p.hamming}", fontsize=5)
            ax[r, c].axis("off")
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def run(cache, threshold=4, out=None, corr_min=0.97):
    out = out or cache
    m = pd.read_csv(os.path.join(cache, "cache_manifest.csv"))
    images = np.load(os.path.join(cache, "images_u8.npy"), mmap_mode="r")
    ph, md5 = compute_hashes(images)
    m["phash"] = [f"{int(h):016x}" for h in ph]
    m["md5_pixels"] = md5

    tr = np.where(m.split == "train")[0]
    rows = []
    for s in ["val", "test"]:
        q = np.where(m.split == s)[0]
        d, j = nearest_in(ph[q], ph[tr])
        for qi, dd, jj in zip(q, d, j):
            rows.append((qi, s, int(dd), tr[jj]))
    nn = pd.DataFrame(rows, columns=["idx", "split", "hamming", "train_idx"])
    nn["image_id"] = m.image_id.values[nn.idx]
    nn["train_image_id"] = m.image_id.values[nn.train_idx]
    nn["same_label"] = m.label.values[nn.idx] == m.label.values[nn.train_idx]
    nn["exact_pixel_match"] = [md5[a] == md5[b] for a, b in zip(nn.idx, nn.train_idx)]
    # Second, stricter test for candidate pairs: Pearson correlation of 64x64 thumbnails.
    def thumb(i):
        t = np.asarray(Image.fromarray(np.asarray(images[i])).resize((64, 64), Image.BILINEAR), dtype=np.float64).ravel()
        return (t - t.mean()) / (t.std() + 1e-8)
    cand = nn.hamming <= max(threshold, 10)
    nn["thumb_corr"] = np.nan
    nn.loc[cand, "thumb_corr"] = [float((thumb(a) * thumb(b)).mean()) for a, b in zip(nn.idx[cand], nn.train_idx[cand])]
    nn = nn.sort_values(["hamming", "thumb_corr"], ascending=[True, False]).reset_index(drop=True)

    # Exact duplicates anywhere (also within a split).
    dup_md5 = m.groupby("md5_pixels").filter(lambda g: len(g) > 1)
    cross = dup_md5.groupby("md5_pixels").split.nunique()
    report = {
        "method": "64-bit pHash (32x32 DCT, 8x8 low freq > median), Hamming distance to nearest train image; MD5 of cached pixels for exact matches",
        "threshold_used_for_flag": threshold,
        "val_or_test_with_nearest_train_at_distance_le": {
            str(t): {s: int(((nn.split == s) & (nn.hamming <= t)).sum()) for s in ["val", "test"]}
            for t in [0, 2, 4, 6, 8, 10]},
        "pairs_le_threshold_with_different_label": int(((nn.hamming <= threshold) & (~nn.same_label)).sum()),
        "exact_pixel_duplicates": {
            "groups": int(dup_md5.md5_pixels.nunique()),
            "images": int(len(dup_md5)),
            "groups_spanning_more_than_one_split": int((cross > 1).sum())},
        "note": "pHash on chest X-rays can match different patients with similar anatomy; "
                "inspect near_dup_pairs.png before treating flags as true duplicates.",
    }
    flag = set(nn.idx[(nn.hamming <= threshold) & (nn.thumb_corr >= corr_min)])
    report["flag_rule"] = f"pHash Hamming <= {threshold} AND 64x64 thumbnail correlation >= {corr_min}"
    report["flagged"] = {s: int(m.loc[list(flag)].split.eq(s).sum()) if flag else 0 for s in ["val", "test"]}
    m["near_dup_of_train"] = m.idx.isin(flag)
    m["nearest_train_hamming"] = np.nan
    m.loc[nn.idx, "nearest_train_hamming"] = nn.hamming.values

    m.to_csv(os.path.join(cache, "cache_manifest.csv"), index=False)
    nn[nn.hamming <= 10].to_csv(os.path.join(out, "near_dup_pairs.csv"), index=False)
    save_json(report, os.path.join(out, "dedup_report.json"))
    contact_sheet(images, nn, os.path.join(out, "near_dup_pairs.png"))
    print(report["val_or_test_with_nearest_train_at_distance_le"])
    print(f"Flagged ({report['flag_rule']}): {report['flagged']}; exact pixel duplicates: {report['exact_pixel_duplicates']}")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--threshold", type=int, default=4)
    ap.add_argument("--corr_min", type=float, default=0.97)
    a = ap.parse_args()
    run(a.cache, a.threshold, corr_min=a.corr_min)


if __name__ == "__main__":
    main()
