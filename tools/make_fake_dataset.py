"""Make a tiny SYNTHETIC dataset in the COVID-QU-Ex folder layout, for smoke tests only.

Images are drawn shapes, not radiographs. Nothing produced from them is a result.
One training image is copied (slightly brightened) into the test split so the
near-duplicate check has something to find.

Usage: python tools/make_fake_dataset.py --out /tmp/fake_covidqu --per_class 20,6,8
"""
import argparse
import os

import numpy as np
from PIL import Image

CLASSES = ["COVID-19", "Non-COVID", "Normal"]
SPLITS = ["Train", "Val", "Test"]


def draw(rng, cls, s=256):
    yy, xx = np.mgrid[0:s, 0:s] / s
    img = 0.75 + 0.05 * rng.standard_normal((s, s))
    lung = np.zeros((s, s), bool)
    for cx in (0.32 + rng.uniform(-.02, .02), 0.68 + rng.uniform(-.02, .02)):
        lung |= ((xx - cx) / 0.14) ** 2 + ((yy - 0.5) / 0.3) ** 2 < 1
    img[lung] -= 0.45
    inf = np.zeros((s, s), bool)
    if cls == 0:            # bilateral lower-zone blotches
        for cx in (0.32, 0.68):
            inf |= ((xx - cx) / 0.08) ** 2 + ((yy - 0.65) / 0.08) ** 2 < 1
    elif cls == 1:          # one-sided upper blotch
        cx = 0.32 if rng.random() < .5 else 0.68
        inf |= ((xx - cx) / 0.07) ** 2 + ((yy - 0.38) / 0.07) ** 2 < 1
    inf &= lung
    img[inf] += 0.3
    img = np.clip(img + 0.03 * rng.standard_normal((s, s)), 0, 1)
    return (img * 255).astype(np.uint8), lung.astype(np.uint8) * 255, inf.astype(np.uint8) * 255


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per_class", default="20,6,8")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    counts = dict(zip(SPLITS, map(int, a.per_class.split(","))))
    first_train = None
    for sp in SPLITS:
        for ci, c in enumerate(CLASSES):
            base_l = os.path.join(a.out, "Lung Segmentation Data", "Lung Segmentation Data", sp, c)
            base_i = os.path.join(a.out, "Infection Segmentation Data", "Infection Segmentation Data", sp, c)
            for d in [os.path.join(base_l, "images"), os.path.join(base_l, "lung masks"),
                      os.path.join(base_i, "images"), os.path.join(base_i, "lung masks"),
                      os.path.join(base_i, "infection masks")]:
                os.makedirs(d, exist_ok=True)
            for k in range(counts[sp]):
                fn = f"{c.lower().replace('-', '_')}_{sp.lower()}_{k}.png"
                img, lung, inf = draw(rng, ci)
                if sp == "Train" and first_train is None:
                    first_train = img
                if sp == "Test" and ci == 0 and k == 0:
                    img = np.clip(first_train.astype(int) + 3, 0, 255).astype(np.uint8)   # planted near-duplicate
                Image.fromarray(img).save(os.path.join(base_l, "images", fn))
                Image.fromarray(lung).save(os.path.join(base_l, "lung masks", fn))
                if k % 2 == 0:      # half the images also appear in the infection subset
                    Image.fromarray(img).save(os.path.join(base_i, "images", fn))
                    Image.fromarray(lung).save(os.path.join(base_i, "lung masks", fn))
                    Image.fromarray(inf).save(os.path.join(base_i, "infection masks", fn))
    print("Synthetic dataset written to", a.out)


if __name__ == "__main__":
    main()
