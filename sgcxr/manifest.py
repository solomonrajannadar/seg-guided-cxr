"""Build the image manifest for COVID-QU-Ex.

The script walks the dataset folder and recognises each file from its path:
  <subset> Segmentation Data/.../<Train|Val|Test>/<COVID-19|Non-COVID|Normal>/<images|lung masks|infection masks>/<file>
It does not assume an exact depth, so it also works if Kaggle nests the folders twice.

Output: manifest.csv with one row per image of the *lung* subset (the full 33,920-image
classification set), with its official split, label, lung-mask path and, where the image
also appears in the infection subset, its infection-mask path.
A report compares the counts found with the counts published by the dataset authors.

Usage:
  python -m sgcxr.manifest --root /kaggle/input/covidqu --out runs/data
"""
import argparse
import hashlib
import os
from collections import Counter, defaultdict

import pandas as pd

from .common import CLASS_ALIASES, CLASSES, IMG_EXT, SPLIT_ALIASES, save_json

# Published counts (Tahir et al., Comput. Biol. Med. 139:105002, 2021; Kaggle dataset card).
EXPECTED = {
    "lung_total": 33920,
    "lung_split": {"train": 21715, "val": 5417, "test": 6788},
    "lung_class": {"COVID-19": 11956, "Non-COVID": 11263, "Normal": 10701},
    "infection_covid_split": {"train": 1864, "val": 466, "test": 583},
}


def parse_path(path, root):
    rel = os.path.relpath(path, root)
    parts = [p.lower() for p in rel.replace("\\", "/").split("/")]
    subset = split = label = kind = None
    for p in parts[:-1]:
        if p.startswith("infection segmentation"):
            subset = "infection"
        elif p.startswith("lung segmentation"):
            subset = "lung"
        if p in SPLIT_ALIASES:
            split = SPLIT_ALIASES[p]
        if p in CLASS_ALIASES:
            label = CLASS_ALIASES[p]
    parent = parts[-2] if len(parts) >= 2 else ""
    if parent == "images":
        kind = "image"
    elif "infection" in parent and "mask" in parent:
        kind = "infection_mask"
    elif "lung" in parent and "mask" in parent:
        kind = "lung_mask"
    return subset, split, label, kind


def scan(root):
    files = []
    for dirpath, _, fnames in os.walk(root):
        for fn in fnames:
            if os.path.splitext(fn)[1].lower() in IMG_EXT:
                files.append(os.path.join(dirpath, fn))
    files.sort()
    recs, unparsed = [], []
    for f in files:
        subset, split, label, kind = parse_path(f, root)
        if None in (subset, split, label, kind):
            unparsed.append(os.path.relpath(f, root))
            continue
        recs.append(dict(subset=subset, split=split, label=label, kind=kind,
                         fname=os.path.basename(f), path=f))
    return pd.DataFrame(recs), unparsed


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def build(root):
    df, unparsed = scan(root)
    if df.empty:
        raise SystemExit(f"No COVID-QU-Ex images found under {root}")
    key = ["subset", "split", "label", "fname"]
    img = df[df.kind == "image"].set_index(key)
    lung = df[df.kind == "lung_mask"].set_index(key)["path"]
    inf = df[df.kind == "infection_mask"].set_index(key)["path"]

    lung_imgs = img.loc["lung"].reset_index()
    lung_imgs["lung_mask_path"] = [
        lung.get(("lung", r.split, r.label, r.fname)) for r in lung_imgs.itertuples()]

    # Infection subset: images + infection masks, matched to the lung subset.
    inf_imgs = img.loc["infection"].reset_index() if "infection" in img.index.get_level_values(0) else pd.DataFrame(columns=["split", "label", "fname", "path"])
    inf_imgs["infection_mask_path"] = [
        inf.get(("infection", r.split, r.label, r.fname)) for r in inf_imgs.itertuples()]

    # Match by (class, filename) first; fall back to file content for the rest.
    by_name = {(r.label, r.fname): i for i, r in enumerate(lung_imgs.itertuples())}
    match_idx, how = [], Counter()
    unmatched = []
    for r in inf_imgs.itertuples():
        i = by_name.get((r.label, r.fname))
        if i is not None:
            match_idx.append((i, r)); how["filename"] += 1
        else:
            unmatched.append(r)
    if unmatched:
        md5_lung = defaultdict(list)
        need_labels = {r.label for r in unmatched}
        for i, r in enumerate(lung_imgs.itertuples()):
            if r.label in need_labels:
                md5_lung[(r.label, _md5(r.path))].append(i)
        for r in unmatched:
            cands = md5_lung.get((r.label, _md5(r.path)), [])
            if len(cands) == 1:
                match_idx.append((cands[0], r)); how["content_md5"] += 1
            else:
                how["unmatched" if not cands else "ambiguous"] += 1

    lung_imgs["infection_mask_path"] = None
    lung_imgs["infection_split"] = None
    for i, r in match_idx:
        lung_imgs.at[i, "infection_mask_path"] = r.infection_mask_path
        lung_imgs.at[i, "infection_split"] = r.split

    m = lung_imgs.rename(columns={"path": "image_path"})
    m["class_name"] = m.label.map(lambda k: CLASSES[k])
    m["image_id"] = [f"{r.split}/{r.class_name}/{os.path.splitext(r.fname)[0]}" for r in m.itertuples()]
    m = m[["image_id", "split", "label", "class_name", "fname", "image_path",
           "lung_mask_path", "infection_mask_path", "infection_split"]]
    m = m.sort_values(["split", "label", "fname"]).reset_index(drop=True)

    split_mismatch = int(((m.infection_split.notna()) & (m.infection_split != m.split)).sum())
    report = {
        "root": root,
        "files_seen": int(len(df) + len(unparsed)),
        "files_unparsed": len(unparsed),
        "unparsed_examples": unparsed[:10],
        "lung_subset": {
            "total": int(len(m)),
            "by_split": {s: int((m.split == s).sum()) for s in ["train", "val", "test"]},
            "by_class": {c: int((m.class_name == c).sum()) for c in CLASSES},
            "by_split_class": {s: {c: int(((m.split == s) & (m.class_name == c)).sum())
                                   for c in CLASSES} for s in ["train", "val", "test"]},
            "missing_lung_mask": int(m.lung_mask_path.isna().sum()),
        },
        "infection_subset": {
            "images": int(len(inf_imgs)),
            "missing_infection_mask": int(inf_imgs.infection_mask_path.isna().sum()),
            "matched_to_lung_subset": dict(how),
            "covid_by_split": {s: int(((inf_imgs.split == s) & (inf_imgs.label == 0)).sum())
                               for s in ["train", "val", "test"]},
            "images_in_different_split_than_lung_subset": split_mismatch,
        },
        "expected_published": EXPECTED,
    }
    report["matches_published_counts"] = (
        report["lung_subset"]["total"] == EXPECTED["lung_total"]
        and report["lung_subset"]["by_split"] == EXPECTED["lung_split"]
        and report["lung_subset"]["by_class"] == EXPECTED["lung_class"])
    return m, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m, rep = build(a.root)
    os.makedirs(a.out, exist_ok=True)
    m.to_csv(os.path.join(a.out, "manifest.csv"), index=False)
    save_json(rep, os.path.join(a.out, "manifest_report.json"))
    ls = rep["lung_subset"]
    print(f"Lung subset: {ls['total']} images  split={ls['by_split']}  class={ls['by_class']}")
    print(f"Missing lung masks: {ls['missing_lung_mask']}")
    print(f"Infection subset: {rep['infection_subset']}")
    print(f"Matches published counts: {rep['matches_published_counts']}")


if __name__ == "__main__":
    main()
