"""Datasets over the memory-mapped cache, and GPU batch augmentation.

The dataset returns raw uint8 tensors; conversion, augmentation and normalisation happen
on the GPU in `prepare_batch`, so the CPU only copies bytes.
"""
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class CachedCXR(Dataset):
    """Rows of the cache for one split.

    mask_source: 'gt'   -> ground-truth lung mask
                 'pred' -> U-Net predicted lung mask (pred_lung_u8.npy, written by predict_masks)
    """

    def __init__(self, cache_dir, split, mask_source="gt", with_infection=False, rows=None, exclude_ids=None):
        self.m = pd.read_csv(os.path.join(cache_dir, "cache_manifest.csv"))
        if exclude_ids is not None:
            self.m = self.m[~self.m.image_id.isin(set(exclude_ids))]
        if split is not None:
            self.m = self.m[self.m.split == split]
        if rows is not None:
            self.m = self.m.iloc[rows]
        self.m = self.m.reset_index(drop=True)
        self.idx = self.m.idx.to_numpy()
        self.labels = self.m.label.to_numpy()
        self.img = np.load(os.path.join(cache_dir, "images_u8.npy"), mmap_mode="r")
        mfile = {"gt": "lung_gt_u8.npy", "pred": "pred_lung_u8.npy"}[mask_source]
        self.mask = np.load(os.path.join(cache_dir, mfile), mmap_mode="r")
        self.inf = np.load(os.path.join(cache_dir, "inf_gt_u8.npy"), mmap_mode="r") if with_infection else None

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        out = {"image": torch.from_numpy(np.array(self.img[i])),
               "mask": torch.from_numpy(np.array(self.mask[i])),
               "label": int(self.labels[k]), "k": k}
        if self.inf is not None:
            out["inf"] = torch.from_numpy(np.array(self.inf[i]))
        return out


def random_affine(n, device, rot=10.0, scale=(0.9, 1.1), shift=0.05):
    a = torch.deg2rad(torch.empty(n, device=device).uniform_(-rot, rot))
    s = torch.empty(n, device=device).uniform_(*scale)
    t = torch.empty(n, 2, device=device).uniform_(-shift, shift)
    cos, sin = torch.cos(a) / s, torch.sin(a) / s
    theta = torch.stack([torch.stack([cos, -sin, t[:, 0]], 1),
                         torch.stack([sin, cos, t[:, 1]], 1)], 1)
    return theta


def prepare_batch(batch, device, train, augment=True):
    """uint8 -> float on device. Returns image (B,1,H,W) in [0,1], mask (B,1,H,W) {0,1}, labels.

    Augmentation (train only): small rotation/scale/shift applied identically to image and
    masks, then brightness/contrast/gamma jitter on the image. No horizontal flip, because
    it would move the heart to the wrong side.
    """
    x = batch["image"].to(device, non_blocking=True).float().unsqueeze(1) / 255.0
    m = batch["mask"].to(device, non_blocking=True).float().unsqueeze(1)
    extra = batch["inf"].to(device).float().unsqueeze(1) if "inf" in batch else None
    if train and augment:
        b = x.shape[0]
        theta = random_affine(b, x.device)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        m = (F.grid_sample(m, grid, mode="bilinear", align_corners=False) > 0.5).float()
        if extra is not None:
            extra = (F.grid_sample(extra, grid, mode="bilinear", align_corners=False) > 0.5).float()
        c = torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.85, 1.15)
        br = torch.empty(b, 1, 1, 1, device=x.device).uniform_(-0.08, 0.08)
        g = torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.85, 1.15)
        mean = x.mean((2, 3), keepdim=True)
        x = ((x - mean) * c + mean + br).clamp(0, 1) ** g
    y = batch["label"].to(device) if torch.is_tensor(batch["label"]) else torch.tensor(batch["label"], device=device)
    return x, m, y, extra


def apply_input_mode(x, m, mode):
    """Shortcut test inputs: 'full' image, 'lung_only' (outside lungs set to 0),
    'nonlung_only' (lungs set to 0)."""
    if mode == "full":
        return x
    if mode == "lung_only":
        return x * m
    if mode == "nonlung_only":
        return x * (1 - m)
    if mode == "mask_only":                 # control: the binary lung silhouette is the only input
        return m
    raise ValueError(mode)
