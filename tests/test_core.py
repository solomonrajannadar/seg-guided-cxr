"""Unit tests that need no dataset. Run: python -m pytest -q tests"""
import numpy as np
import torch

from sgcxr.classifier import GuidedClassifier, mask_bbox_theta, uncrop
from sgcxr.dedup import nearest_in, phash, popcount64, _LUT
from sgcxr.manifest import parse_path
from sgcxr.metrics import classification_metrics, dice_iou, paired_bootstrap


def test_parse_path():
    root = "/d"
    p = "/d/Lung Segmentation Data/Lung Segmentation Data/Train/Non-COVID/lung masks/x.png"
    assert parse_path(p, root) == ("lung", "train", 1, "lung_mask")
    p = "/d/Infection Segmentation Data/Infection Segmentation Data/Test/COVID-19/infection masks/y.png"
    assert parse_path(p, root) == ("infection", "test", 0, "infection_mask")
    p = "/d/Lung Segmentation Data/Lung Segmentation Data/Val/Normal/images/z.png"
    assert parse_path(p, root) == ("lung", "val", 2, "image")


def test_popcount_fallback_matches():
    x = np.array([0, 1, 3, 2 ** 63 + 5, 2 ** 64 - 1], dtype=np.uint64)
    lut = _LUT[x.view(np.uint8)].reshape(x.shape + (8,)).sum(-1)
    assert list(lut) == [0, 1, 2, 3, 64]
    assert list(popcount64(x)) == [0, 1, 2, 3, 64]


def test_phash_identical_and_nearest():
    rng = np.random.default_rng(0)
    a = (rng.random((256, 256)) * 255).astype(np.uint8)
    b = (rng.random((256, 256)) * 255).astype(np.uint8)
    ha = phash(a)
    hb = phash(np.clip(a.astype(int) + 2, 0, 255).astype(np.uint8))
    d, j = nearest_in(np.array([ha], dtype=np.uint64), np.array([phash(b), hb], dtype=np.uint64))
    assert j[0] == 1 and d[0] <= 4


def test_crop_uncrop_roundtrip():
    m = torch.zeros(1, 1, 64, 64)
    m[:, :, 16:48, 8:40] = 1
    theta = mask_bbox_theta(m, margin=0.0)
    x = torch.rand(1, 1, 64, 64)
    crop = torch.nn.functional.grid_sample(x, torch.nn.functional.affine_grid(theta, x.shape, align_corners=False),
                                           align_corners=False)
    back = uncrop(crop, theta, (64, 64))
    inner = back[0, 0, 20:44, 12:36] - x[0, 0, 20:44, 12:36]
    assert inner.abs().mean() < 0.15          # bilinear resampling twice, so not exact
    assert back[0, 0, :10].abs().max() == 0    # outside the box stays empty


def test_classifier_modes_forward():
    x = torch.rand(2, 1, 64, 64)
    m = torch.zeros(2, 1, 64, 64)
    m[:, :, 10:50, 10:50] = 1
    for g in ["none", "crop", "channel", "attention"]:
        model = GuidedClassifier("resnet18", g, 3, pretrained=False)
        out = model(x, m)
        assert out.shape == (2, 3)


def test_metrics_perfect_and_dice():
    y = np.array([0, 1, 2, 0, 1, 2])
    p = np.eye(3)[y] * 0.9 + 0.1 / 3
    r = classification_metrics(y, p)
    assert r["accuracy"] == 1 and r["macro_f1"] == 1 and r["macro_auc"] == 1
    d, i = dice_iou(np.ones((1, 4, 4)), np.ones((1, 4, 4)))
    assert np.isclose(d[0], 1) and np.isclose(i[0], 1)
    pb = paired_bootstrap(y, p, p, "macro_f1", n_boot=50)
    assert pb["diff_b_minus_a"] == 0
