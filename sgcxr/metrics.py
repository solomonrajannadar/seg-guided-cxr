"""Classification and segmentation metrics, bootstrap confidence intervals, paired tests.

Resampling unit: the image. COVID-QU-Ex has no patient IDs, so patient-level resampling
is impossible; if the same patient has several images the intervals will be somewhat
too narrow. This limitation must be stated wherever the intervals are reported.
"""
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from .common import CLASSES


def ece(y, prob, n_bins=15):
    conf = prob.max(1)
    pred = prob.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            e += sel.mean() * abs(acc[sel].mean() - conf[sel].mean())
    return float(e)


def classification_metrics(y, prob):
    y = np.asarray(y)
    prob = np.asarray(prob, dtype=np.float64)
    k = prob.shape[1]
    pred = prob.argmax(1)
    cm = confusion_matrix(y, pred, labels=list(range(k)))
    out = {"n": int(len(y)),
           "accuracy": float((pred == y).mean()),
           "macro_f1": float(f1_score(y, pred, average="macro", labels=list(range(k)), zero_division=0)),
           "ece": ece(y, prob),
           "nll": float(-np.log(np.clip(prob[np.arange(len(y)), y], 1e-12, 1)).mean()),
           "brier": float(((prob - np.eye(k)[y]) ** 2).sum(1).mean()),
           "confusion_matrix": cm.tolist()}
    aucs = []
    for c in range(k):
        tp = cm[c, c]
        fn = cm[c].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        yc = (y == c).astype(int)
        auc = float(roc_auc_score(yc, prob[:, c])) if 0 < yc.sum() < len(yc) else float("nan")
        aucs.append(auc)
        out[f"{CLASSES[c]}"] = {
            "sensitivity": float(tp / max(tp + fn, 1)),
            "specificity": float(tn / max(tn + fp, 1)),
            "precision": float(tp / max(tp + fp, 1)),
            "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
            "auc_ovr": auc}
    out["macro_auc"] = float(np.nanmean(aucs))
    return out


SCALAR_METRICS = {
    "accuracy": lambda y, p: float((p.argmax(1) == y).mean()),
    "macro_f1": lambda y, p: float(f1_score(y, p.argmax(1), average="macro",
                                            labels=list(range(p.shape[1])), zero_division=0)),
    "macro_auc": lambda y, p: float(np.nanmean([roc_auc_score((y == c).astype(int), p[:, c])
                                                for c in range(p.shape[1]) if 0 < (y == c).sum() < len(y)])),
    "ece": ece,
}


def bootstrap_ci(y, prob, metrics=("accuracy", "macro_f1", "macro_auc", "ece"), n_boot=2000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    prob = np.asarray(prob)
    n = len(y)
    res = {}
    draws = {k: [] for k in metrics}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        for k in metrics:
            draws[k].append(SCALAR_METRICS[k](y[i], prob[i]))
    for k in metrics:
        d = np.asarray(draws[k])
        res[k] = {"point": SCALAR_METRICS[k](y, prob),
                  "ci_low": float(np.nanpercentile(d, 100 * alpha / 2)),
                  "ci_high": float(np.nanpercentile(d, 100 * (1 - alpha / 2)))}
    return res


def paired_bootstrap(y, prob_a, prob_b, metric="macro_f1", n_boot=2000, seed=0):
    """Difference B - A on the same images. Two-sided p from the bootstrap distribution."""
    rng = np.random.default_rng(seed)
    f = SCALAR_METRICS[metric]
    y = np.asarray(y)
    n = len(y)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        diffs[b] = f(y[i], prob_b[i]) - f(y[i], prob_a[i])
    point = f(y, prob_b) - f(y, prob_a)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"metric": metric, "diff_b_minus_a": float(point),
            "ci_low": float(np.percentile(diffs, 2.5)), "ci_high": float(np.percentile(diffs, 97.5)),
            "p_two_sided": float(min(1.0, p))}


def mcnemar(y, pred_a, pred_b):
    from scipy.stats import binomtest
    a_ok, b_ok = pred_a == y, pred_b == y
    n01 = int((a_ok & ~b_ok).sum())
    n10 = int((~a_ok & b_ok).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"a_right_b_wrong": n01, "a_wrong_b_right": n10, "p_exact": float(p)}


def dice_iou(pred, gt, eps=1e-7):
    """Per-image Dice and IoU for binary arrays (N,H,W). Empty-vs-empty counts as 1."""
    pred = pred.reshape(len(pred), -1).astype(bool)
    gt = gt.reshape(len(gt), -1).astype(bool)
    inter = (pred & gt).sum(1)
    ps, gs = pred.sum(1), gt.sum(1)
    union = (pred | gt).sum(1)
    both_empty = (ps + gs) == 0
    dice = np.where(both_empty, 1.0, 2 * inter / (ps + gs + eps))
    iou = np.where(both_empty, 1.0, inter / (union + eps))
    return dice, iou


def mean_ci(values, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)]
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "ci_low": float(np.percentile(bs, 2.5)), "ci_high": float(np.percentile(bs, 97.5)), "n": int(len(v))}
