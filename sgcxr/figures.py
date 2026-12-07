"""Figures drawn only from saved run files (history.csv, *_preds.csv).

Usage:
  python -m sgcxr.figures --run runs/cls/effb0_none_s0          # one run
  python -m sgcxr.figures --runs runs/cls --out runs/report/fig  # every run
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from .common import CLASSES

plt.rcParams.update({"font.family": "serif", "font.size": 8})


def confusion(df, ax):
    k = len(CLASSES)
    cm = np.zeros((k, k), int)
    for t, p in zip(df.label, df.pred):
        cm[t, p] += 1
    norm = cm / cm.sum(1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(k):
        for j in range(k):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.1%}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.6 else "black", fontsize=7)
    ax.set_xticks(range(k), CLASSES, rotation=20)
    ax.set_yticks(range(k), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")


def roc(df, ax):
    for c, n in enumerate(CLASSES):
        f, t, _ = roc_curve((df.label == c).astype(int), df[f"p_{n}"])
        ax.plot(f, t, lw=1.2, label=n)
    ax.plot([0, 1], [0, 1], "k:", lw=0.7)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(frameon=False, fontsize=7)


def reliability(df, ax, bins=15):
    p = df[[f"p_{n}" for n in CLASSES]].to_numpy()
    conf, ok = p.max(1), p.argmax(1) == df.label.to_numpy()
    e = np.linspace(0, 1, bins + 1)
    xs, ys, ns = [], [], []
    for lo, hi in zip(e[:-1], e[1:]):
        s = (conf > lo) & (conf <= hi)
        if s.any():
            xs.append(conf[s].mean()); ys.append(ok[s].mean()); ns.append(s.sum())
    ax.plot([0, 1], [0, 1], "k:", lw=0.7)
    ax.plot(xs, ys, "o-", ms=3, lw=1)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")


def curves(h, ax):
    ax.plot(h.epoch, h.train_loss, label="train loss")
    ax.plot(h.epoch, h.val_loss, label="val loss")
    ax2 = ax.twinx()
    ax2.plot(h.epoch, h.val_macro_f1, "g--", label="val macro-F1")
    ax2.set_ylabel("val macro-F1")
    ax.set_xlabel("Epoch")
    ax.legend(frameon=False, fontsize=7, loc="upper center")


def run_figure(run, out=None):
    out = out or run
    os.makedirs(out, exist_ok=True)
    name = os.path.basename(run.rstrip("/"))
    df = pd.read_csv(os.path.join(run, "test_preds.csv"))
    h = pd.read_csv(os.path.join(run, "history.csv"))
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.2))
    curves(h, ax[0]); ax[0].set_title("Training (train/val only)")
    confusion(df, ax[1]); ax[1].set_title("Test confusion matrix")
    roc(df, ax[2]); ax[2].set_title("Test ROC (one-vs-rest)")
    reliability(df, ax[3]); ax[3].set_title("Test reliability")
    fig.suptitle(name)
    fig.tight_layout()
    p = os.path.join(out, f"{name}_summary.png")
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--runs")
    ap.add_argument("--out")
    a = ap.parse_args()
    runs = [a.run] if a.run else [os.path.dirname(p) for p in sorted(glob.glob(os.path.join(a.runs, "*", "metrics.json")))]
    for r in runs:
        print(run_figure(r, a.out))


if __name__ == "__main__":
    main()
