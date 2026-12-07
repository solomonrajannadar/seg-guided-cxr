"""Compute cost: parameters, FLOPs, latency and peak GPU memory for every model in the study.

FLOPs are counted with torch.utils.flop_counter at batch 1 and 256x256 input
(MACs = FLOPs / 2). Latency: mean of 50 timed passes after 10 warm-up passes, with CUDA
synchronisation, mixed precision as in evaluation. Peak memory: torch.cuda.max_memory_allocated
during one inference batch of 64 and one training step of batch 32.
Untrained weights are used: cost does not depend on the weight values.

Usage:
  python -m sgcxr.cost --out runs/report/cost.csv
"""
import argparse
import os
import time

import pandas as pd
import torch

from .classifier import GuidedClassifier, count_params
from .common import env_info, get_device, save_json
from .unet import UNet

CONFIGS = [("unet", "-")] + [(b, "none") for b in
           ["resnet50", "densenet121", "efficientnet_b0", "convnext_tiny", "swin_tiny_patch4_window7_224"]] + \
          [("efficientnet_b0", g) for g in ["crop", "channel", "attention"]]


def build(name, guidance):
    if name == "unet":
        return UNet(1, 1, 32)
    return GuidedClassifier(name, guidance, 3, pretrained=False)


def call(model, x, m):
    return model(x) if isinstance(model, UNet) else model(x, m)


def flops(model, x, m):
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            call(model, x, m)
    return fc.get_total_flops()


def latency(model, x, m, dev, amp, reps=50):
    with torch.no_grad(), torch.autocast(dev.type, enabled=amp):
        for _ in range(10):
            call(model, x, m)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(reps):
            call(model, x, m)
        if dev.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1000


def peak_mem(fn, dev):
    if dev.type != "cuda":
        return float("nan")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2 ** 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--configs", default="", help="debug: comma list of indices")
    a = ap.parse_args()
    if os.path.exists(a.out):
        print("Already done:", a.out)
        return
    dev = get_device()
    amp = dev.type == "cuda"
    cfgs = CONFIGS if not a.configs else [CONFIGS[int(i)] for i in a.configs.split(",")]
    rows = []
    for name, g in cfgs:
        model = build(name, g).to(dev).eval()
        s = a.size
        x1, m1 = torch.rand(1, 1, s, s, device=dev), (torch.rand(1, 1, s, s, device=dev) > 0.5).float()
        x64, m64 = torch.rand(64, 1, s, s, device=dev), (torch.rand(64, 1, s, s, device=dev) > 0.5).float()
        fl = flops(model.float(), x1, m1)
        row = {"model": name, "guidance": g, "params_M": count_params(model) / 1e6,
               "GFLOPs_per_image": fl / 1e9, "GMACs_per_image": fl / 2e9,
               "latency_ms_bs1": latency(model, x1, m1, dev, amp, a.reps),
               "latency_ms_per_image_bs64": latency(model, x64, m64, dev, amp, max(5, a.reps // 5)) / 64}

        def infer():
            with torch.no_grad(), torch.autocast(dev.type, enabled=amp):
                call(model, x64, m64)

        def train_step():
            model.train()
            opt = torch.optim.AdamW(model.parameters(), 1e-4)
            xb, mb = x64[:32], m64[:32]
            with torch.autocast(dev.type, enabled=amp):
                out = call(model, xb, mb)
                loss = out.float().mean()
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            model.eval()

        row["peak_mem_MB_infer_bs64"] = peak_mem(infer, dev)
        row["peak_mem_MB_train_bs32"] = peak_mem(train_step, dev)
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        del model
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    save_json({"env": env_info(), "size": a.size, "reps": a.reps}, a.out.replace(".csv", "_env.json"))


if __name__ == "__main__":
    main()
