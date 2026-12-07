"""Run the whole study, stage by stage, skipping anything already finished.

Stages (in order):  data  seg  masks  e2  e3  e5  e4  faith  maskabl  cost  e2seeds  report
  data   manifest + 256 px cache + near-duplicate check           (CPU)
  seg    E1  U-Net training, test Dice/IoU                          (GPU)
  masks  predicted lung masks for every image                       (GPU)
  e2     baselines without guidance, 1 seed each                    (GPU)
  e3     guidance ablation none/crop/channel/attention x 3 seeds    (GPU)
  e5     shortcut test: lung-only vs lungs-removed inputs x 3 seeds (GPU)
  e4     Grad-CAM vs ground-truth masks for the e3 runs             (GPU)
  faith  deletion/insertion faithfulness of Grad-CAM, e3 runs        (GPU)
  maskabl test-time ground-truth vs predicted masks, guided e3 runs  (GPU)
  cost   parameters, FLOPs, latency, peak memory                    (GPU)
  e2seeds two more seeds for the other e2 baselines                 (GPU)
  report tables, paired tests, figures                              (CPU)

Every run is a separate process; a crash is written to FAILED.md and the pipeline moves on
(failed experiments are recorded, not hidden). Re-running the same command continues where
it stopped. --hours stops before starting a new run once the time budget is used.

Example (Kaggle):
  python run_pipeline.py --data_root /kaggle/input/covidqu --runs /kaggle/working/runs \
      --cache /tmp/sgcxr_cache --stages data,seg,masks,e2 --hours 11
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

import pandas as pd

E2_BACKBONES = ["resnet50", "densenet121", "efficientnet_b0", "convnext_tiny", "swin_tiny_patch4_window7_224"]
SHORT = {"resnet50": "r50", "densenet121": "d121", "efficientnet_b0": "effb0",
         "convnext_tiny": "cnxt", "swin_tiny_patch4_window7_224": "swint"}
GUIDANCES = ["none", "crop", "channel", "attention"]
SEEDS = [0, 1, 2]
T0 = time.time()


def short(b):
    return SHORT.get(b, b.replace("/", "_"))


def run_name(backbone, guidance, input_mode, seed):
    return f"{short(backbone)}_{guidance}_{input_mode}_s{seed}"


def sh(cmd, a, log_name):
    print("\n$ " + " ".join(cmd), flush=True)
    os.makedirs(os.path.join(a.runs, "logs"), exist_ok=True)
    log = os.path.join(a.runs, "logs", log_name + ".log")
    with open(log, "a") as f:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             cwd=os.path.dirname(os.path.abspath(__file__)))
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
        rc = p.wait()
    if rc != 0:
        with open(os.path.join(a.runs, "FAILED.md"), "a") as f:
            f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} exit {rc}: `{' '.join(cmd)}` (log: logs/{log_name}.log)\n")
        print(f"!! FAILED ({rc}); recorded in FAILED.md", flush=True)
    return rc == 0


def out_of_time(a):
    used = (time.time() - T0) / 3600
    if a.hours and used > a.hours:
        print(f"Time budget used ({used:.2f} h > {a.hours} h). Stopping before the next run.")
        return True
    return False


def cls_run(a, backbone, guidance, input_mode, seed):
    name = run_name(backbone, guidance, input_mode, seed)
    out = os.path.join(a.runs, "cls", name)
    if os.path.exists(os.path.join(out, "metrics.json")) or out_of_time(a):
        return out
    cmd = [sys.executable, "-m", "sgcxr.train_cls", "--cache", a.cache, "--out", out,
           "--backbone", backbone, "--guidance", guidance, "--input_mode", input_mode,
           "--seed", str(seed), "--epochs", str(a.epochs), "--workers", str(a.workers)]
    if a.debug:
        cmd += ["--max_steps", "3", "--no_pretrained", "--bs", "8"]
    sh(cmd, a, name)
    return out


def e3_backbone(a):
    if a.e3_backbone != "auto":
        return a.e3_backbone
    rows = []
    for b in E2_BACKBONES:
        f = os.path.join(a.runs, "cls", run_name(b, "none", "full", 0), "metrics.json")
        if os.path.exists(f):
            import json
            r = json.load(open(f))
            rows.append((round(r["val"]["all"]["macro_f1"], 4), -r["params"], b))   # ties -> fewer parameters
    if not rows:
        raise SystemExit("E3 needs E2 results to choose the backbone on VALIDATION macro-F1 "
                         "(or pass --e3_backbone NAME).")
    best = max(rows)
    with open(os.path.join(a.runs, "E3_BACKBONE.txt"), "w") as f:
        f.write(f"Chosen on validation macro-F1, ties broken by fewer parameters (test not used): {best[2]} ({best[0]:.4f})\n")
        for v, npar, b in sorted(rows, reverse=True):
            f.write(f"  {b}: val macro-F1 {v:.4f}, {-npar / 1e6:.1f} M params\n")
    print(open(os.path.join(a.runs, "E3_BACKBONE.txt")).read())
    return best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--stages", default="data,seg,masks,e2,e3,e5,e4,report")
    ap.add_argument("--resume_from", default="", help="folder with runs/ from an earlier session")
    ap.add_argument("--e3_backbone", default="auto")
    ap.add_argument("--e2_backbones", default=",".join(E2_BACKBONES))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seg_epochs", type=int, default=25)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--hours", type=float, default=0)
    ap.add_argument("--debug", action="store_true", help="tiny runs for smoke tests")
    a = ap.parse_args()
    stages = a.stages.split(",")
    os.makedirs(a.runs, exist_ok=True)
    py = sys.executable

    if a.resume_from and os.path.isdir(a.resume_from):
        print("Copying earlier results from", a.resume_from)
        shutil.copytree(a.resume_from, a.runs, dirs_exist_ok=True)

    # The cache is rebuilt every session (it is large and not saved as output).
    need_cache = any(s in stages for s in ["data", "seg", "masks", "e2", "e3", "e5", "e4", "faith", "maskabl", "e2seeds"])
    if need_cache and not os.path.exists(os.path.join(a.cache, "cache_manifest.csv")):
        data_dir = os.path.join(a.runs, "data")
        sh([py, "-m", "sgcxr.manifest", "--root", a.data_root, "--out", data_dir], a, "manifest")
        sh([py, "-m", "sgcxr.cache", "--manifest", os.path.join(data_dir, "manifest.csv"),
            "--out", a.cache, "--size", "256"], a, "cache")
        sh([py, "-m", "sgcxr.dedup", "--cache", a.cache], a, "dedup")
        for f in ["cache_info.json", "dedup_report.json", "near_dup_pairs.csv", "near_dup_pairs.png", "cache_manifest.csv"]:
            if os.path.exists(os.path.join(a.cache, f)):
                shutil.copy(os.path.join(a.cache, f), data_dir)

    seg_dir = os.path.join(a.runs, "seg_unet")
    if "seg" in stages:
        cmd = [py, "-m", "sgcxr.train_seg", "--cache", a.cache, "--out", seg_dir,
               "--epochs", str(a.seg_epochs), "--workers", str(a.workers)]
        if a.debug:
            cmd += ["--max_steps", "3", "--bs", "8", "--base", "8"]
        sh(cmd, a, "seg_unet")
    needs_masks = any(s in stages for s in ["masks", "e2", "e3", "e5", "e4", "faith", "maskabl", "e2seeds"])
    if needs_masks and not os.path.exists(os.path.join(a.cache, "pred_masks_info.json")):
        if os.path.exists(os.path.join(seg_dir, "best.pt")):
            sh([py, "-m", "sgcxr.predict_masks", "--cache", a.cache, "--seg", seg_dir], a, "predict_masks")
            if os.path.exists(os.path.join(a.cache, "pred_masks_info.json")):
                shutil.copy(os.path.join(a.cache, "pred_masks_info.json"), seg_dir)
        else:
            raise SystemExit("No U-Net checkpoint: run the 'seg' stage first.")

    if "e2" in stages:
        for b in a.e2_backbones.split(","):
            cls_run(a, b, "none", "full", 0)
    bb = None
    if any(s in stages for s in ["e3", "e5", "e4", "faith", "maskabl", "e2seeds"]):
        bb = e3_backbone(a)
        if "e3" in stages:
            for seed in SEEDS:
                for g in GUIDANCES:
                    cls_run(a, bb, g, "full", seed)
        if "e5" in stages:
            for seed in SEEDS:
                for mode in ["lung_only", "nonlung_only"]:
                    cls_run(a, bb, "none", mode, seed)
        if "e4" in stages:
            for seed in SEEDS:
                for g in GUIDANCES:
                    r = os.path.join(a.runs, "cls", run_name(bb, g, "full", seed))
                    if os.path.exists(os.path.join(r, "metrics.json")) and not out_of_time(a):
                        cmd = [py, "-m", "sgcxr.gradcam_eval", "--cache", a.cache, "--run", r]
                        if a.debug:
                            cmd += ["--max_images", "16", "--bs", "8"]
                        sh(cmd, a, "gradcam_" + os.path.basename(r))
        # Session 2 analyses (run on the finished E3 checkpoints; nothing is retrained)
        for stage, module, guids in [("faith", "sgcxr.faithfulness", GUIDANCES),
                                     ("maskabl", "sgcxr.mask_ablation", [g for g in GUIDANCES if g != "none"])]:
            if stage not in stages:
                continue
            for seed in SEEDS:
                for g in guids:
                    r = os.path.join(a.runs, "cls", run_name(bb, g, "full", seed))
                    if os.path.exists(os.path.join(r, "metrics.json")) and not out_of_time(a):
                        cmd = [py, "-m", module, "--cache", a.cache, "--run", r]
                        if a.debug and stage == "faith":
                            cmd += ["--max_images", "16", "--bs", "8"]
                        sh(cmd, a, stage + "_" + os.path.basename(r))
    if "cost" in stages and not out_of_time(a):
        cmd = [py, "-m", "sgcxr.cost", "--out", os.path.join(a.runs, "report", "cost.csv")]
        if a.debug:
            cmd += ["--reps", "2", "--configs", "0,3,6"]
        sh(cmd, a, "cost")
    if "e2seeds" in stages:
        for seed in [1, 2]:
            for b in a.e2_backbones.split(","):
                if b != bb:
                    cls_run(a, b, "none", "full", seed)
    if "report" in stages:
        rep = os.path.join(a.runs, "report")
        sh([py, "-m", "sgcxr.compare", "--runs", os.path.join(a.runs, "cls"), "--out", rep], a, "compare")
        sh([py, "-m", "sgcxr.figures", "--runs", os.path.join(a.runs, "cls"), "--out", os.path.join(rep, "fig")], a, "figures")
        sh([py, "-m", "sgcxr.report_extra", "--runs", os.path.join(a.runs, "cls"), "--out", rep], a, "report_extra")
    print(f"\nDone. Elapsed {(time.time() - T0) / 3600:.2f} h. Results in {a.runs}")


if __name__ == "__main__":
    main()
