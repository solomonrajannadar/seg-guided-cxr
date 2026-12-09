"""Revision analyses, computed only from the files saved by the Kaggle runs (no retraining).

Every number in the revised manuscript comes from here (OUT/*.csv, OUT/*.json).
BUNDLE: the unpacked revision bundle (revision/files/runs/..., revision/files/external/...).
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, roc_auc_score

CLASSES = ["COVID-19", "Non-COVID", "Normal"]
G = ["none", "crop", "channel", "attention"]
RNG = np.random.default_rng(20261207)
NB = 2000


def ece(y, prob, n_bins=15):                      # identical to sgcxr.metrics.ece
    conf = prob.max(1); pred = prob.argmax(1); acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def macro_auc(y, prob):
    return float(np.mean([roc_auc_score((y == c).astype(int), prob[:, c]) for c in range(prob.shape[1])]))


def metrics(y, prob):
    pred = prob.argmax(1)
    out = {"accuracy": float((pred == y).mean()), "macro_f1": float(f1_score(y, pred, average="macro")),
           "macro_auc": macro_auc(y, prob), "ece": ece(y, prob)}
    for c, n in enumerate(CLASSES):
        out[f"sens_{n}"] = float((pred[y == c] == c).mean())
        out[f"spec_{n}"] = float((pred[y != c] != c).mean())
    return out


def load_runs(root):
    runs = {}
    for d in sorted(glob.glob(os.path.join(root, "cls", "*"))):
        f = os.path.join(d, "test_preds.csv")
        if not os.path.exists(f):
            continue
        name = os.path.basename(d)
        bb, g, mode, s = name.rsplit("_", 3)[0], *name.rsplit("_", 3)[1:]
        mt = json.load(open(os.path.join(d, "metrics.json"))) if os.path.exists(os.path.join(d, "metrics.json")) else {}
        cfg = mt.get("config", {})
        runs[name] = {"dir": d, "backbone": cfg.get("backbone", bb), "guidance": cfg.get("guidance", g),
                      "input_mode": cfg.get("input_mode", mode), "seed": int(cfg.get("seed", s.lstrip("s"))),
                      "test": pd.read_csv(f), "val": pd.read_csv(os.path.join(d, "val_preds.csv")),
                      "metrics": mt,
                      "hist": pd.read_csv(os.path.join(d, "history.csv")) if os.path.exists(os.path.join(d, "history.csv")) else None}
    return runs


def probs(df):
    return df[[f"p_{c}" for c in CLASSES]].to_numpy()


def two_level_diff(Ya, Pa_list, Pb_list, fn, nb=NB, paired_seeds=True):
    """Bootstrap of mean_over_seeds(fn(b)) - mean_over_seeds(fn(a)) resampling seeds AND images.
    Pa_list/Pb_list: per-seed probability arrays over the same images. If paired_seeds, seed k of
    a is paired with seed k of b (same seed index resampled for both)."""
    n, k = len(Ya), len(Pa_list)
    point = np.mean([fn(Ya, p) for p in Pb_list]) - np.mean([fn(Ya, p) for p in Pa_list])
    bs = np.empty(nb)
    for b in range(nb):
        i = RNG.integers(0, n, n)
        sa = RNG.integers(0, k, k)
        sb = sa if paired_seeds else RNG.integers(0, len(Pb_list), len(Pb_list))
        bs[b] = np.mean([fn(Ya[i], Pb_list[j][i]) for j in sb]) - np.mean([fn(Ya[i], Pa_list[j][i]) for j in sa])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
    return float(point), float(lo), float(hi), p


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def clopper_pearson(k, n, a=0.05):
    lo = stats.beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def main(BUNDLE, OUT):
    os.makedirs(OUT, exist_ok=True)
    R = os.path.join(BUNDLE, "files", "runs")
    runs = load_runs(R)
    rep = {"n_runs": len(runs)}

    # ---------- 1. one table of every run, recomputed from the saved predictions
    rows = []
    for name, r in runs.items():
        y = r["test"].label.to_numpy(); m = metrics(y, probs(r["test"]))
        yv = r["val"].label.to_numpy(); mv = metrics(yv, probs(r["val"]))
        h = r["hist"]
        rows.append({"run": name, "backbone": r["backbone"], "guidance": r["guidance"], "input_mode": r["input_mode"],
                     "seed": r["seed"], "selected_epoch": r["metrics"].get("selected_epoch"),
                     "epochs_run": r["metrics"].get("epochs_run"), "train_minutes": r["metrics"].get("train_minutes"),
                     "attention_b": r["metrics"].get("attention_b_final"),
                     **{f"val_{k}": v for k, v in mv.items()}, **{f"test_{k}": v for k, v in m.items()}})
    allr = pd.DataFrame(rows); allr.to_csv(os.path.join(OUT, "runs_recomputed.csv"), index=False)
    env = {n: r["metrics"].get("env") for n, r in runs.items() if r["metrics"].get("env")}
    json.dump(next(iter(env.values())) if env else {}, open(os.path.join(OUT, "env_example.json"), "w"), indent=2)
    json.dump(sorted({json.dumps(v, sort_keys=True) for v in env.values()}), open(os.path.join(OUT, "env_all.json"), "w"), indent=2)

    # ---------- 2. training curves (E3 runs) and attention b trajectory
    hist = []
    for name, r in runs.items():
        if r["hist"] is not None:
            h = r["hist"].copy(); h["run"] = name; h["guidance"] = r["guidance"]; h["seed"] = r["seed"]
            h["backbone"] = r["backbone"]; h["input_mode"] = r["input_mode"]; hist.append(h)
    hist = pd.concat(hist); hist.to_csv(os.path.join(OUT, "histories.csv"), index=False)

    # ---------- 3. internal paired comparisons with seed variance (EfficientNet-B0, full input)
    e3 = {g: sorted([n for n, r in runs.items() if r["backbone"] == "efficientnet_b0" and r["guidance"] == g
                     and r["input_mode"] == "full"], key=lambda n: runs[n]["seed"]) for g in G}
    y = runs[e3["none"][0]]["test"].label.to_numpy()
    ids0 = runs[e3["none"][0]]["test"].image_id.to_numpy()
    for g in G:
        for n in e3[g]:
            assert (runs[n]["test"].image_id.to_numpy() == ids0).all(), n
    P = {g: [probs(runs[n]["test"]) for n in e3[g]] for g in G}
    f1 = lambda yy, p: f1_score(yy, p.argmax(1), average="macro")
    eceF = lambda yy, p: ece(yy, p)
    comp = []
    for g in G[1:]:
        d, lo, hi, p = two_level_diff(y, P["none"], P[g], f1)
        per_seed = [f1(y, P[g][k]) - f1(y, P["none"][k]) for k in range(len(P[g]))]
        t = stats.ttest_1samp(per_seed, 0.0)
        de, loe, hie, pe = two_level_diff(y, P["none"], P[g], eceF)
        comp.append({"guidance": g, "d_macro_f1": d, "ci_lo": lo, "ci_hi": hi, "p_two_level": p,
                     "per_seed": per_seed, "t_p_per_seed": float(t.pvalue),
                     "d_ece": de, "ece_ci_lo": loe, "ece_ci_hi": hie, "p_ece": pe})
    comp = pd.DataFrame(comp)
    comp["p_two_level_holm"] = holm(comp.p_two_level); comp["p_ece_holm"] = holm(comp.p_ece)
    comp.to_csv(os.path.join(OUT, "internal_pooled_vs_none.csv"), index=False)

    # ---------- 4. validation vs test gap and source composition
    src = None
    sa = os.path.join(BUNDLE, "source_audit_per_image.csv")
    if os.path.exists(sa):
        src = pd.read_csv(sa)
        def origin(r):
            f = str(r.fname)
            if r.paediatric_kermany:
                return "Kermany (paediatric)"
            if f.startswith("sub-S"):
                return "BIMCV-style name"
            if f.lower().startswith("covid"):
                return "covid_N name"
            return "other"
        src["origin"] = src.apply(origin, axis=1)
        comp_tab = src.groupby(["split", "class_name", "origin"]).size().unstack(fill_value=0)
        comp_tab.to_csv(os.path.join(OUT, "source_composition.csv"))
        ped = json.load(open(os.path.join(BUNDLE, "source_audit.json")))
        json.dump(ped, open(os.path.join(OUT, "source_audit.json"), "w"), indent=2)
        # test-time exclusion of paediatric images
        pmap = dict(zip(src.image_id, src.paediatric_kermany))
        ex = []
        for name, r in runs.items():
            for split in ["val", "test"]:
                df = r[split]; keep = ~df.image_id.map(pmap).fillna(False).astype(bool).to_numpy()
                yy = df.label.to_numpy(); pp = probs(df)
                ex.append({"run": name, "backbone": r["backbone"], "guidance": r["guidance"], "input_mode": r["input_mode"],
                           "seed": r["seed"], "split": split, "n_all": len(df), "n_adult_only": int(keep.sum()),
                           "macro_f1_all": f1(yy, pp), "macro_f1_without_paediatric": f1(yy[keep], pp[keep]),
                           "acc_paediatric": float((pp[~keep].argmax(1) == yy[~keep]).mean()) if (~keep).any() else np.nan,
                           "acc_adult": float((pp[keep].argmax(1) == yy[keep]).mean())})
        pd.DataFrame(ex).to_csv(os.path.join(OUT, "paediatric_exclusion.csv"), index=False)

    # ---------- 5. Grad-CAM: lung energy references, off-lung energy, paired tests
    gc = []
    for g in G:
        for n in e3[g]:
            f = os.path.join(runs[n]["dir"], "gradcam_per_image.csv")
            if os.path.exists(f):
                d = pd.read_csv(f); d["run"] = n; d["guidance"] = g; d["seed"] = runs[n]["seed"]; gc.append(d)
    if gc:
        gc = pd.concat(gc)
        crop_ref = os.path.join(BUNDLE, "crop_box_reference.csv")
        cr = pd.read_csv(crop_ref) if os.path.exists(crop_ref) else None
        rows = []
        for g in G:
            d = gc[gc.guidance == g]
            per = d.groupby("run").agg(lung_energy=("lung_energy", "mean"),
                                       offlung_gt50=("lung_energy", lambda v: float((v < 0.5).mean())))
            rows.append({"guidance": g, "lung_energy_mean": per.lung_energy.mean(), "lung_energy_sd": per.lung_energy.std(ddof=1),
                         "offlung_majority_frac_mean": per.offlung_gt50.mean(), "offlung_majority_frac_sd": per.offlung_gt50.std(ddof=1)})
        le = pd.DataFrame(rows)
        le["uniform_image_reference"] = gc.groupby("run").lung_area.mean().mean()
        if cr is not None:
            le["uniform_in_crop_box_reference"] = cr.lung_frac_in_box.mean()
        le.to_csv(os.path.join(OUT, "lung_energy_references.csv"), index=False)
        gc.groupby(["guidance", "label"]).lung_energy.mean().unstack().to_csv(os.path.join(OUT, "lung_energy_by_class.csv"))

    # ---------- 6. faithfulness: per-image paired tests with seed variance
    fa = []
    for g in G:
        for n in e3[g]:
            f = os.path.join(runs[n]["dir"], "faithfulness_per_image.csv")
            if os.path.exists(f):
                d = pd.read_csv(f); d["run"] = n; d["guidance"] = g; d["seed"] = runs[n]["seed"]; fa.append(d)
    if fa:
        fa = pd.concat(fa)
        def lvl2(a_runs, b_runs, col_a, col_b):
            A = [fa[fa.run == r].sort_values("image_id")[col_a].to_numpy() for r in a_runs]
            B = [fa[fa.run == r].sort_values("image_id")[col_b].to_numpy() for r in b_runs]
            n = len(A[0]); pt = np.mean([b.mean() for b in B]) - np.mean([a.mean() for a in A]); bs = np.empty(NB)
            for b in range(NB):
                i = RNG.integers(0, n, n); s = RNG.integers(0, len(A), len(A))
                bs[b] = np.mean([B[j][i].mean() for j in s]) - np.mean([A[j][i].mean() for j in s])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            return float(pt), float(lo), float(hi), float(min(1, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
        fr = []
        for ga, gb in [("none", "crop"), ("none", "channel"), ("none", "attention"), ("crop", "channel"),
                       ("channel", "attention"), ("crop", "attention")]:
            for metric in ["cam_ins_auc", "cam_del_auc"]:
                pt, lo, hi, p = lvl2(e3[ga], e3[gb], metric, metric)
                fr.append({"a": ga, "b": gb, "metric": metric, "diff_b_minus_a": pt, "ci_lo": lo, "ci_hi": hi, "p": p})
        for g in G:
            for metric, ref in [("cam_ins_auc", "random_ins_auc"), ("cam_del_auc", "random_del_auc"),
                                ("cam_ins_auc", "lung_ins_auc")]:
                pt, lo, hi, p = lvl2(e3[g], e3[g], ref, metric)
                fr.append({"a": f"{g}:{ref}", "b": f"{g}:{metric}", "metric": metric, "diff_b_minus_a": pt,
                           "ci_lo": lo, "ci_hi": hi, "p": p})
        fr = pd.DataFrame(fr); fr["p_holm"] = holm(fr.p); fr.to_csv(os.path.join(OUT, "faithfulness_tests.csv"), index=False)
        fa.groupby(["guidance", "run"])[[c for c in fa.columns if c.endswith("_auc")]].mean().to_csv(os.path.join(OUT, "faithfulness_by_run.csv"))
    curves = {}
    for g in G:
        for n in e3[g]:
            f = os.path.join(runs[n]["dir"], "faithfulness.json")
            if os.path.exists(f):
                curves[n] = json.load(open(f))
    json.dump(curves, open(os.path.join(OUT, "faithfulness_curves.json"), "w"))

    # ---------- 7. external: seed-aware CIs, operating points, calibration, binomial CIs
    E = os.path.join(BUNDLE, "files", "external")
    pdir = glob.glob(os.path.join(E, "**", "preds"), recursive=True)
    if pdir:
        pdir = pdir[0]
        ep = {os.path.basename(f)[:-4]: pd.read_csv(f) for f in glob.glob(os.path.join(pdir, "*.csv"))}
        def ext_runs(bb, g, mode="full"):
            return sorted([n for n in ep if n.startswith({"efficientnet_b0": "effb0", "convnext_tiny": "cnxt", "resnet50": "r50",
                                                          "densenet121": "d121", "swin_tiny_patch4_window7_224": "swint"}[bb] + f"_{g}_{mode}_s")])
        any_df = next(iter(ep.values())); ye = any_df.covid.to_numpy()
        aucF = lambda yy, p: roc_auc_score(yy, p[:, 0])
        def strat_two_level(A, B, nb=NB):
            pos, neg = np.where(ye == 1)[0], np.where(ye == 0)[0]
            pt = np.mean([aucF(ye, b) for b in B]) - np.mean([aucF(ye, a) for a in A]); bs = np.empty(nb)
            for b in range(nb):
                i = np.concatenate([RNG.choice(pos, len(pos)), RNG.choice(neg, len(neg))])
                sa = RNG.integers(0, len(A), len(A)); sb = RNG.integers(0, len(B), len(B))
                bs[b] = np.mean([aucF(ye[i], B[j][i]) for j in sb]) - np.mean([aucF(ye[i], A[j][i]) for j in sa])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            return float(pt), float(lo), float(hi), float(min(1, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
        PE = lambda names: [probs(ep[n]) for n in names]
        xr = []
        base = PE(ext_runs("efficientnet_b0", "none"))
        for g in G[1:]:
            pt, lo, hi, p = strat_two_level(base, PE(ext_runs("efficientnet_b0", g)))
            xr.append({"comparison": f"{g} - none", "auc_diff": pt, "ci_lo": lo, "ci_hi": hi, "p": p})
        for mode in ["lung_only", "nonlung_only"]:
            pt, lo, hi, p = strat_two_level(base, PE(ext_runs("efficientnet_b0", "none", mode)))
            xr.append({"comparison": f"{mode} - full (unguided)", "auc_diff": pt, "ci_lo": lo, "ci_hi": hi, "p": p})
        pt, lo, hi, p = strat_two_level(PE(ext_runs("efficientnet_b0", "none", "lung_only")), PE(ext_runs("efficientnet_b0", "crop")))
        xr.append({"comparison": "crop - lungs only (masked, unscaled)", "auc_diff": pt, "ci_lo": lo, "ci_hi": hi, "p": p})
        xr = pd.DataFrame(xr); xr["p_holm"] = holm(xr.p); xr.to_csv(os.path.join(OUT, "external_two_level.csv"), index=False)

        # operating points: threshold-free sensitivity at fixed specificity; plus threshold set on INTERNAL validation
        op = []
        for n, df in ep.items():
            if n not in runs:
                continue
            p = df["p_COVID-19"].to_numpy()
            fpr_t = {}
            neg = p[ye == 0]; pos = p[ye == 1]
            for spec in [0.8, 0.9, 0.95]:
                thr = np.quantile(neg, spec)
                fpr_t[spec] = float((pos > thr).mean())
            v = runs[n]["val"]; yv = (v.label == 0).to_numpy().astype(int); pv = v["p_COVID-19"].to_numpy()
            # threshold on internal validation for 95 % specificity
            thr_v = np.quantile(pv[yv == 0], 0.95)
            brier = float(np.mean((p - ye) ** 2))
            bins = np.linspace(0, 1, 11); e = 0.0
            for lo_, hi_ in zip(bins[:-1], bins[1:]):
                m = (p > lo_) & (p <= hi_)
                if m.any():
                    e += m.mean() * abs(ye[m].mean() - p[m].mean())
            op.append({"run": n, "backbone": runs[n]["backbone"], "guidance": runs[n]["guidance"], "input_mode": runs[n]["input_mode"],
                       "seed": runs[n]["seed"], **{f"sens_at_spec_{int(s*100)}": v for s, v in fpr_t.items()},
                       "valthr95_sens": float((pos > thr_v).mean()), "valthr95_spec": float((neg <= thr_v).mean()),
                       "brier_covid": brier, "ece10_covid": float(e), "mean_p_covid_neg": float(neg.mean())})
        pd.DataFrame(op).to_csv(os.path.join(OUT, "external_operating_points.csv"), index=False)

        # per-grade sensitivity with exact CIs (seed-pooled counts over the n images of one grade)
        sv = []
        for g in G:
            names = ext_runs("efficientnet_b0", g)
            for grade in ["NORMAL-PCR+", "MILD", "MODERATE", "SEVERE"]:
                m = (any_df.severity == grade).to_numpy()
                k_seeds = [int((ep[n].pred.to_numpy()[m] == 0).sum()) for n in names]
                n_img = int(m.sum())
                ci_seed = [clopper_pearson(k, n_img) for k in k_seeds]
                sv.append({"guidance": g, "grade": grade, "n": n_img, "sens_mean": float(np.mean(k_seeds) / n_img),
                           "sens_sd": float(np.std(np.array(k_seeds) / n_img, ddof=1)),
                           "cp_lo_min": min(c[0] for c in ci_seed), "cp_hi_max": max(c[1] for c in ci_seed)})
            negm = (ye == 0)
            k_seeds = [int((ep[n].pred.to_numpy()[negm] != 0).sum()) for n in names]
            ci_seed = [clopper_pearson(k, int(negm.sum())) for k in k_seeds]
            sv.append({"guidance": g, "grade": "negatives (specificity)", "n": int(negm.sum()),
                       "sens_mean": float(np.mean(k_seeds) / negm.sum()), "sens_sd": float(np.std(np.array(k_seeds) / negm.sum(), ddof=1)),
                       "cp_lo_min": min(c[0] for c in ci_seed), "cp_hi_max": max(c[1] for c in ci_seed)})
        # seed-ensemble: average class probabilities over seeds, one prediction per image, exact CI on that
        for r in sv:
            names = ext_runs("efficientnet_b0", r["guidance"])
            pe = np.mean([probs(ep[n]) for n in names], axis=0).argmax(1)
            m = (ye == 0) if r["grade"].startswith("negatives") else (any_df.severity == r["grade"]).to_numpy()
            k = int(((pe[m] != 0) if r["grade"].startswith("negatives") else (pe[m] == 0)).sum())
            r["ens_k"] = k; r["ens_rate"] = k / r["n"]
            r["ens_cp_lo"], r["ens_cp_hi"] = clopper_pearson(k, r["n"])
            r["n_seeds"] = len(names)
        pd.DataFrame(sv).to_csv(os.path.join(OUT, "external_severity_ci.csv"), index=False)

    json.dump(rep, open(os.path.join(OUT, "report.json"), "w"), indent=2)
    print("done", OUT)
