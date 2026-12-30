"""Long-budget deep controls for all three backbones (v0.29, plan B).

Reads
  results/deep_long/long60/{model}_{key}_s{seed}_f{fold}.json  (e1, in-domain 5-fold; model in tt, skelgcn, stgcnpp)
  results/deep_long/long60/e2_{model}_{source}_s{seed}.json    (e2, zero-shot; skelgcn, stgcnpp; tt e2 present too)
  OLD/results/oof_e1_{key}_{model}.npz                         (short-budget pooled OOF)
  OLD/results/e2_histgb_{source}.npz                           (primary model raw-label zero-shot)

Writes results/v29_deep_long_gcn.json with, for each model and dataset:
  * long-budget in-domain pooled-OOF metrics (rho, mae, qwk, auc_poor; mean +/- SD over seeds)
  * long-budget in-sample (training-subset) rho over all fold runs
  * short-budget pooled-OOF metrics from the original protocol (for the budget contrast)
  * long-budget zero-shot cells: rho, AUROC(poor), and partial Spearman controlling target item
    (within-item-centred ranks) per seed, mean and SD
plus the same partial statistic for the Temporal Transformer (long budget) and for the
primary Feature + HistGBR raw-label transfer, so every quoted comparison is traceable.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_core as ec  # noqa: E402
import run_deep_long as R  # noqa: E402
from metrics import auroc, spearman  # noqa: E402

RES = Path(__file__).resolve().parent.parent / "results"
LONG = RES / "deep_long" / "long60"
OLD = Path(os.environ.get("V29_OLD_RESULTS", r"C:/Users/Lenovo/WorkBuddy/2026-12-24-01-01-32/results"))  # short-budget OOF archive (optional; missing files are skipped)
SEEDS = [0, 1, 2, 3, 4]


def partial_item(y, p, item):
    """Partial Spearman controlling target item: Pearson on within-item-centred ranks."""
    ry, rp = rankdata(y), rankdata(p)
    yc, pc = np.zeros_like(ry), np.zeros_like(rp)
    for it in np.unique(item):
        m = item == it
        yc[m] = ry[m] - ry[m].mean()
        pc[m] = rp[m] - rp[m].mean()
    return float(np.corrcoef(yc, pc)[0, 1])


def ms(v):
    v = np.asarray(v, float)
    if len(v) == 0:
        return {"per_seed": [], "mean": None, "sd": None, "n": 0}
    return {"per_seed": v.tolist(), "mean": float(v.mean()),
            "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n": int(len(v))}


def metric_set(ds, oofs):
    out = {}
    for k in ("rho", "mae", "rmse", "r2", "qwk", "auc_poor", "auc_high"):
        vals = [float(ec.metric_bundle(ds, oof)[k]) for oof in oofs]
        out[k] = ms(vals)
    return out


def seeds_available(model, key):
    return [s for s in SEEDS if all((LONG / f"{model}_{key}_s{s}_f{f}.json").exists() for f in range(5))]


def indomain(model, key):
    seeds = seeds_available(model, key)
    ds = ec.load_dataset(key)
    n = len(ds["y"])
    oofs, trains = [], []
    for s in seeds:
        oof = np.full(n, np.nan)
        for f in range(5):
            r = json.loads((LONG / f"{model}_{key}_s{s}_f{f}.json").read_text(encoding="utf-8"))
            oof[np.asarray(r["test_idx"], int)] = np.asarray(r["pred"], float)
            trains.append(r["train_rho"])
        assert np.isfinite(oof).all()
        oofs.append(oof)
    d = {"seeds": seeds, **metric_set(ds, oofs), "train_rho": ms(trains)}
    return d


def short_budget(model, key):
    p = OLD / f"oof_e1_{key}_{model}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    oof = z["oof"] if "oof" in z.files else z[z.files[0]]
    ds = ec.load_dataset(key)
    return {"n_seeds": int(oof.shape[0]), **metric_set(ds, [oof[i] for i in range(oof.shape[0])])}


def transfer(model):
    dt = {k: ec.load_dataset(k) for k in R.SOURCES}
    dt01 = {k: R.load_full_ds(k) for k in R.SOURCES}
    e2seeds = [s for s in SEEDS if (LONG / f"e2_{model}_fms_front_s{s}.json").exists()]
    out = {"seeds": e2seeds, "cells": {}}
    for src in R.SOURCES:
        for tgt in R.SOURCES:
            if src == tgt:
                continue
            rs, au, pa = [], [], []
            for s in e2seeds:
                r = json.loads((LONG / f"e2_{model}_{src}_s{s}.json").read_text(encoding="utf-8"))
                p = np.asarray(r["preds"][tgt], float)
                assert len(p) == len(dt[tgt]["poor"])
                rs.append(float(spearman(dt01[tgt]["y01"], p)))
                au.append(float(auroc(dt[tgt]["poor"], -p)))
                pa.append(partial_item(dt01[tgt]["y01"], p, dt[tgt]["item"]))
            out["cells"][f"{src}->{tgt}"] = {"rho": ms(rs), "auc": ms(au), "partial_item": ms(pa)}
    return out


def histgb_transfer():
    dt = {k: ec.load_dataset(k) for k in R.SOURCES}
    out = {}
    for src in R.SOURCES:
        p = OLD / f"e2_histgb_{src}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        for tgt in R.SOURCES:
            if tgt == src or f"pred_{tgt}" not in z.files:
                continue
            pred = ec.rankavg_score(z[f"pred_{tgt}"]) if hasattr(ec, "rankavg_score") else z[f"pred_{tgt}"].mean(0)
            out[f"{src}->{tgt}"] = {
                "rho": float(spearman(dt[tgt]["y01"], pred)),
                "partial_item": partial_item(dt[tgt]["y01"], pred, dt[tgt]["item"]),
            }
    return out


def main():
    out = {"seeds": SEEDS, "models": {}, "histgb_transfer": histgb_transfer()}
    for m in ("tt", "skelgcn", "stgcnpp"):
        rec = {"indomain": {}, "short": {}, "transfer": None}
        for key in ("fms_front", "kimore"):
            if seeds_available(m, key):
                rec["indomain"][key] = indomain(m, key)
            s = short_budget(m, key)
            if s:
                rec["short"][key] = s
        rec["delta_rho"] = {}
        for key in ("fms_front", "kimore"):
            if key in rec["indomain"] and key in rec["short"]:
                rec["delta_rho"][key] = float(rec["indomain"][key]["rho"]["mean"]
                                              - rec["short"][key]["rho"]["mean"])
        if [s for s in SEEDS if (LONG / f"e2_{m}_fms_front_s{s}.json").exists()]:
            rec["transfer"] = transfer(m)
        out["models"][m] = rec
    (RES / "v29_deep_long_gcn.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    for m in ("tt", "skelgcn", "stgcnpp"):
        for key in ("fms_front", "kimore"):
            d = out["models"][m]["indomain"].get(key)
            if d:
                print(f"{m:8s} {key:10s} long rho {d['rho']['mean']:.3f}±{d['rho']['sd']:.3f} "
                      f"auc {d['auc_poor']['mean']:.3f} mae {d['mae']['mean']:.3f} qwk {d['qwk']['mean']:.3f} "
                      f"train {d['train_rho']['mean']:.3f} seeds {d['seeds']}")
        tr = out["models"][m]["transfer"]
        if tr:
            for cell, v in tr["cells"].items():
                print(f"{m:8s} {cell:24s} rho {v['rho']['mean']:+.3f}±{v['rho']['sd']:.3f} "
                      f"auc {v['auc']['mean']:.3f} partial {v['partial_item']['mean']:+.3f}")


if __name__ == "__main__":
    main()
