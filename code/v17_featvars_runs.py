"""v0.17 feature-variant sensitivity for the primary model (review M2/M9).

Fixed-hyperparameter protocol of the joint-layout sensitivity (Ridge alpha = 100 /
HistGBR defaults; 5 seeds x 5 subject-grouped folds in-domain; 5 full-source fits for
zero-shot transfer). Variants: orig184, seg184 (single segment-level scale),
noenergy181 (no dynamic dims), shape28 (angles + symmetry only), smooth184 (3-point
temporal smoothing before features).

Output: results/v17_featvars.json
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from splits import group_kfold  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache"
RES = ROOT / "results"
VARIANTS = ["orig184", "seg184", "noenergy181", "shape28", "smooth184"]
SEEDS = list(range(5))


def _load():
    out = {}
    fm = np.load(CACHE / "fms_features_v1.npz", allow_pickle=True)
    fv = np.load(CACHE / "fms_featvars_v17.npz")
    km = np.load(CACHE / "kimore_features_v1.npz", allow_pickle=True)
    kv = np.load(CACHE / "kimore_featvars_v17.npz")
    for view in ("front", "side"):
        m = fm["ok"] & (fm["view"] == view)
        out[f"fms_{view}"] = {"feats": {v: fv[v][m] for v in VARIANTS},
                              "y": fm["label"][m].astype(float),
                              "poor": fm["poor"][m].astype(int),
                              "g": fm["subject"][m]}
    m = km["ok"]
    out["kimore"] = {"feats": {v: kv[v][m] for v in VARIANTS},
                     "y": km["label"][m].astype(float),
                     "poor": km["poor"][m].astype(int),
                     "g": km["subject"][m]}
    return out


def _rho(y, p):
    from metrics import auroc, spearman
    return spearman(y, p), auroc


def task(args):
    variant, dskey = args
    from metrics import auroc, spearman
    from sklearn.ensemble import HistGradientBoostingRegressor
    data = _load()[dskey]
    X = np.asarray(data["feats"][variant], dtype=np.float64)
    y, poor, g = data["y"], data["poor"], data["g"]
    rhos, aucs = [], []
    for seed in SEEDS:
        oof = np.zeros(len(y))
        for tr, te in group_kfold(g, 5, seed=seed):
            m = HistGradientBoostingRegressor(random_state=seed).fit(X[tr], y[tr])
            oof[te] = m.predict(X[te])
        rhos.append(spearman(y, oof))
        aucs.append(auroc(poor, -oof))
    return ("indomain", variant, dskey, rhos, aucs)


def transfer_task(args):
    variant, src, tgt = args
    from metrics import auroc, spearman
    from sklearn.ensemble import HistGradientBoostingRegressor
    data = _load()
    Xs = np.asarray(data[src]["feats"][variant], dtype=np.float64)
    ys = data[src]["y"]
    Xt = np.asarray(data[tgt]["feats"][variant], dtype=np.float64)
    yt, pt = data[tgt]["y"], data[tgt]["poor"]
    rhos = []
    for seed in SEEDS:
        m = HistGradientBoostingRegressor(random_state=seed).fit(Xs, ys)
        p = m.predict(Xt)
        rhos.append(spearman(yt, p))
    return ("transfer", variant, f"{src}->{tgt}", rhos, None)


def main():
    import os
    workers = 7
    jobs = [(v, d) for v in VARIANTS for d in ("fms_front", "fms_side", "kimore")]
    tjobs = [(v, s, t) for v in VARIANTS for s in ("fms_front", "fms_side", "kimore")
             for t in ("fms_front", "fms_side", "kimore") if s != t]
    out = {"variants": VARIANTS, "seeds": SEEDS, "indomain": {}, "transfer": {}}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for kind, variant, key, rhos, aucs in ex.map(task, jobs):
            out["indomain"].setdefault(variant, {})[key] = {
                "rho_mean": float(np.mean(rhos)), "rho_sd": float(np.std(rhos, ddof=1)),
                "auc_mean": float(np.mean(aucs)), "auc_sd": float(np.std(aucs, ddof=1)) if aucs else None,
                "rho_per_seed": [float(x) for x in rhos]}
            print(kind, variant, key, f"{np.mean(rhos):+.3f}", flush=True)
        for kind, variant, key, rhos, aucs in ex.map(transfer_task, tjobs):
            out["transfer"].setdefault(variant, {})[key] = {
                "rho_mean": float(np.mean(rhos)), "rho_sd": float(np.std(rhos, ddof=1)),
                "rho_per_seed": [float(x) for x in rhos]}
            print(kind, variant, key, f"{np.mean(rhos):+.3f}", flush=True)
    out["elapsed_s"] = time.time() - t0
    (RES / "v17_featvars.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("done", out["elapsed_s"])


if __name__ == "__main__":
    main()
