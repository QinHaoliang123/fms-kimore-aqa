"""KIMORE 原生 25 关节布局的 E1 对照（Feature + Ridge / Feature + HistGBR）。

与主 E1 完全同协议：5 折受试者分组 × 5 seeds，逐外层折做内层 3 折嵌套调参
（Ridge 9 点 α 网格；HistGBR 12 组随机配置），标签 y01 = TS/50，指标同 metric_bundle。
特征 = cache/kimore25_features_v1.npz（256 维，见 features25.py）。

输出：results/oof_kimore25_{ridge,histgb}.npz、results/kimore25_e1.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_core as ec  # noqa: E402
from splits import group_kfold  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
TAB = RESULTS / "kimore25_e1"
METHODS = ["ridge", "histgb"]
SEEDS = list(range(5))
N_FOLDS = 5


def load25():
    d = np.load(CACHE / "kimore25_features_v1.npz", allow_pickle=True)
    ok = d["ok"]
    ds = dict(name="KIMORE-25j", y=d["label"][ok].astype(float), scale=50.0,
              poor=d["poor"][ok].astype(int), high=d["high"][ok].astype(int),
              g=d["subject"][ok])
    return ds, d["X"][ok].astype(np.float32)


def _task(args):
    method, seed, fold = args
    ds, X = load25()
    tr, te = list(group_kfold(ds["g"], N_FOLDS, seed=seed))[fold]
    y01 = ds["y"] / ds["scale"]
    info = {}
    if method == "ridge":
        alpha, model, scores = ec.fit_ridge_tuned(X[tr], y01[tr], ds["g"][tr], seed=100 * seed + fold)
        info = {"alpha": alpha}
    else:
        cfg, model, recs = ec.fit_histgb_tuned(X[tr], y01[tr], ds["g"][tr], seed=100 * seed + fold)
        info = {"cfg": cfg}
    pred = model.predict(X[te])
    return dict(method=method, seed=seed, fold=fold, te=te.tolist(),
                pred=np.asarray(pred, float).tolist(), info=info)


def _p(m, s, f):
    return TAB / f"{m}_s{s}_f{f}.json"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    TAB.mkdir(parents=True, exist_ok=True)
    jobs = [(m, s, f) for m in METHODS for s in SEEDS for f in range(N_FOLDS) if not _p(m, s, f).exists()]
    print("todo", len(jobs), flush=True)
    t0 = time.time()
    if jobs:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = {ex.submit(_task, j): j for j in jobs}
            for i, fu in enumerate(as_completed(futs), 1):
                r = fu.result()
                _p(r["method"], r["seed"], r["fold"]).write_text(json.dumps(r), encoding="utf-8")
                if i % 10 == 0 or i == len(jobs):
                    print(f"  {i}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)

    ds, X = load25()
    out = {"dataset": "KIMORE-25j", "n": int(len(ds["y"])), "n_features": int(X.shape[1]),
           "thresholds": {"poor": 25.0, "high": 49.0}, "summary": {}}
    print(f"KIMORE-25j n={len(ds['y'])} d={X.shape[1]}")
    for m in METHODS:
        oof = np.full((len(SEEDS), len(ds["y"])), np.nan)
        for s in SEEDS:
            for f in range(N_FOLDS):
                r = json.loads(_p(m, s, f).read_text(encoding="utf-8"))
                oof[r["seed"], r["te"]] = r["pred"]
        assert np.isfinite(oof).all()
        np.savez_compressed(RESULTS / f"oof_kimore25_{m}.npz", oof=oof.astype(np.float32))
        per_seed = [ec.metric_bundle(ds, oof[s]) for s in SEEDS]
        summ = {}
        for mk in ("rho", "mae", "rmse", "r2", "qwk", "auc_poor", "auc_high"):
            vals = np.array([ps[mk] for ps in per_seed], float)
            summ[mk] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1))}
        out["summary"][m] = summ
        print(f"  {m:7s} rho={summ['rho']['mean']:.3f}±{summ['rho']['sd']:.3f} "
              f"mae={summ['mae']['mean']:.3f}±{summ['mae']['sd']:.3f} "
              f"qwk={summ['qwk']['mean']:.3f} auc={summ['auc_poor']['mean']:.3f}±{summ['auc_poor']['sd']:.3f}")
    (RESULTS / "kimore25_e1.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
