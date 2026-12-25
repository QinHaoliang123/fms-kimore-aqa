"""正式 E1（表格/平凡基线）：Mean、Item-only、Feature+Ridge、Feature+HistGBR。

协议：FMS-front (n=1811) 与 KIMORE (n=386)；5 折受试者分组 × 5 seeds (0–4)；
Ridge/HistGBR 逐外层折做内层 3 折分组 CV 嵌套调参（Ridge 9 点 α 网格；HistGBR 12 组随机配置）。
指标：Spearman ρ、MAE、QWK、AUROC(poor)（另有 RMSE、R²、AUROC(high)）。
输出：results/e1_tabular.json、results/oof_e1_<key>_<method>.npz
"""
from __future__ import annotations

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

DATASETS = ["fms_front", "kimore"]
METHODS = ["mean", "item", "ridge", "histgb"]
SEEDS = list(range(5))
N_FOLDS = 5
OUT_JSON = ec.RESULTS / "e1_tabular.json"
TAB = ec.RESULTS / "e1_tab"


def _cache_path(key, method, seed, fold):
    return TAB / f"{key}_{method}_s{seed}_f{fold}.json"


def _task(args):
    key, method, seed, fold = args
    t0 = time.time()
    ds = ec.load_dataset(key)
    tr, te = list(group_kfold(ds["g"], N_FOLDS, seed=seed))[fold]
    info = {}
    if method in ("mean", "item"):
        pred = ec.predict_trivial(ds, tr, te, method)
    elif method == "ridge":
        alpha, model, scores = ec.fit_ridge_tuned(
            ds["X"][tr], ds["y01"][tr], ds["g"][tr], seed=100 * seed + fold)
        pred = model.predict(ds["X"][te])
        info = {"alpha": alpha, "inner_scores": {str(k): v for k, v in scores.items()}}
    elif method == "histgb":
        cfg, model, recs = ec.fit_histgb_tuned(
            ds["X"][tr], ds["y01"][tr], ds["g"][tr], seed=100 * seed + fold)
        pred = model.predict(ds["X"][te])
        info = {"cfg": cfg, "inner_best": max(r["inner_rho"] for r in recs)}
    else:
        raise ValueError(method)
    return dict(key=key, method=method, seed=seed, fold=fold, te=te.tolist(),
                pred=np.asarray(pred, float).tolist(), info=info, secs=time.time() - t0)


def main(workers: int = 12):
    import json
    ec.RESULTS.mkdir(exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    jobs = [(k, m, s, f) for k in DATASETS for m in METHODS for s in SEEDS for f in range(N_FOLDS)]
    todo = [j for j in jobs if not _cache_path(*j).exists()]
    print(f"total jobs {len(jobs)}, todo {len(todo)}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_task, j): j for j in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            with open(_cache_path(r["key"], r["method"], r["seed"], r["fold"]), "w", encoding="utf-8") as f:
                json.dump(r, f)
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} done, {time.time()-t0:.0f}s; last {r['key']}/{r['method']}"
                      f" s{r['seed']} f{r['fold']} {r['secs']:.1f}s", flush=True)
    res = []
    for j in jobs:
        with open(_cache_path(*j), "r", encoding="utf-8") as f:
            res.append(json.load(f))

    # 汇总
    out = {"config": {"datasets": DATASETS, "methods": METHODS, "seeds": SEEDS,
                      "n_folds": N_FOLDS, "trials_histgb": 12, "inner_folds": 3},
           "datasets": {}, "tasks": []}
    for k in DATASETS:
        ds = ec.load_dataset(k)
        out["datasets"][k] = {"name": ds["name"], "n": int(len(ds["y"])),
                              "subjects": int(len(set(ds["g"].tolist())))}
        for m in METHODS:
            oof = np.full((len(SEEDS), len(ds["y"])), np.nan)
            folds_info = []
            for r in res:
                if r["key"] == k and r["method"] == m:
                    oof[r["seed"], r["te"]] = r["pred"]
                    folds_info.append({"seed": r["seed"], "fold": r["fold"], "info": r["info"],
                                       "secs": r["secs"]})
            assert np.isfinite(oof).all(), f"incomplete OOF {k} {m}"
            per_seed = [ec.metric_bundle(ds, oof[s]) for s in SEEDS]
            # 跨 seed 平均预测（秩平均）作为合并 OOF 的一种汇总
            from scipy.stats import rankdata
            mean_rank = np.mean([rankdata(oof[s]) for s in SEEDS], axis=0) / len(ds["y"])
            pooled = ec.metric_bundle(ds, mean_rank)
            np.savez_compressed(ec.RESULTS / f"oof_e1_{k}_{m}.npz", oof=oof.astype(np.float32),
                                mean_rank=mean_rank.astype(np.float32))
            summary = {}
            for mk in ("rho", "mae", "qwk", "auc_poor", "rmse", "r2", "auc_high"):
                vals = [ps[mk] for ps in per_seed]
                summary[mk] = {"mean": float(np.nanmean(vals)), "sd": float(np.nanstd(vals, ddof=1)),
                               "per_seed": [float(v) for v in vals]}
            out["datasets"][k][m] = {"summary": summary, "pooled": pooled, "folds": folds_info}
            print(f"{ds['name']:10s} {m:7s} rho={summary['rho']['mean']:.3f}±{summary['rho']['sd']:.3f} "
                  f"mae={summary['mae']['mean']:.3f} qwk={summary['qwk']['mean']:.3f} "
                  f"auc={summary['auc_poor']['mean']:.3f}±{summary['auc_poor']['sd']:.3f}", flush=True)
    ec.save_json(OUT_JSON, out)
    print("saved", OUT_JSON)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    main(ap.parse_args().workers)
