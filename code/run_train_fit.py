"""训练集拟合诊断：对三个深度骨架主干（SkeletonGCN / ST-GCN++ / Temporal Transformer）
按 E1 完全相同协议重训（同 seed、同划分、同早停），额外记录**训练子集上的 in-sample ρ**，
用于区分“欠拟合”与“域失效”。

背景：E1 只缓存了测试折预测，训练集拟合未记录（§4.1、§5.2 已声明）。本脚本不改动
results/e1_deep_cache / oof_e1_*，只写 results/train_fit_cache/ 与 results/train_fit.json。

口径：
  * tri  = 外折训练受试者去掉内层验证受试者后的训练集（模型实际拟合的数据）
  * tr   = 外折训练受试者全体（tri ∪ 内层验证）
  * test = 外折测试受试者
  * ρ 均在 y01 归一尺度上算，与 E1 早停验证 ρ 可比；早停选出的 best_state 恢复后再算。

用法：
  python code/run_train_fit.py --models skelgcn,tt --workers 8 --threads 2
  python code/run_train_fit.py --models stgcnpp --workers 8 --threads 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIT_CACHE = RESULTS / "train_fit_cache"

N_FOLDS = 5
SEEDS = list(range(5))


def _spearman(y, p) -> float:
    from metrics import spearman
    v = spearman(y, p)
    return float(v) if np.isfinite(v) else float("nan")


def task(args):
    model_name, key, seed, fold, threads = args
    import torch
    from splits import group_kfold
    import run_deep

    torch.set_num_threads(int(threads))
    t0 = time.time()
    ds = run_deep.load_seq_ds(key)
    tr, te = list(group_kfold(ds["g"], N_FOLDS, seed=seed))[fold]
    vm = run_deep.split_inner_val(ds["g"][tr], seed=1000 * seed + fold + 7)
    tri, vai = tr[~vm], tr[vm]
    model = run_deep.build_model(model_name)
    info = run_deep.train_one(model, ds["X"][tri], ds["y01"][tri], ds["X"][vai], ds["y01"][vai],
                              seed=1000 * seed + fold + 1)
    model.eval()

    def pred_rho(idx):
        with torch.no_grad():
            p = model(torch.from_numpy(np.ascontiguousarray(ds["X"][idx]))).numpy()
        return _spearman(ds["y01"][idx], p)

    rec = {"model": model_name, "key": key, "seed": seed, "fold": fold,
           "n_tri": int(len(tri)), "n_val": int(len(vai)), "n_te": int(len(te)),
           "train_tri_rho": pred_rho(tri),
           "train_all_rho": pred_rho(tr),
           "val_rho": float(info["best_val_rho"]),
           "test_rho": pred_rho(te),
           "best_epoch": int(info["best_epoch"]), "epochs_run": int(info["epochs_run"]),
           "secs": round(time.time() - t0, 1)}
    FIT_CACHE.mkdir(parents=True, exist_ok=True)
    (FIT_CACHE / f"{model_name}_{key}_s{seed}_f{fold}.json").write_text(
        json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    return rec


def aggregate():
    rows = []
    for p in sorted(FIT_CACHE.glob("*.json")):
        rows.append(json.loads(p.read_text(encoding="utf-8")))
    out = {}
    for r in rows:
        out.setdefault(f"{r['model']}|{r['key']}", []).append(r)
    summary = {}
    for k, v in out.items():
        m, key = k.split("|")
        d = {"n_runs": len(v)}
        for col in ("train_tri_rho", "train_all_rho", "val_rho", "test_rho"):
            a = np.array([x[col] for x in v], float)
            d[col] = {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else float("nan")}
        d["gap_train_minus_test"] = float(d["train_tri_rho"]["mean"] - d["test_rho"]["mean"])
        summary.setdefault(m, {})[key] = d
    (RESULTS / "train_fit.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("\n=== train-fit summary (mean ± sd over runs) ===")
    for m in summary:
        for key in summary[m]:
            d = summary[m][key]
            print(f"  {m:8s} {key:10s} n={d['n_runs']:2d}  "
                  f"train(tri) {d['train_tri_rho']['mean']:+.3f}±{d['train_tri_rho']['sd']:.3f}  "
                  f"train(all) {d['train_all_rho']['mean']:+.3f}±{d['train_all_rho']['sd']:.3f}  "
                  f"val {d['val_rho']['mean']:+.3f}  test {d['test_rho']['mean']:+.3f}±{d['test_rho']['sd']:.3f}  "
                  f"gap {d['gap_train_minus_test']:+.3f}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="skelgcn,tt,stgcnpp")
    ap.add_argument("--keys", default="kimore,fms_front")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--agg-only", action="store_true")
    a = ap.parse_args()
    if a.agg_only:
        aggregate()
        return
    ms = [x.strip() for x in a.models.split(",") if x.strip()]
    keys = [x.strip() for x in a.keys.split(",") if x.strip()]
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    folds = [int(x) for x in a.folds.split(",") if x.strip()]
    jobs = [(m, k, s, f, a.threads) for m in ms for k in keys for s in seeds for f in folds
            if not (FIT_CACHE / f"{m}_{k}_s{s}_f{f}.json").exists()]
    print(f"[train_fit] todo {len(jobs)} jobs, workers={a.workers} threads={a.threads}", flush=True)
    t0 = time.time()
    if jobs:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(task, j) for j in jobs]
            for i, fu in enumerate(as_completed(futs), 1):
                r = fu.result()
                print(f"  [{i}/{len(jobs)}] {time.time()-t0:.0f}s {r['model']}/{r['key']} "
                      f"s{r['seed']}f{r['fold']} train={r['train_tri_rho']:+.3f} "
                      f"val={r['val_rho']:+.3f} test={r['test_rho']:+.3f} ({r['secs']:.0f}s)", flush=True)
    aggregate()


if __name__ == "__main__":
    main()
