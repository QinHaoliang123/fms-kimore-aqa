"""正式 E1/E2 的深度骨架基线：SkeletonGCN、ST-GCN++、CTR-GCN、Temporal Transformer。

统一输入：cache/*_seq_v1.npy 的归一化 17 关节序列，按 stride 2 取 32 帧（(n,32,17,3)）。
统一协议（§3.8，CPU 可行版）：
  * AdamW lr=1e-3, wd=1e-4, cosine 退火到 0（T_max=24 epochs），batch 64，L1 损失（y01 ∈ [0,1]），梯度裁剪 1.0；
  * 每个外层划分再从训练受试者中留出 15%（至少 3 人）作内层验证，按内层验证 Spearman ρ 早停（patience 6，最多 24 epochs），恢复最优权重；
  * 5 seeds × 5 folds（E1）；每个源域全量训练 5 seeds 并零样本预测三个目标域（E2，保存权重供 E3/E6 用）。
子命令：
  python code/run_deep.py e1 --models skelgcn,tt --workers 4 --threads 4
  python code/run_deep.py e2 --models skelgcn --workers 4 --threads 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
CKPT = RESULTS / "ckpt"
E1_CACHE = RESULTS / "e1_deep_cache"
E2_CACHE = RESULTS / "e2_deep_cache"
MODELS = ["tt", "skelgcn", "stgcnpp", "ctrgcn"]
EPOCHS = 14
PATIENCE = 4
BATCH = 64
LR = 1e-3
WD = 1e-4
VAL_FRAC = 0.15
SEEDS = list(range(5))
N_FOLDS = 5
T_DEEP = 32

_TLS = {}


def _init_worker(threads: int):
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    import torch
    torch.set_num_threads(threads)


# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #
def load_seq_ds(key: str) -> dict:
    """返回 dict(X32 (n,32,17,3) float32, y01, y, g, ok_mask)。"""
    if key.startswith("fms"):
        feat = np.load(CACHE / "fms_features_v1.npz", allow_pickle=True)
        view = "front" if "front" in key else "side"
        mask = feat["ok"] & (feat["view"] == view)
        seq = np.load(CACHE / "fms_seq_v1.npy", mmap_mode="r")
        X = np.ascontiguousarray(seq[mask][:, ::2, :, :])
        y = feat["label"][mask].astype(np.float64)
        g = feat["subject"][mask]
        scale = 3.0
    elif key.startswith("kimore"):
        feat = np.load(CACHE / "kimore_features_v1.npz", allow_pickle=True)
        mask = feat["ok"]
        seq = np.load(CACHE / "kimore_seq_v1.npy", mmap_mode="r")
        X = np.ascontiguousarray(seq[mask][:, ::2, :, :])
        y = feat["label"][mask].astype(np.float64)
        g = feat["subject"][mask]
        scale = 50.0
    else:
        raise KeyError(key)
    return dict(key=key, X=X.astype(np.float32), y=y, y01=y / scale, g=g, scale=scale)


def build_model(name: str):
    from models_sota import CTRGCN_AQA, STGCNppAQA
    from models_torch import SkeletonGCN, TemporalTransformer

    if name == "skelgcn":
        return SkeletonGCN(V=17, hid=32, n_blocks=3, dropout=0.1)
    if name == "stgcnpp":
        return STGCNppAQA(V=17, base_channels=16, num_stages=8, inflate_stages=(4, 7), down_stages=(4, 7))
    if name == "ctrgcn":
        return CTRGCN_AQA(V=17, base_channels=16, num_stages=8, inflate_stages=(4, 7), down_stages=(4, 7))
    if name == "tt":
        return TemporalTransformer(V=17, d=64, nhead=4, depth=2, max_T=64)
    raise KeyError(name)


def split_inner_val(g_tr, seed: int):
    """从外层训练受试者中留出 ~15%（>=3 人）作内层验证，返回布尔掩码（True=验证）。"""
    uniq = np.unique(g_tr)
    n_val = max(3, int(round(VAL_FRAC * len(uniq))))
    rng = np.random.default_rng(seed)
    val_sub = set(rng.choice(uniq, size=n_val, replace=False).tolist())
    return np.isin(g_tr, list(val_sub))


def _spearman(y, p) -> float:
    from metrics import spearman
    v = spearman(y, p)
    return float(v) if np.isfinite(v) else -1.0


def train_one(model, x_tr, y_tr, x_va, y_va, seed: int, log_prefix: str = ""):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 32 - 1))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    xt = torch.from_numpy(np.ascontiguousarray(x_tr))
    yt = torch.from_numpy(np.ascontiguousarray(y_tr.astype(np.float32)))
    xv = torch.from_numpy(np.ascontiguousarray(x_va))
    best_rho, best_ep, best_state, bad = -np.inf, -1, None, 0
    ep_run = 0
    for ep in range(EPOCHS):
        ep_run = ep + 1
        model.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), BATCH):
            idx = perm[i:i + BATCH]
            out = model(xt[idx])
            loss = F.l1_loss(out, yt[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = model(xv).numpy()
            rho = _spearman(y_va, pv)
            if not np.isfinite(rho):
                rho = -1.0
        if rho > best_rho + 1e-6:
            best_rho, best_ep, bad = rho, ep + 1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if bad >= PATIENCE:
            break
    model.load_state_dict(best_state)
    model.eval()
    return {"best_val_rho": float(best_rho), "best_epoch": int(best_ep), "epochs_run": int(ep_run)}


# --------------------------------------------------------------------------- #
# 任务
# --------------------------------------------------------------------------- #
def task_e1(args):
    model_name, key, seed, fold, threads = args
    import torch
    _init_worker(threads)
    from splits import group_kfold

    t0 = time.time()
    ds = load_seq_ds(key)
    tr, te = list(group_kfold(ds["g"], N_FOLDS, seed=seed))[fold]
    vm = split_inner_val(ds["g"][tr], seed=1000 * seed + fold + 7)
    tri, vai = tr[~vm], tr[vm]
    model = build_model(model_name)
    info = train_one(model, ds["X"][tri], ds["y01"][tri], ds["X"][vai], ds["y01"][vai],
                     seed=1000 * seed + fold + 1)
    with torch.no_grad():
        pred = model(torch.from_numpy(np.ascontiguousarray(ds["X"][te]))).numpy()
    return dict(kind="e1", model=model_name, key=key, seed=seed, fold=fold, te=te.tolist(),
                pred=np.asarray(pred, float).tolist(), info=info, secs=time.time() - t0)


def task_e2(args):
    model_name, source, seed, threads = args
    import torch

    _init_worker(threads)
    t0 = time.time()
    ds = load_seq_ds(source)
    vm = split_inner_val(ds["g"], seed=1000 * seed + 3)
    tri, vai = np.where(~vm)[0], np.where(vm)[0]
    model = build_model(model_name)
    info = train_one(model, ds["X"][tri], ds["y01"][tri], ds["X"][vai], ds["y01"][vai],
                     seed=1000 * seed + 1)
    preds = {}
    with torch.no_grad():
        for target in ("fms_front", "fms_side", "kimore"):
            d = load_seq_ds(target)
            preds[target] = np.asarray(
                model(torch.from_numpy(np.ascontiguousarray(d["X"]))).numpy(), float).tolist()
        # 源域完整数据上的拟合优度（仅供参考）
        ps = np.asarray(model(torch.from_numpy(np.ascontiguousarray(ds["X"]))).numpy(), float)
        info["source_train_rho"] = _spearman(ds["y01"], ps)
    CKPT.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model_name, "source": source, "seed": seed,
                "state_dict": model.state_dict(), "config": {"T": T_DEEP, "V": 17}},
               CKPT / f"{model_name}_{source}_s{seed}.pt")
    return dict(kind="e2", model=model_name, source=source, seed=seed, preds=preds, info=info,
                secs=time.time() - t0)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def _e1_cache_path(m, k, s, f):
    return E1_CACHE / f"{m}_{k}_s{s}_f{f}.json"


def _e2_cache_path(m, src, s):
    return E2_CACHE / f"{m}_{src}_s{s}.json"


def run_e1(models, workers, threads):
    E1_CACHE.mkdir(parents=True, exist_ok=True)
    jobs = [(m, k, s, f, threads) for m in models for k in ("fms_front", "kimore")
            for s in SEEDS for f in range(N_FOLDS)]
    todo = [j for j in jobs if not _e1_cache_path(j[0], j[1], j[2], j[3]).exists()]
    print(f"[e1] total {len(jobs)} jobs, todo {len(todo)}, workers={workers}, threads={threads}", flush=True)
    t0 = time.time()
    if todo:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(threads,)) as ex:
            futs = [ex.submit(task_e1, j) for j in todo]
            for i, fu in enumerate(as_completed(futs), 1):
                r = fu.result()
                with open(_e1_cache_path(r["model"], r["key"], r["seed"], r["fold"]), "w", encoding="utf-8") as fh:
                    json.dump(r, fh)
                if i % 5 == 0 or i == len(todo):
                    print(f"  [{i}/{len(todo)}] {time.time()-t0:.0f}s  last={r['model']}/{r['key']}"
                          f" s{r['seed']}f{r['fold']} ep={r['info']['best_epoch']}"
                          f" valρ={r['info']['best_val_rho']:+.3f} {r['secs']:.0f}s", flush=True)
    # 汇总保存（从缓存读取，支持多进程接续）
    for m in models:
        for k in ("fms_front", "kimore"):
            ds = load_seq_ds(k)
            oof = np.full((len(SEEDS), len(ds["y"])), np.nan)
            infos = []
            for s in SEEDS:
                for f in range(N_FOLDS):
                    p = _e1_cache_path(m, k, s, f)
                    if not p.exists():
                        continue
                    r = json.loads(p.read_text(encoding="utf-8"))
                    oof[r["seed"], r["te"]] = r["pred"]
                    infos.append({"seed": r["seed"], "fold": r["fold"], **r["info"], "secs": r["secs"]})
            if np.isnan(oof).any():
                print(f"  WARN incomplete {m}/{k}: nan={int(np.isnan(oof).sum())}")
                continue
            np.savez_compressed(RESULTS / f"oof_e1_{k}_{m}.npz", oof=oof.astype(np.float32))
            (RESULTS / f"e1_{m}_{k}_info.json").write_text(json.dumps(infos, indent=1), encoding="utf-8")
    print("[e1] done", flush=True)


SOURCES = ["fms_front", "fms_side", "kimore"]


def run_e2(models, workers, threads, sources=None):
    sources = sources or SOURCES
    E2_CACHE.mkdir(parents=True, exist_ok=True)
    jobs = [(m, s, seed, threads) for m in models for s in sources for seed in SEEDS]
    todo = [j for j in jobs if not _e2_cache_path(j[0], j[1], j[2]).exists()]
    print(f"[e2] total {len(jobs)} jobs, todo {len(todo)}, workers={workers}, threads={threads}", flush=True)
    t0 = time.time()
    if todo:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(threads,)) as ex:
            futs = [ex.submit(task_e2, j) for j in todo]
            for i, fu in enumerate(as_completed(futs), 1):
                r = fu.result()
                with open(_e2_cache_path(r["model"], r["source"], r["seed"]), "w", encoding="utf-8") as fh:
                    json.dump(r, fh)
                if i % 3 == 0 or i == len(todo):
                    print(f"  [{i}/{len(todo)}] {time.time()-t0:.0f}s last={r['model']}/{r['source']}"
                          f" s{r['seed']} ep={r['info']['best_epoch']} valρ={r['info']['best_val_rho']:+.3f}"
                          f" {r['secs']:.0f}s", flush=True)
    for m in models:
        for s in sources:
            recs = []
            for seed in SEEDS:
                p = _e2_cache_path(m, s, seed)
                if p.exists():
                    recs.append(json.loads(p.read_text(encoding="utf-8")))
            if len(recs) != len(SEEDS):
                print(f"  WARN incomplete e2 {m}/{s}: {len(recs)}/{len(SEEDS)}")
                continue
            out = {"model": m, "source": s}
            for tgt in ("fms_front", "fms_side", "kimore"):
                out[f"pred_{tgt}"] = np.array([r["preds"][tgt] for r in sorted(recs, key=lambda x: x["seed"])],
                                              dtype=np.float32)
            np.savez_compressed(RESULTS / f"e2_{m}_{s}.npz", **{k: v for k, v in out.items() if k not in ("model", "source")})
            (RESULTS / f"e2_{m}_{s}_info.json").write_text(json.dumps(
                [{"seed": r["seed"], **r["info"], "secs": r["secs"]} for r in sorted(recs, key=lambda x: x["seed"])], indent=1), encoding="utf-8")
    print("[e2] done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["e1", "e2"])
    ap.add_argument("--models", default="tt,skelgcn")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--sources", default="fms_front,fms_side,kimore")
    a = ap.parse_args()
    ms = [m.strip() for m in a.models.split(",") if m.strip()]
    if a.phase == "e1":
        run_e1(ms, a.workers, a.threads)
    else:
        run_e2(ms, a.workers, a.threads, [x.strip() for x in a.sources.split(",") if x.strip()])
