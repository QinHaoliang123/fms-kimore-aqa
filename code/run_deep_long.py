"""Long-budget deep skeleton controls (T = 64, 60 epochs, augmentation).

Motivation
----------
The published deep controls (``run_deep.py``) were trained under a CPU budget:
32 frames (every second frame of the 64-frame cache), 14 epochs with cosine decay
and early stopping (patience 4), no augmentation.  Their in-sample fit on the
training subsets is rho = 0.09-0.34 (Table S2), i.e. they are under-trained rather
than shown to be incapable.  This script repeats the *same architectures* with a
training budget that is long enough to converge, so that the question "are deep
skeletons weak on these data?" can be answered without the confound:

  * all 64 frames of the normalised sequence;
  * 60 epochs, 3-epoch linear warm-up then cosine decay to zero, final weights
    used (no early-stopping restore -> the model is not selected on the
    validation subjects at all);
  * train-time augmentation only: random temporal crop (75-100 % of the clip)
    resampled back to 64 frames, random rotation about the vertical (+-15 deg)
    and viewing (+-10 deg) axes, random isotropic scale (0.9-1.1), random
    translation (+-0.03), additive Gaussian noise (sigma = 0.01);
  * everything else identical to run_deep.py: AdamW lr 1e-3, wd 1e-4, batch 64,
    L1 loss on the [0, 1] score, same participant-wise splits (splits.py) and the
    same model constructors (run_deep.build_model).

Protocols
---------
E1  in-domain: 5 folds x seeds on fms_front and kimore; train on the outer
    training subjects (no inner validation split), evaluate on the held-out
    subjects; also store the in-sample rho on the training subset and on the
    whole source pool for comparison with Table S2.
E2  zero-shot: train on all subjects of a source (fms_front, fms_side, kimore)
    for each seed, then predict every target pool.

Usage
-----
    python code/run_deep_long.py e1 --models tt,skelgcn,stgcnpp --seeds 0,1,2 \
        --workers 4 --threads 2 --epochs 60 --tag long60
    python code/run_deep_long.py e2 --models tt --seeds 0,1,2 --workers 4 --threads 2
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
CACHE = Path(os.environ.get("AQA_CACHE", ROOT / "cache"))
RESULTS = ROOT / "results"

N_FOLDS = 5
BATCH = 64
LR_DEFAULT = 1e-3
WD = 1e-4
WARMUP = 3
T_FULL = 64
SOURCES = ("fms_front", "fms_side", "kimore")


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_full_ds(key: str) -> dict:
    """(n, 64, 17, 3) sequences + labels + subject groups for one dataset pool."""
    if key.startswith("fms"):
        feat = np.load(CACHE / "fms_features_v1.npz", allow_pickle=True)
        view = "front" if "front" in key else "side"
        mask = feat["ok"] & (feat["view"] == view)
        seq = np.load(CACHE / "fms_seq_v1.npy", mmap_mode="r")
        X = np.ascontiguousarray(seq[mask]).astype(np.float32)
        y = feat["label"][mask].astype(np.float64)
        g = feat["subject"][mask]
        scale = 3.0
    elif key.startswith("kimore"):
        feat = np.load(CACHE / "kimore_features_v1.npz", allow_pickle=True)
        mask = feat["ok"]
        seq = np.load(CACHE / "kimore_seq_v1.npy", mmap_mode="r")
        X = np.ascontiguousarray(seq[mask]).astype(np.float32)
        y = feat["label"][mask].astype(np.float64)
        g = feat["subject"][mask]
        scale = 50.0
    else:
        raise KeyError(key)
    assert X.shape[1:] == (T_FULL, 17, 3), (key, X.shape)
    return dict(key=key, X=X, y=y, y01=(y / scale).astype(np.float32), g=g, scale=scale)


# --------------------------------------------------------------------------- #
# augmentation (torch, on a batch of (B, T, V, C))
# --------------------------------------------------------------------------- #
def _rot_y(a):
    c, s = np.cos(a), np.sin(a)
    R = np.zeros((len(a), 3, 3), dtype=np.float32)
    R[:, 0, 0] = c
    R[:, 0, 2] = s
    R[:, 1, 1] = 1.0
    R[:, 2, 0] = -s
    R[:, 2, 2] = c
    return R


def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    R = np.zeros((len(a), 3, 3), dtype=np.float32)
    R[:, 0, 0] = c
    R[:, 0, 1] = -s
    R[:, 1, 0] = s
    R[:, 1, 1] = c
    R[:, 2, 2] = 1.0
    return R


def augment(xb: np.ndarray, rng: np.random.Generator, noise: float = 0.01) -> np.ndarray:
    """xb: (B, T, V, C) float32 -> augmented copy (batch-level transforms, per-sample params)."""
    import torch

    B, T, V, C = xb.shape
    x = torch.from_numpy(xb)
    # temporal crop + resample
    L = int(rng.integers(int(0.75 * T), T + 1))
    starts = rng.integers(0, T - L + 1, size=B)
    idx = starts[:, None] + np.arange(L)[None, :]
    x = x.gather(1, torch.from_numpy(idx)[:, :, None, None].expand(B, L, V, C))
    if L != T:
        x = x.permute(0, 2, 3, 1).reshape(B, V * C, L)          # (B, V*C, L)
        x = torch.nn.functional.interpolate(x, size=T, mode="linear", align_corners=False)
        x = x.reshape(B, V, C, T).permute(0, 3, 1, 2)          # (B, T, V, C)
    # spatial transforms
    Ry = torch.from_numpy(_rot_y(rng.uniform(-np.deg2rad(15), np.deg2rad(15), size=B)))
    Rz = torch.from_numpy(_rot_z(rng.uniform(-np.deg2rad(10), np.deg2rad(10), size=B)))
    R = torch.bmm(Rz, Ry)                                      # (B, 3, 3)
    x = torch.einsum("btvc,bcd->btvd", x, R)
    scale = torch.from_numpy(rng.uniform(0.9, 1.1, size=(B, 1, 1, 1)).astype(np.float32))
    shift = torch.from_numpy(rng.uniform(-0.03, 0.03, size=(B, 1, 1, C)).astype(np.float32))
    x = x * scale + shift
    if noise > 0:
        x = x + torch.from_numpy(
            rng.normal(0.0, noise, size=tuple(x.shape)).astype(np.float32))
    return x.numpy()


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def train_long(model, x_tr, y_tr, seed: int, epochs: int, lr: float, aug: bool,
               x_all=None, y_all=None):
    """Fixed-length schedule, no early stopping; returns final-state metrics."""
    import torch
    import torch.nn.functional as F
    from metrics import spearman

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 12345)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WD)
    steps = int(np.ceil(len(x_tr) / BATCH))

    def lr_at(ep):
        if ep < WARMUP:
            return lr * (ep + 1) / WARMUP
        p = (ep - WARMUP) / max(1, epochs - WARMUP)
        return lr * 0.5 * (1.0 + np.cos(np.pi * min(1.0, p)))

    yt_all = torch.from_numpy(np.ascontiguousarray(y_tr.astype(np.float32)))
    for ep in range(epochs):
        for g in opt.param_groups:
            g["lr"] = lr_at(ep)
        model.train()
        perm = rng.permutation(len(x_tr))
        for i in range(0, len(x_tr), BATCH):
            b = perm[i:i + BATCH]
            xb = x_tr[b]
            if aug:
                xb = augment(xb, rng)
            out = model(torch.from_numpy(np.ascontiguousarray(xb)))
            loss = F.l1_loss(out, yt_all[b])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()

    def pred(X):
        outs = []
        with torch.no_grad():
            for i in range(0, len(X), 256):
                outs.append(model(torch.from_numpy(np.ascontiguousarray(X[i:i + 256]))).numpy())
        return np.concatenate(outs)

    p_tr = pred(x_tr)
    out = {"train_rho": float(spearman(y_tr, p_tr)), "n_train": int(len(x_tr)), "steps": steps * epochs}
    if x_all is not None:
        out["trainpool_rho"] = float(spearman(y_all, pred(x_all)))
    return out, pred


def build_model(name: str):
    import run_deep

    return run_deep.build_model(name)


def _init(threads: int):
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    import torch

    torch.set_num_threads(threads)


# --------------------------------------------------------------------------- #
# tasks
# --------------------------------------------------------------------------- #
def task_e1(job):
    import torch
    from metrics import spearman
    from splits import group_kfold

    model_name, key, seed, fold, threads, epochs, lr, aug, tag = job
    torch.set_num_threads(int(threads))
    t0 = time.time()
    ds = load_full_ds(key)
    tr, te = list(group_kfold(ds["g"], N_FOLDS, seed=seed))[fold]
    model = build_model(model_name)
    info, pred = train_long(model, ds["X"][tr], ds["y01"][tr], seed=1000 * seed + fold + 1,
                            epochs=epochs, lr=lr, aug=aug,
                            x_all=ds["X"], y_all=ds["y01"])
    p_te = pred(ds["X"][te])
    rec = {"kind": "e1", "tag": tag, "model": model_name, "key": key, "seed": seed, "fold": fold,
           "epochs": epochs, "lr": lr, "aug": bool(aug), "T": T_FULL,
           "test_idx": [int(i) for i in te],
           "pred": [float(v) for v in p_te],
           "test_rho": float(spearman(ds["y01"][te], p_te)),
           **info, "secs": round(time.time() - t0, 1)}
    out = RESULTS / "deep_long" / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{model_name}_{key}_s{seed}_f{fold}.json").write_text(json.dumps(rec), encoding="utf-8")
    return rec


def task_e2(job):
    import torch
    from metrics import spearman

    model_name, source, seed, threads, epochs, lr, aug, tag = job
    torch.set_num_threads(int(threads))
    t0 = time.time()
    ds = load_full_ds(source)
    model = build_model(model_name)
    info, pred = train_long(model, ds["X"], ds["y01"], seed=1000 * seed + 3,
                            epochs=epochs, lr=lr, aug=aug)
    preds = {}
    for target in SOURCES:
        dt = load_full_ds(target)
        preds[target] = [float(v) for v in pred(dt["X"])]
    rec = {"kind": "e2", "tag": tag, "model": model_name, "source": source, "seed": seed,
           "epochs": epochs, "lr": lr, "aug": bool(aug), "T": T_FULL,
           "preds": preds, **info, "secs": round(time.time() - t0, 1)}
    out = RESULTS / "deep_long" / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / f"e2_{model_name}_{source}_s{seed}.json").write_text(json.dumps(rec), encoding="utf-8")
    # keep the trained weights so that the k-shot adaptation runs can start from the
    # same long-budget source models
    import torch

    torch.save({"state_dict": model.state_dict(), "tag": tag, "source": source, "seed": seed},
               out / f"ckpt_{model_name}_{source}_s{seed}.pt")
    return rec


# --------------------------------------------------------------------------- #
# aggregation
# --------------------------------------------------------------------------- #
def aggregate(tag: str, models, seeds, key_filter=("fms_front", "kimore")):
    from metrics import spearman

    d = RESULTS / "deep_long" / tag
    summ = {"tag": tag, "e1": {}, "e2": {}}
    for m in models:
        for key in key_filter:
            ds = load_full_ds(key)
            per_seed = {}
            for s in seeds:
                rhos = []
                oof = np.full(len(ds["y01"]), np.nan)
                for f in range(N_FOLDS):
                    p = d / f"{m}_{key}_s{s}_f{f}.json"
                    if not p.exists():
                        break
                    r = json.loads(p.read_text(encoding="utf-8"))
                    oof[r["test_idx"]] = r["pred"]
                    rhos.append(r["test_rho"])
                if len(rhos) != N_FOLDS:
                    continue
                per_seed[s] = {"fold_rho": rhos, "mean_fold_rho": float(np.mean(rhos)),
                               "sd_fold_rho": float(np.std(rhos, ddof=1)) if len(rhos) > 1 else 0.0,
                               "oof_rho": float(spearman(ds["y01"], oof))}
            if per_seed:
                summ["e1"].setdefault(m, {})[key] = {
                    "per_seed": per_seed,
                    "mean_over_seed": float(np.mean([v["mean_fold_rho"] for v in per_seed.values()])),
                    "sd_over_seed": float(np.std([v["mean_fold_rho"] for v in per_seed.values()], ddof=1))
                    if len(per_seed) > 1 else 0.0,
                }
    for m in models:
        for src in SOURCES:
            recs = []
            for s in seeds:
                p = d / f"e2_{m}_{src}_s{s}.json"
                if p.exists():
                    recs.append(json.loads(p.read_text(encoding="utf-8")))
            if len(recs) != len(seeds):
                continue
            cells = {}
            for tgt in SOURCES:
                rs = []
                for r in recs:
                    yt = load_full_ds(tgt)["y01"]
                    rs.append(float(spearman(yt, np.array(r["preds"][tgt]))))
                cells[tgt] = {"mean": float(np.mean(rs)), "sd": float(np.std(rs, ddof=1)) if len(rs) > 1 else 0.0,
                              "per_seed": rs}
            summ["e2"].setdefault(m, {})[src] = cells
    (RESULTS / f"deep_long_summary_{tag}.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    return summ


# --------------------------------------------------------------------------- #
# E3 source models: 20 long-budget source networks on FMS-front for the
# adaptation rerun (mirrors results/ckpt/tt_fms_front_s*.pt of the short budget)
# --------------------------------------------------------------------------- #
def task_e3src(job):
    import torch
    from metrics import spearman

    model_name, source, seed, threads, epochs, lr, aug, tag = job
    torch.set_num_threads(int(threads))
    t0 = time.time()
    ds = load_full_ds(source)
    model = build_model(model_name)
    info, pred = train_long(model, ds["X"], ds["y01"], seed=1000 * seed + 3,
                            epochs=epochs, lr=lr, aug=aug)
    out = RESULTS / "deep_long" / tag
    out.mkdir(parents=True, exist_ok=True)
    p_src = pred(ds["X"])
    rec = {"kind": "e3src", "tag": tag, "model": model_name, "source": source, "seed": seed,
           "epochs": epochs, "lr": lr, "aug": bool(aug), "T": T_FULL,
           "src_rho": float(spearman(ds["y01"], p_src)),
           **info, "secs": round(time.time() - t0, 1)}
    (out / f"e3src_{model_name}_{source}_s{seed}.json").write_text(json.dumps(rec), encoding="utf-8")
    torch.save({"state_dict": model.state_dict(), "tag": tag, "source": source, "seed": seed},
               out / f"ckpt_{model_name}_{source}_s{seed}.pt")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["e1", "e2", "e3src", "agg"])
    ap.add_argument("--models", default="tt")
    ap.add_argument("--keys", default="fms_front,kimore")
    ap.add_argument("--sources", default="fms_front,fms_side,kimore")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=LR_DEFAULT)
    ap.add_argument("--aug", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--tag", default="long60")
    a = ap.parse_args()
    models = [x.strip() for x in a.models.split(",") if x.strip()]
    seeds = [int(x) for x in a.seeds.split(",")]
    folds = [int(x) for x in a.folds.split(",")]
    keys = [x.strip() for x in a.keys.split(",") if x.strip()]
    sources = [x.strip() for x in a.sources.split(",") if x.strip()]
    d = RESULTS / "deep_long" / a.tag

    if a.phase == "e1":
        jobs = [(m, k, s, f, a.threads, a.epochs, a.lr, a.aug, a.tag)
                for m in models for k in keys for s in seeds for f in folds]
        jobs = [j for j in jobs if not (d / f"{j[0]}_{j[1]}_s{j[2]}_f{j[3]}.json").exists()]
        print(f"[e1] todo {len(jobs)} workers={a.workers} threads={a.threads} epochs={a.epochs}", flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, initargs=(a.threads,)) as ex:
            futs = [ex.submit(task_e1, j) for j in jobs]
            for i, fu in enumerate(as_completed(futs), 1):
                r = fu.result()
                print(f"  [{i}/{len(jobs)}] {time.time()-t0:.0f}s {r['model']}/{r['key']} s{r['seed']}f{r['fold']} "
                      f"testρ={r['test_rho']:+.3f} trainρ={r['train_rho']:+.3f} ({r['secs']:.0f}s)", flush=True)
    elif a.phase == "e2":
        jobs = [(m, src, s, a.threads, a.epochs, a.lr, a.aug, a.tag)
                for m in models for src in sources for s in seeds]
        jobs = [j for j in jobs if not (d / f"e2_{j[0]}_{j[1]}_s{j[2]}.json").exists()]
        print(f"[e2] todo {len(jobs)} workers={a.workers} threads={a.threads} epochs={a.epochs}", flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, initargs=(a.threads,)) as ex:
            futs = [ex.submit(task_e2, j) for j in jobs]
            for i, fu in enumerate(as_completed(futs), 1):
                r = fu.result()
                print(f"  [{i}/{len(jobs)}] {time.time()-t0:.0f}s {r['model']}/{r['source']} s{r['seed']} "
                      f"trainρ={r['train_rho']:+.3f} ({r['secs']:.0f}s)", flush=True)
    elif a.phase == "e3src":
        jobs = [(m, src, s, a.threads, a.epochs, a.lr, a.aug, a.tag)
                for m in models for src in sources for s in seeds]
        jobs = [j for j in jobs if not (d / f"e3src_{j[0]}_{j[1]}_s{j[2]}.json").exists()]
        print(f"[e3src] todo {len(jobs)} workers={a.workers} threads={a.threads} epochs={a.epochs}", flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, initargs=(a.threads,)) as ex:
            futs = [ex.submit(task_e3src, j) for j in jobs]
            for i, fu in enumerate(as_completed(futs), 1):
                r = fu.result()
                print(f"  [{i}/{len(jobs)}] {time.time()-t0:.0f}s {r['model']}/{r['source']} s{r['seed']} "
                      f"srcρ={r['src_rho']:+.3f} ({r['secs']:.0f}s)", flush=True)
        print("e3src done", flush=True)
        return
    summ = aggregate(a.tag, models, seeds)
    print(json.dumps(summ, indent=1)[:4000])


if __name__ == "__main__":
    main()
