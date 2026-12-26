"""v0.17 补充：原生 25 关节布局下的域内与迁移格（回应 M8b）。

FMS 32 关节按名称映射到 KIMORE 的 Kinect v2 25 关节布局（cache/fms25_features_v1.npz，
256 维，见 features25.py / build_fms25_cache.py）；KIMORE 25 关节用既有缓存。
协议与主 E1/E2 一致：
  * 域内：5 折受试者分组 × 5 seeds，逐折嵌套调参（Ridge 9 点 α / HistGBR 12 组配置）
  * 迁移：源域全量嵌套调参后拟合，零样本预测目标（HistGBR 取 5 seeds 均值；Ridge 确定性）
输出 results/v17_joint25.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
TMP = RESULTS / "v17_j25"

SEEDS = list(range(5))
N_FOLDS = 5
METHODS = ["ridge", "histgb"]
TARGETS = ["fms_front", "fms_side", "kimore"]


def load25(key: str) -> dict:
    if key.startswith("fms"):
        feat = np.load(CACHE / "fms25_features_v1.npz", allow_pickle=True)
        meta_seq = np.load(CACHE / "fms_seq_meta.npz", allow_pickle=True)
        view = "front" if "front" in key else "side"
        mask = feat["ok"] & (feat["view"] == view)
        X = feat["X"][mask].astype(np.float32)
        y = feat["label"][mask].astype(float)
        return dict(name=f"FMS-{view}-25j", key=key, X=X, y=y, y01=y / 3.0,
                    poor=feat["poor"][mask].astype(int), high=feat["high"][mask].astype(int),
                    g=feat["subject"][mask], item=feat["move"][mask], scale=3.0,
                    meta={"view": feat["view"][mask], "move": feat["move"][mask]})
    d = np.load(CACHE / "kimore25_features_v1.npz", allow_pickle=True)
    ok = d["ok"]
    y = d["label"][ok].astype(float)
    return dict(name="KIMORE-25j", key=key, X=d["X"][ok].astype(np.float32), y=y, y01=y / 50.0,
                poor=d["poor"][ok].astype(int), high=d["high"][ok].astype(int),
                g=d["subject"][ok], item=d["exercise"][ok], scale=50.0,
                meta={"exercise": d["exercise"][ok]})


def _task(args):
    import exp_core as ec
    from splits import group_kfold

    key, method, seed, fold = args
    ds = load25(key)
    tr, te = list(group_kfold(ds["g"], N_FOLDS, seed=seed))[fold]
    y01 = ds["y01"]
    if method == "ridge":
        info, model = ec.fit_ridge_tuned(ds["X"][tr], y01[tr], ds["g"][tr], seed=100 * seed + fold)[:2]
    else:
        info, model = ec.fit_histgb_tuned(ds["X"][tr], y01[tr], ds["g"][tr], seed=100 * seed + fold)[:2]
    pred = model.predict(ds["X"][te])
    return dict(key=key, method=method, seed=seed, fold=fold, te=te.tolist(),
                pred=np.asarray(pred, float).tolist(), info=info)


def stage_indomain(workers: int):
    import exp_core as ec

    TMP.mkdir(parents=True, exist_ok=True)
    out = {}
    for key in ("fms_front", "fms_side"):
        jobs = [(key, m, s, f) for m in METHODS for s in SEEDS for f in range(N_FOLDS)]
        todo = [j for j in jobs if not (TMP / f"{j[0]}_{j[1]}_s{j[2]}_f{j[3]}.json").exists()]
        print(f"in-domain {key}: todo={len(todo)}", flush=True)
        if todo:
            t0 = time.time()
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for i, r in enumerate(ex.map(_task, todo, chunksize=1), 1):
                    p = TMP / f"{r['key']}_{r['method']}_s{r['seed']}_f{r['fold']}.json"
                    p.write_text(json.dumps(r), encoding="utf-8")
                    if i % 10 == 0 or i == len(todo):
                        print(f"  {key} {i}/{len(todo)} {time.time()-t0:.0f}s", flush=True)
        ds = load25(key)
        summ = {}
        for m in METHODS:
            oof = np.full((len(SEEDS), len(ds["y"])), np.nan)
            for s in SEEDS:
                for f in range(N_FOLDS):
                    r = json.loads((TMP / f"{key}_{m}_s{s}_f{f}.json").read_text(encoding="utf-8"))
                    oof[r["seed"], r["te"]] = r["pred"]
            assert np.isfinite(oof).all()
            np.savez_compressed(RESULTS / f"v17_joint25_oof_{key}_{m}.npz", oof=oof.astype(np.float32))
            per = [ec.metric_bundle(ds, oof[s]) for s in SEEDS]
            summ[m] = {mk: {"mean": float(np.mean([p[mk] for p in per])),
                            "sd": float(np.std([p[mk] for p in per], ddof=1))}
                       for mk in ("rho", "mae", "qwk", "auc_poor")}
        out[key] = {"n": int(len(ds["y"])), "n_features": int(ds["X"].shape[1]), "summary": summ}
        print(key, {m: round(summ[m]["rho"]["mean"], 3) for m in METHODS}, flush=True)
    return out


def stage_transfer():
    import exp_core as ec

    ds_all = {k: load25(k) for k in TARGETS}
    out = {}
    for src in TARGETS:
        ds = ds_all[src]
        for m in METHODS:
            if m == "ridge":
                alpha, model = ec.fit_ridge_tuned(ds["X"], ds["y01"], ds["g"], seed=0)[:2]
                preds = {t: np.repeat(model.predict(ds_all[t]["X"])[None, :], len(SEEDS), axis=0) for t in TARGETS}
                params = {"alpha": float(alpha)}
            else:
                cfg, _, _ = ec.fit_histgb_tuned(ds["X"], ds["y01"], ds["g"], seed=0)
                from sklearn.ensemble import HistGradientBoostingRegressor
                preds = {t: [] for t in TARGETS}
                for seed in SEEDS:
                    mm = HistGradientBoostingRegressor(random_state=seed, **cfg).fit(ds["X"], ds["y"])
                    for t in TARGETS:
                        preds[t].append(mm.predict(ds_all[t]["X"]))
                preds = {t: np.stack(v, axis=0) for t, v in preds.items()}
                params = {"cfg": cfg}
            for t in TARGETS:
                out.setdefault(f"{src}->{t}", {})
                rhos = [ec.metric_bundle(ds_all[t], preds[t][s])["rho"] for s in SEEDS]
                aucs = [ec.metric_bundle(ds_all[t], preds[t][s])["auc_poor"] for s in SEEDS]
                out[f"{src}->{t}"][f"{m}"] = {
                    "rho_mean": float(np.mean(rhos)), "rho_sd": float(np.std(rhos, ddof=1)),
                    "auc_poor_mean": float(np.mean(aucs)), "params": params}
                print(f"{m:6s} {src:10s}->{t:10s} rho={np.mean(rhos):+.3f}±{np.std(rhos,ddof=1):.3f} "
                      f"auc={np.mean(aucs):.3f}", flush=True)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["indomain", "transfer", "all"])
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    path = RESULTS / "v17_joint25.json"
    res = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if a.stage in ("indomain", "all"):
        res["indomain"] = stage_indomain(a.workers)
        path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    if a.stage in ("transfer", "all"):
        res["transfer"] = stage_transfer()
        path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
