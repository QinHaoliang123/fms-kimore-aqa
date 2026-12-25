"""补充表格实验：
  (1) FMS-side 的 E1 全流程（mean/item/ridge/histgb）—— Table 4 的 FMS-side 对角/行、Table 5 的 view 行；
  (2) 12 关节特征（139 维）的 E1（HistGBR：FMS-front12、KIMORE-12）与 E2（FMS-front12 -> KIMORE-12）
      —— Table 5 的 joint layout 行。
缓存：results/e1_tab/ 下与 run_e1_tabular 相同格式，可断点续跑。
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_core as ec  # noqa: E402
import run_e1_tabular as e1  # noqa: E402

JOBS = [("fms_side", m) for m in ["mean", "item", "ridge", "histgb"]]
SEEDS = list(range(5))


def aggregate(key: str, methods):
    ds = ec.load_dataset(key)
    out = {"key": key, "name": ds["name"], "n": int(len(ds["y"])), "methods": {}}
    for m in methods:
        oof = np.full((len(SEEDS), len(ds["y"])), np.nan)
        for s in SEEDS:
            for f in range(5):
                with open(e1._cache_path(key, m, s, f), "r", encoding="utf-8") as fh:
                    r = json.load(fh)
                oof[s, r["te"]] = r["pred"]
        assert np.isfinite(oof).all(), f"{key} {m} incomplete"
        from scipy.stats import rankdata
        mean_rank = np.mean([rankdata(oof[s]) for s in SEEDS], axis=0) / len(ds["y"])
        per_seed = [ec.metric_bundle(ds, oof[s]) for s in SEEDS]
        pooled = ec.metric_bundle(ds, mean_rank)
        np.savez_compressed(ec.RESULTS / f"oof_e1_{key}_{m}.npz",
                            oof=oof.astype(np.float32), mean_rank=mean_rank.astype(np.float32))
        summary = {mk: {"mean": float(np.nanmean([p[mk] for p in per_seed])),
                        "sd": float(np.nanstd([p[mk] for p in per_seed], ddof=1)),
                        "per_seed": [float(p[mk]) for p in per_seed]}
                   for mk in ("rho", "mae", "qwk", "auc_poor", "rmse", "r2", "auc_high")}
        out["methods"][m] = {"summary": summary, "pooled": pooled}
        print(f"{ds['name']:10s} {m:7s} rho={summary['rho']['mean']:.3f}±{summary['rho']['sd']:.3f} "
              f"auc={summary['auc_poor']['mean']:.3f} qwk={summary['qwk']['mean']:.3f} "
              f"mae={summary['mae']['mean']:.3f}", flush=True)
    ec.save_json(ec.RESULTS / f"e1_extra_{key}.json", out)
    return out


def run_12j_e2():
    """FMS-front 12j -> KIMORE 12j 零样本（HistGBR，5 seeds；与 E2 相同的全量调参程序）。"""
    src = ec.load_dataset("fms_front12")
    tgt = ec.load_dataset("kimore12")
    cfg, model, _ = ec.fit_histgb_tuned(src["X"], src["y01"], src["g"], seed=0)
    preds = []
    from sklearn.ensemble import HistGradientBoostingRegressor
    for s in SEEDS:
        mm = HistGradientBoostingRegressor(random_state=s, **cfg).fit(src["X"], src["y01"])
        preds.append(mm.predict(tgt["X"]))
    preds = np.stack(preds, 0).astype(np.float32)
    np.savez_compressed(ec.RESULTS / "e2_histgb_fms_front12.npz", pred_kimore12=preds)
    ec.save_json(ec.RESULTS / "e2_histgb_fms_front12_info.json", {"cfg": cfg, "seeds": SEEDS})
    from scipy.stats import rankdata
    sc = np.mean([rankdata(p) for p in preds], axis=0) / preds.shape[1]
    met = ec.metric_bundle(tgt, sc)
    print(f"12j FMS-front -> KIMORE rho={met['rho']:+.3f} auc={met['auc_poor']:.3f}", flush=True)


def main(workers: int = 12):
    ec.RESULTS.mkdir(exist_ok=True)
    e1.TAB.mkdir(parents=True, exist_ok=True)
    jobs = [(k, m, s, f) for k, m in JOBS for s in SEEDS for f in range(5)]
    todo = [j for j in jobs if not e1._cache_path(*j).exists()]
    print(f"jobs {len(jobs)}, todo {len(todo)}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(e1._task, j): j for j in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            with open(e1._cache_path(r["key"], r["method"], r["seed"], r["fold"]), "w", encoding="utf-8") as f:
                json.dump(r, f)
            if i % 5 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} {time.time()-t0:.0f}s last {r['key']}/{r['method']} "
                      f"s{r['seed']}f{r['fold']} {r['secs']:.1f}s", flush=True)
    for k, m in JOBS:
        pass
    aggregate("fms_side", ["mean", "item", "ridge", "histgb"])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    main(ap.parse_args().workers)
