"""正式 E2（零样本跨库，表格模型）：Ridge / HistGBR 在每个源域全量训练 5 seeds，
零样本预测三个目标域；超参用与 E1 相同的内层 3 折分组 CV 程序在源域全量上选定。

输出：results/e2_{method}_{source}.npz（pred_<target> 形状 (5, n_target)）+ results/e2_{method}_{source}_info.json
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_core as ec  # noqa: E402

SOURCES = ["fms_front", "fms_side", "kimore"]
TARGETS = ["fms_front", "fms_side", "kimore"]
METHODS = ["ridge", "histgb"]
SEEDS = list(range(5))


def main():
    ec.RESULTS.mkdir(exist_ok=True)
    for m in METHODS:
        for src in SOURCES:
            t0 = time.time()
            ds = ec.load_dataset(src)
            target_ds = {t: ec.load_dataset(t) for t in TARGETS}
            if m == "ridge":
                alpha, model, scores = ec.fit_ridge_tuned(ds["X"], ds["y01"], ds["g"], seed=0)
                params = {"alpha": alpha}
                preds = {t: np.repeat(model.predict(target_ds[t]["X"])[None, :], len(SEEDS), axis=0)
                         for t in TARGETS}
            else:
                cfg, model, recs = ec.fit_histgb_tuned(ds["X"], ds["y01"], ds["g"], seed=0)
                params = {"cfg": cfg}
                preds = {t: [] for t in TARGETS}
                for seed in SEEDS:
                    from sklearn.ensemble import HistGradientBoostingRegressor
                    mm = HistGradientBoostingRegressor(random_state=seed, **cfg).fit(ds["X"], ds["y01"])
                    for t in TARGETS:
                        preds[t].append(mm.predict(target_ds[t]["X"]))
                preds = {t: np.stack(v, axis=0) for t, v in preds.items()}
            np.savez_compressed(
                ec.RESULTS / f"e2_{m}_{src}.npz",
                **{f"pred_{t}": preds[t].astype(np.float32) for t in TARGETS})
            ec.save_json(ec.RESULTS / f"e2_{m}_{src}_info.json",
                         {"method": m, "source": src, "params": params, "seeds": SEEDS,
                          "secs": time.time() - t0})
            # 快速诊断：源域自身 -> 目标域零样本
            for t in TARGETS:
                sc = np.mean([__import__("scipy.stats", fromlist=["rankdata"]).rankdata(p) for p in preds[t]], axis=0)
                met = ec.metric_bundle(target_ds[t], sc / len(sc))
                print(f"{m:6s} {src:10s} -> {t:10s} rho={met['rho']:+.3f} auc={met['auc_poor']:.3f}", flush=True)
    print("done")


if __name__ == "__main__":
    main()
