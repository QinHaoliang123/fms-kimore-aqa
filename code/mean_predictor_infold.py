"""折内（within-fold）重算 mean predictor 的正式汇总。

背景：均值基线（mean predictor）在每一折内输出该折训练集均值的常数预测；若把 5 折的常数
预测按测试样本汇总后再算排序类指标，跨折的常数不同会被当成排序信号，产生假负 ρ。因此
排序类指标必须在**折内**计算（折内常数 -> ρ 无定义、AUROC=0.5、QWK=0）。MAE/RMSE/R2 不受
影响，但一并在折内算以保持口径一致。

口径：每个 (seed, fold) 内计算指标 → 每个 seed 对 5 折取平均 → 5 个 seed 的 mean ± sd
(ddof=1)。与 Table 2/3 其他方法（seed 级平均）的口径一致。另附 25 个 (seed, fold) 单元
的 mean ± sd 供核对。

输出：results/mean_predictor_infold.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_core as ec  # noqa: E402
from splits import group_kfold  # noqa: E402

METRICS = ("rho", "mae", "rmse", "r2", "qwk", "auc_poor", "auc_high")


def sub_ds(ds, te):
    return dict(name=ds["name"], y=ds["y"][te], scale=ds["scale"],
                poor=ds["poor"][te], high=ds["high"][te])


def main():
    out = {}
    for key in ("fms_front", "kimore"):
        ds = ec.load_dataset(key)
        oof = np.load(ec.RESULTS / f"oof_e1_{key}_mean.npz")["oof"]
        folds = {s: list(group_kfold(ds["g"], 5, seed=s)) for s in range(5)}
        cells = []
        for s in range(5):
            for f in range(5):
                te = folds[s][f][1]
                pred = oof[s][te].astype(float)
                ptp = float(np.ptp(pred))
                m = ec.metric_bundle(sub_ds(ds, te), pred)
                rec = {"seed": s, "fold": f, "n_test": int(len(te)), "pred_ptp": ptp}
                for k in METRICS:
                    v = float(m[k])
                    # 折内常数预测：Spearman ρ 无定义（nan），读作无信号 0
                    rec[k] = 0.0 if not np.isfinite(v) else v
                    rec[k + "_raw_nan"] = bool(not np.isfinite(v))
                cells.append(rec)
        seed_level = {}
        for s in range(5):
            cs = [c for c in cells if c["seed"] == s]
            seed_level[s] = {k: float(np.mean([c[k] for c in cs])) for k in METRICS}
        summary = {}
        for k in METRICS:
            sv = np.array([seed_level[s][k] for s in range(5)], float)
            av = np.array([c[k] for c in cells], float)
            summary[k] = {
                "mean": float(sv.mean()),
                "sd": float(sv.std(ddof=1)),
                "cells_mean": float(av.mean()),
                "cells_sd": float(av.std(ddof=1)),
            }
        out[key] = {"metric": summary, "seed_level": seed_level, "cells": cells}
        print(f"== {key} (n={len(ds['y'])}) ==")
        for k in METRICS:
            d = summary[k]
            print(f"  {k:9s} {d['mean']:8.4f} ± {d['sd']:.4f}   (cells {d['cells_mean']:.4f} ± {d['cells_sd']:.4f})")
        print(f"  折内 pred_ptp max = {max(c['pred_ptp'] for c in cells):.2e} (0 即折内常数)")
        print(f"  ρ 无定义计数 = {sum(c['rho_raw_nan'] for c in cells)}/25")
    ec.save_json(ec.RESULTS / "mean_predictor_infold.json", out)


if __name__ == "__main__":
    main()
