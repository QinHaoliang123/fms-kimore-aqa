"""FMS 线冒烟脚本：特征提取（缓存）+ 5 折被试分组 Ridge/HistGBR 基线。

用途：在 KIMORE 到位前，确认 FMS 这条线的 数据 -> 特征 -> 划分 -> 指标 全链路通。
**不是正式 E1**：正式 E1 按 v0.3 协议跑 8 个基线、5 seeds × 5 folds、嵌套搜索、
bootstrap CI、Wilcoxon+Holm。本脚本只给一个数量级参考，输出写到
research_plan/fms_e1_smoke.md，不进入论文数值。

用法：
    python code/fms_smoke.py            # 若缓存不存在则先提特征（~1-2 分钟）
    python code/fms_smoke.py --fresh    # 强制重提特征
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache" / "fms_features_v1.npz"
OUT_MD = ROOT / "research_plan" / "fms_e1_smoke.md"


def _extract_one(item):
    idx, path = item
    try:
        from features import sequence_features
        from fms_dataset import prepare_sample
        seq = prepare_sample(path)               # (64, 17, 3)
        f = sequence_features(seq)               # (184,)
        return idx, f.astype(np.float32), ""
    except Exception as e:                       # 空骨架文件等
        return idx, None, f"{type(e).__name__}: {e}"


def build_cache(fresh: bool = False, workers: int = 6) -> None:
    from fms_dataset import build_index
    if CACHE.exists() and not fresh:
        print("cache exists:", CACHE)
        return
    episodes, samples = build_index()
    CACHE.parent.mkdir(exist_ok=True)
    t0 = time.time()
    N = len(samples)
    X = np.full((N, 184), np.nan, dtype=np.float32)
    errs: list[str] = []
    items = [(i, s["path"]) for i, s in enumerate(samples)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, (idx, f, err) in enumerate(ex.map(_extract_one, items, chunksize=32)):
            if f is None:
                errs.append(f"{samples[idx]['path']}: {err}")
            else:
                X[idx] = f
            if (k + 1) % 600 == 0:
                print(f"  extracted {k + 1}/{N} ({time.time() - t0:.0f}s)")
    ok = ~np.isnan(X).any(axis=1)
    np.savez_compressed(
        CACHE, X=X, ok=ok,
        subject=np.array([s["subject"] for s in samples]),
        move=np.array([s["move"] for s in samples]),
        episode=np.array([s["episode"] for s in samples]),
        family=np.array([s["family"] for s in samples]),
        view=np.array([s["view"] for s in samples]),
        label=np.array([s["label"] for s in samples], dtype=np.float32),
        poor=np.array([s["poor"] for s in samples], dtype=np.int8),
        high=np.array([s["high"] for s in samples], dtype=np.int8),
    )
    print(f"extracted {ok.sum()}/{N} ok, failed {len(errs)}, {time.time() - t0:.1f}s -> {CACHE}")
    for e in errs:
        print("  FAILED:", e)


def evaluate(seed: int = 0) -> str:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from metrics import auroc, mae, r2, rmse, spearman
    from splits import group_kfold

    d = np.load(CACHE, allow_pickle=True)
    X, ok = d["X"], d["ok"]
    views, subs, labels, poor = d["view"], d["subject"], d["label"], d["poor"]

    lines: list[str] = []
    lines.append("# FMS 单库冒烟基线（**非正式 E1**，仅验证链路）\n")
    lines.append(f"- 特征缓存：`cache/fms_features_v1.npz`；可用样本 {int(ok.sum())} / {len(ok)}。"
                 f"5 折被试分组（`splits.group_kfold`, seed={seed}），Ridge alpha=100（标准化后；alpha=1 时会过拟合、OOF R² 为负，故按常规正则强度取值），"
                 "HistGBR 默认超参。\n")

    for subset_name, mask in (
        ("front", ok & (views == "front")),
        ("side", ok & (views == "side")),
        ("front+side(逐视角合并)", ok),
    ):
        Xs, ys, gs, ps = X[mask], labels[mask], subs[mask], poor[mask]
        lines.append(f"\n## {subset_name}  (n={len(ys)}，受试者 {len(set(gs))})\n")
        lines.append("| 模型 | Spearman ρ (mean±sd) | MAE | RMSE | R² | AUROC(poor) |\n|---|---|---|---|---|---|\n")
        models = {
            "Mean": None,
            "Ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=100.0)),
            "HistGBR": lambda: HistGradientBoostingRegressor(random_state=seed),
        }
        for mname, factory in models.items():
            oof = np.zeros(len(ys), dtype=float)
            for tr, te in group_kfold(gs, 5, seed=seed):
                if factory is None:
                    oof[te] = ys[tr].mean()
                else:
                    m = factory()
                    m.fit(Xs[tr], ys[tr])
                    oof[te] = m.predict(Xs[te])
            rho = spearman(ys, oof)
            auc = auroc(ps, -oof)  # 预测分越低 -> poor=1
            lines.append(
                f"| {mname} | {rho:.3f} | {mae(ys, oof):.3f} | {rmse(ys, oof):.3f} | "
                f"{r2(ys, oof):.3f} | {auc:.3f} |\n")
        lines.append("\n")
    lines.append("\n> 注：仅为单次 seed 的池化 OOF 指标，未做嵌套调参/多 seed/bootstrap；"
                 "数值不进入论文。正式 E1 将按协议生成 Table 2。\n")
    text = "".join(lines)
    OUT_MD.parent.mkdir(exist_ok=True)
    OUT_MD.write_text(text, encoding="utf-8")
    return text


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    build_cache(a.fresh, a.workers)
    print(evaluate(a.seed))


if __name__ == "__main__":
    main()
