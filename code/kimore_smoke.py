"""KIMORE 线冒烟脚本：特征提取（缓存）+ 5 折被试分组 Ridge/HistGBR 基线。

用途：确认 KIMORE 的 数据 -> 17 关节重映射 -> 特征 -> 划分 -> 指标 全链路通，并给
一个数量级参考。**不是正式 E1**：正式 E1 按协议跑 8 个基线、5 seeds × 5 folds、
嵌套搜索、bootstrap CI、Wilcoxon+Holm。本脚本输出写到
research_plan/kimore_e1_smoke.md，不进入论文数值。

用法：
    python code/kimore_smoke.py            # 若缓存不存在则先提特征
    python code/kimore_smoke.py --fresh    # 强制重提特征
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache" / "kimore_features_v1.npz"
OUT_MD = ROOT / "research_plan" / "kimore_e1_smoke.md"


def _extract_one(item):
    idx, path = item
    try:
        from features import sequence_features
        from kimore_dataset import prepare_sample
        seq = prepare_sample(path)               # (64, 17, 3)
        f = sequence_features(seq)               # (184,)
        return idx, f.astype(np.float32), ""
    except Exception as e:  # noqa: BLE001
        return idx, None, f"{type(e).__name__}: {e}"


def build_cache(fresh: bool = False, workers: int = 6) -> None:
    from kimore_dataset import build_index
    if CACHE.exists() and not fresh:
        print("cache exists:", CACHE)
        return
    episodes, _, _ = build_index()
    CACHE.parent.mkdir(exist_ok=True)
    t0 = time.time()
    N = len(episodes)
    X = np.full((N, 184), np.nan, dtype=np.float32)
    errs: list[str] = []
    items = [(i, e["path"]) for i, e in enumerate(episodes)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, (idx, f, err) in enumerate(ex.map(_extract_one, items, chunksize=8)):
            if f is None:
                errs.append(f"{episodes[idx]['path']}: {err}")
            else:
                X[idx] = f
    ok = ~np.isnan(X).any(axis=1)
    np.savez_compressed(
        CACHE, X=X, ok=ok,
        subject=np.array([e["subject"] for e in episodes]),
        cohort=np.array([e["cohort"] for e in episodes]),
        subgroup=np.array([e["subgroup"] for e in episodes]),
        exercise=np.array([e["exercise"] for e in episodes]),
        episode=np.array([e["episode"] for e in episodes]),
        label=np.array([e["label"] for e in episodes], dtype=np.float32),
        poor=np.array([e["poor"] for e in episodes], dtype=np.int8),
        high=np.array([e["high"] for e in episodes], dtype=np.int8),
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
    subs, labels, poor = d["subject"], d["label"], d["poor"]
    cohort, exercise = d["cohort"], d["exercise"]

    lines: list[str] = []
    lines.append("# KIMORE 单库冒烟基线（**非正式 E1**，仅验证链路）\n")
    lines.append(f"- 特征缓存：`cache/kimore_features_v1.npz`；可用样本 {int(ok.sum())} / {len(ok)}；"
                 f"5 折被试分组（`splits.group_kfold`, seed={seed}）；Ridge alpha=100（标准化后）；HistGBR 默认超参。"
                 "标签 = 临床总分 TS（0–50）；二值化 poor = TS < 25。\n")

    def run_block(name: str, mask: np.ndarray) -> None:
        Xs, ys, gs, ps = X[mask], labels[mask], subs[mask], poor[mask]
        lines.append(f"\n## {name}  (n={len(ys)}，受试者 {len(set(gs.tolist()))})\n\n")
        lines.append("| 模型 | Spearman ρ | MAE | RMSE | R² | AUROC(poor) |\n|---|---|---|---|---|---|\n")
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
            lines.append(f"| {mname} | {spearman(ys, oof):.3f} | {mae(ys, oof):.3f} | {rmse(ys, oof):.3f} | "
                         f"{r2(ys, oof):.3f} | {auroc(ps, -oof):.3f} |\n")

    run_block("全部（episode 级）", ok)
    for c in ("CG", "GPP"):
        run_block(f"队列 {c}", ok & (cohort == c))
    lines.append("\n## 按练习（HistGBR 的 OOF 指标）\n\n| 练习 | n | Spearman ρ | MAE | AUROC(poor) |\n|---|---|---|---|---|\n")
    Xs, ys, gs, ps, exs = X[ok], labels[ok], subs[ok], poor[ok], exercise[ok]
    oof = np.zeros(len(ys))
    for tr, te in group_kfold(gs, 5, seed=seed):
        m = HistGradientBoostingRegressor(random_state=seed).fit(Xs[tr], ys[tr])
        oof[te] = m.predict(Xs[te])
    for e in ("Es1", "Es2", "Es3", "Es4", "Es5"):
        mm = exs == e
        lines.append(f"| {e} | {int(mm.sum())} | {spearman(ys[mm], oof[mm]):.3f} | {mae(ys[mm], oof[mm]):.2f} | "
                     f"{auroc(ps[mm], -oof[mm]):.3f} |\n")
    lines.append("\n> 注：仅为单次 seed 的池化 OOF 指标，未做嵌套调参/多 seed/bootstrap；数值不进入论文。"
                 "正式 E1 将按协议输出 Table 2；跨库 E2（FMS→KIMORE）待合并评估。\n")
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
