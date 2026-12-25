"""KIMORE 12 关节敏感性分析（去掉面部 5 个 Head 填充槽位）。

问题：KIMORE 的 Kinect v2 没有面部关节，`joint_map.KIMORE_TO_17` 把 nose/eyes/ears
五个槽位用 Head 关节填充，因此 184 维特征里有 5/17 的坐标统计来自同一帧的同一关节
（零独立信息）。本脚本检验结果是否依赖这些填充通道：

  * 17j（默认）：184 维，含面部 5 槽（Head 填充），质心为 17 槽均值；
  * 12j（limb-only）：139 维，只用 12 个实测肢体关节（`features.limb12_features`），
    质心只用这 12 个关节；关节角/对称性数值与 17j 相同（本来就只用肢体关节）。

协议：与冒烟一致，受试者分组 5 折 × 5 seeds（0–4），Ridge(α=100, 标准化) 与
HistGBR(默认超参)；每 seed 合并 OOF 计算 Spearman ρ / AUROC(poor) / MAE。
输出：research_plan/kimore_sens12.md。仍属敏感性/冒烟级证据，不替代正式 E1。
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
CACHE_17 = ROOT / "cache" / "kimore_features_v1.npz"
CACHE_12 = ROOT / "cache" / "kimore_features_limb12_v1.npz"
OUT_MD = ROOT / "research_plan" / "kimore_sens12.md"
N_DIM_12 = 139


def _extract_one(item):
    idx, path = item
    try:
        from features import limb12_features
        from kimore_dataset import prepare_sample

        seq = prepare_sample(path)
        return idx, limb12_features(seq).astype(np.float32), ""
    except Exception as e:  # noqa: BLE001
        return idx, None, f"{type(e).__name__}: {e}"


def build_cache(fresh: bool = False, workers: int = 6) -> None:
    from kimore_dataset import build_index

    if CACHE_12.exists() and not fresh:
        print("cache exists:", CACHE_12)
        return
    episodes, _, _ = build_index()
    CACHE_12.parent.mkdir(exist_ok=True)
    N = len(episodes)
    X = np.full((N, N_DIM_12), np.nan, dtype=np.float32)
    errs: list[str] = []
    items = [(i, e["path"]) for i, e in enumerate(episodes)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for idx, f, err in ex.map(_extract_one, items, chunksize=8):
            if f is None:
                errs.append(f"{episodes[idx]['path']}: {err}")
            else:
                X[idx] = f
    ok = ~np.isnan(X).any(axis=1)
    np.savez_compressed(
        CACHE_12, X=X, ok=ok,
        subject=np.array([e["subject"] for e in episodes]),
        exercise=np.array([e["exercise"] for e in episodes]),
        episode=np.array([e["episode"] for e in episodes]),
    )
    print(f"extracted {ok.sum()}/{N} ok, failed {len(errs)}, {time.time() - t0:.1f}s -> {CACHE_12}")
    for e in errs:
        print("  FAILED:", e)


def _seed_oof(model_name: str, X, y, g, seed: int) -> np.ndarray:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from splits import assert_disjoint, group_kfold

    oof = np.zeros(len(y), dtype=float)
    for tr, te in group_kfold(g, 5, seed=seed):
        assert_disjoint(g, tr, te)
        if model_name == "Ridge":
            m = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
        else:
            m = HistGradientBoostingRegressor(random_state=seed)
        m.fit(X[tr], y[tr])
        oof[te] = m.predict(X[te])
    return oof


def evaluate(seeds=range(5)) -> str:
    from metrics import auroc, mae, r2, rmse, spearman

    d17 = np.load(CACHE_17, allow_pickle=True)
    d12 = np.load(CACHE_12, allow_pickle=True)
    # 对齐校验：episode 级键必须完全一致
    assert list(d17["subject"]) == list(d12["subject"])
    assert list(d17["exercise"]) == list(d12["exercise"])
    assert list(d17["episode"]) == list(d12["episode"])
    ok = d17["ok"] & d12["ok"]
    X17 = d17["X"][ok].astype(float)
    X12 = d12["X"][ok].astype(float)
    y = d17["label"][ok].astype(float)
    g = d17["subject"][ok]
    poor = d17["poor"][ok]

    models = ("Ridge", "HistGBR")
    per_seed: dict[str, list[dict]] = {m: [] for m in models}
    for mname in models:
        for seed in seeds:
            rec = {}
            for tag, X in (("17j", X17), ("12j", X12)):
                oof = _seed_oof(mname, X, y, g, seed)
                rec[tag] = {
                    "rho": spearman(y, oof), "auc": auroc(poor, -oof),
                    "mae": mae(y, oof), "rmse": rmse(y, oof), "r2": r2(y, oof),
                }
            rec["seed"] = seed
            per_seed[mname].append(rec)

    L: list[str] = []
    L.append("# KIMORE 12 关节敏感性分析（去面部 5 槽的 Head 填充）\n\n")
    L.append(f"- 可用 episode {int(ok.sum())} / {len(ok)}；受试者 {len(set(g.tolist()))} 人；"
             f"5 折受试者分组 × {len(list(seeds))} seeds（{list(seeds)}）。"
             "17j = 184 维（含 5 面部槽，由 Head 填充），12j = 139 维（只用 12 个实测肢体关节，"
             "质心也只用这 12 个关节；关节角/对称性数值两者相同）。\n")
    L.append("- 模型：Ridge(α=100, StandardScaler) 与 HistGBR(默认超参)。每格为该 seed 合并 OOF 的指标，"
             "表中为 5 个 seed 的 mean ± sd；Δ = 12j − 17j（逐 seed 成对差）。\n")

    for mname in models:
        L.append(f"\n## {mname}\n\n")
        L.append("| 特征 | Spearman ρ | AUROC(poor) | MAE | RMSE | R² |\n|---|---|---|---|---|---|\n")
        for tag in ("17j", "12j"):
            vals = {k: np.array([r[tag][k] for r in per_seed[mname]], float)
                    for k in ("rho", "auc", "mae", "rmse", "r2")}
            L.append(f"| {tag} | {vals['rho'].mean():.3f} ± {vals['rho'].std(ddof=1):.3f} | "
                     f"{vals['auc'].mean():.3f} ± {vals['auc'].std(ddof=1):.3f} | "
                     f"{vals['mae'].mean():.2f} ± {vals['mae'].std(ddof=1):.2f} | "
                     f"{vals['rmse'].mean():.2f} ± {vals['rmse'].std(ddof=1):.2f} | "
                     f"{vals['r2'].mean():.3f} ± {vals['r2'].std(ddof=1):.3f} |\n")
        drho = np.array([r["12j"]["rho"] - r["17j"]["rho"] for r in per_seed[mname]])
        dauc = np.array([r["12j"]["auc"] - r["17j"]["auc"] for r in per_seed[mname]])
        L.append(f"\n- Δρ = {drho.mean():+.3f} ± {drho.std(ddof=1):.3f}（12j 更好 {int((drho > 0).sum())}/{len(drho)} seeds）；"
                 f"ΔAUROC = {dauc.mean():+.3f} ± {dauc.std(ddof=1):.3f}（12j 更好 {int((dauc > 0).sum())}/{len(dauc)} seeds）。\n")
        L.append("\n| seed | ρ(17j) | ρ(12j) | AUROC(17j) | AUROC(12j) |\n|---|---|---|---|---|\n")
        for r in per_seed[mname]:
            L.append(f"| {r['seed']} | {r['17j']['rho']:.3f} | {r['12j']['rho']:.3f} | "
                     f"{r['17j']['auc']:.3f} | {r['12j']['auc']:.3f} |\n")

    L.append("\n## 结论（自动判读）\n\n")
    for mname in models:
        drho = np.array([r["12j"]["rho"] - r["17j"]["rho"] for r in per_seed[mname]])
        dauc = np.array([r["12j"]["auc"] - r["17j"]["auc"] for r in per_seed[mname]])
        d = np.abs(drho.mean())
        lvl = "可忽略" if d < 0.01 else ("小" if d < 0.03 else "不可忽略")
        L.append(f"- {mname}：|Δρ| = {d:.3f}（{lvl}），|ΔAUROC| = {abs(dauc.mean()):.3f}；"
                 f"seed 间 sd 分别为 {drho.std(ddof=1):.3f} / {dauc.std(ddof=1):.3f}。\n")
    L.append("\n- 说明：两种特征下关节角与对称性特征完全相同，差异只来自坐标统计/动态项的关节集合与归一化质心，"
             "因此 Δ 反映的是“面部 Head 副本通道 + 质心偏移”对结果的净影响；"
             "若 Δ 在 seed 波动量级内，正文可写“结果对 5 个填充槽位不敏感”，并在附录给出该表。\n")
    text = "".join(L)
    OUT_MD.parent.mkdir(exist_ok=True)
    OUT_MD.write_text(text, encoding="utf-8")
    return text


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    build_cache(a.fresh, a.workers)
    print(evaluate())


if __name__ == "__main__":
    main()
