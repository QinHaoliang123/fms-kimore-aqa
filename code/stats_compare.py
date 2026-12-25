"""配对统计检验：同一 (seed, fold) 测试集上各方法的 Spearman ρ，Wilcoxon 符号秩 + Holm 校正。

  * 每个方法在每个 (seed, fold) 上的测试集 ρ（25 个配对单元）；
  * 对每个数据集：所有方法两两比较（m(m-1)/2 对），以及“每个方法 vs 该数据集最优方法”；
  * Holm 校正族：同一数据集内的全部成对比较。
输出：results/stats_wilcoxon.json + 打印摘要。
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_core as ec  # noqa: E402
from metrics import spearman  # noqa: E402
from splits import group_kfold  # noqa: E402

TAB_KEYS = ["mean", "item", "ridge", "histgb"]
DEEP_KEYS = ["skelgcn", "stgcnpp", "ctrgcn", "tt"]
ORDER = TAB_KEYS + DEEP_KEYS


def fold_rhos(key: str):
    ds = ec.load_dataset(key)
    folds = {s: list(group_kfold(ds["g"], 5, seed=s)) for s in range(5)}
    out = {}
    for m in ORDER:
        p = ec.RESULTS / f"oof_e1_{key}_{m}.npz"
        if not p.exists():
            continue
        oof = np.load(p)["oof"]
        if np.isnan(oof).any():
            continue
        vals = []
        for s in range(5):
            for f in range(5):
                te = folds[s][f][1]
                vals.append(spearman(ds["y"][te], oof[s][te].astype(float) * ds["scale"]))
        vals = np.array(vals, float)
        if not np.all(np.isfinite(vals)):
            # 常数预测（mean predictor）在某些折上 ρ 无定义，不进入配对检验
            out[m] = None
            continue
        out[m] = vals
    return {k: v for k, v in out.items() if v is not None}


def holm(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    running = 0.0
    for i, idx in enumerate(order):
        v = (n - i) * p[idx]
        running = max(running, v)
        adj[idx] = min(1.0, running)
    return adj


def main():
    from scipy.stats import wilcoxon
    res = {}
    for key in ("fms_front", "kimore"):
        fr = fold_rhos(key)
        ms = [m for m in ORDER if m in fr]
        pairs = list(combinations(ms, 2))
        rows = []
        for a, b in pairs:
            d = fr[a] - fr[b]
            if np.allclose(d, 0):
                stat, p = np.nan, 1.0
            else:
                stat, p = wilcoxon(fr[a], fr[b], zero_method="wilcox", alternative="two-sided")
            rows.append({"a": a, "b": b, "mean_diff_rho": float(d.mean()),
                         "n_a_better": int((d > 0).sum()), "p": float(p)})
        ps = [r["p"] for r in rows]
        adj = holm(ps)
        for r, q in zip(rows, adj):
            r["p_holm"] = float(q)
        best = max(ms, key=lambda m: np.mean(fr[m]))
        vs_best = []
        for r in rows:
            if r["a"] == best:
                vs_best.append({"method": r["b"], "diff": -r["mean_diff_rho"], "p": r["p"], "p_holm": r["p_holm"]})
            elif r["b"] == best:
                vs_best.append({"method": r["a"], "diff": r["mean_diff_rho"], "p": r["p"], "p_holm": r["p_holm"]})
        res[key] = {"best": best, "mean_fold_rho": {m: float(np.mean(v)) for m, v in fr.items()},
                    "sd_fold_rho": {m: float(np.std(v, ddof=1)) for m, v in fr.items()},
                    "pairs": rows, "vs_best": sorted(vs_best, key=lambda x: x["p"])}
        print(f"== {key}: best={best}")
        print("   mean fold ρ:", {m: round(float(np.mean(fr[m])), 3) for m in ms})
        for r in sorted(rows, key=lambda x: x["p"])[:8]:
            print(f"   {r['a']:7s} vs {r['b']:7s}: Δ={r['mean_diff_rho']:+.3f} p={r['p']:.3g} holm={r['p_holm']:.3g}")
    ec.save_json(ec.RESULTS / "stats_wilcoxon.json", res)


if __name__ == "__main__":
    main()
