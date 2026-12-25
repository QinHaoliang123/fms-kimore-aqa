"""E3（20 draws）配对差值：每个适配方案 vs 不更新（none）的配对 ρ 差值及不确定性。

协议：对每个 (regime, k)，以 draw 为配对单元：d_i = ρ_regime(draw i, k) − ρ_none(draw i, k)，
n = 20。报告差值均值、差值 SD、bootstrap 95% 百分位区间（resample draws，20000 次，固定种子）、
Wilson/t 区间（n=20，t 分布 df=19）、d>0 的 draw 数；另给单样本 Wilcoxon p 作为探索性参考
（未做多重比较校正）。

输入：results/e3_adapt_tt.json（draws=20）
输出：results/e3_paired_diffs.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
REGIMES = ["linear", "adapter", "lora", "full"]
KS = [1, 3, 5]
N_BOOT = 20000
BOOT_SEED = 20261225


def boot_ci(x, n_boot=N_BOOT, seed=BOOT_SEED, alpha=0.05):
    rng = np.random.default_rng(seed)
    n = len(x)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def main():
    from scipy.stats import t as tdist, wilcoxon

    d = json.loads((RESULTS / "e3_adapt_tt.json").read_text(encoding="utf-8"))
    recs = d["records"]
    draws = sorted({r["draw"] for r in recs})
    by = {(r["draw"], r["k"], reg): r[reg] for r in recs for reg in ["none"] + REGIMES}
    out = {"model": d["model"], "n_draws": len(draws), "ks": KS, "n_boot": N_BOOT,
           "boot_seed": BOOT_SEED, "regimes": {}}
    for reg in ["none"] + REGIMES:
        out["regimes"][reg] = {}
        for k in KS:
            v = np.array([by[(dr, k, reg)]["rho"] for dr in draws], float)
            a = np.array([by[(dr, k, reg)]["auc"] for dr in draws], float)
            cell = {"rho_mean": float(v.mean()), "rho_sd": float(v.std(ddof=1)),
                    "auc_mean": float(a.mean()), "auc_sd": float(a.std(ddof=1))}
            if reg != "none":
                base = np.array([by[(dr, k, "none")]["rho"] for dr in draws], float)
                diff = v - base
                m, sd = float(diff.mean()), float(diff.std(ddof=1))
                half = float(tdist.ppf(0.975, len(diff) - 1) * sd / np.sqrt(len(diff)))
                try:
                    stat, p = wilcoxon(diff)
                    p = float(p)
                except Exception:  # noqa: BLE001
                    p = float("nan")
                lo, hi = boot_ci(diff)
                cell["diff_vs_none"] = {
                    "mean": m, "sd": sd, "ci95_boot": [lo, hi],
                    "ci95_t": [m - half, m + half], "n_pos": int((diff > 0).sum()),
                    "wilcoxon_p": p,
                }
            out["regimes"][reg][str(k)] = cell
    (RESULTS / "e3_paired_diffs.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    print(f"{'regime':8s} {'k':>2s} {'rho':>16s} {'auc':>6s}  {'diff vs none (95% boot CI)':>34s} {'n+':>4s}  p_W")
    for k in KS:
        for reg in ["none"] + REGIMES:
            c = out["regimes"][reg][str(k)]
            if reg == "none":
                print(f"{reg:8s} {k:2d} {c['rho_mean']:+.3f} ± {c['rho_sd']:.3f}  {c['auc_mean']:.3f}"
                      f"  {'—':>34s}")
            else:
                df = c["diff_vs_none"]
                print(f"{reg:8s} {k:2d} {c['rho_mean']:+.3f} ± {c['rho_sd']:.3f}  {c['auc_mean']:.3f}"
                      f"  {df['mean']:+.3f} [{df['ci95_boot'][0]:+.3f}, {df['ci95_boot'][1]:+.3f}]"
                      f"  {df['n_pos']:2d}/20  {df['wilcoxon_p']:.3g}")
        print()


if __name__ == "__main__":
    main()
