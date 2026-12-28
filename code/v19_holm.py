"""v0.19 analysis A: Holm correction for the twelve paired k-shot comparisons.

Reads the per-draw adaptation records (results/v17_e3_records.json; 20 draws x 3 k),
computes the paired difference of each regime against no adaptation on the same draw,
and tests with a two-sided Wilcoxon signed-rank test (for reference also the exact
sign-flip permutation test). Holm-adjusts the twelve p-values across the whole family.

Output: results/v19_holm_adapt.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

REGIMES = ["linear", "adapter", "lora", "full"]
KS = [1, 3, 5]


def signflip_p(d: np.ndarray) -> float:
    """Exact two-sided sign-flip permutation p-value for the mean of paired differences."""
    sums = np.zeros(1)
    for v in d:
        sums = np.concatenate([sums + v, sums - v])
    obs = abs(float(np.mean(d)))
    return float(np.mean(np.abs(sums / len(d)) >= obs - 1e-12))


def holm(ps):
    ps = np.asarray(ps, float)
    m = len(ps)
    order = np.argsort(ps)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[idx]))
        adj[idx] = running
    return adj


def main():
    recs = json.load(open(RES / "v17_e3_records.json", encoding="utf-8"))
    by = {k: [r for r in recs if r["k"] == k] for k in KS}
    rows = []
    for k in KS:
        assert len(by[k]) == 20
        none = np.array([r["none"]["rho"] for r in by[k]])
        for reg in REGIMES:
            v = np.array([r[reg]["rho"] for r in by[k]])
            d = v - none
            w = wilcoxon(d, alternative="two-sided", mode="exact")
            rows.append({
                "k": k, "regime": reg,
                "mean_diff": float(d.mean()), "sd_diff": float(d.std(ddof=1)),
                "n_positive": int((d > 0).sum()),
                "wilcoxon_W": float(w.statistic), "p_raw": float(w.pvalue),
                "p_signflip_raw": signflip_p(d),
            })
    for key, out_key in [("p_raw", "p_holm_wilcoxon"), ("p_signflip_raw", "p_holm_signflip")]:
        adj = holm([r[key] for r in rows])
        for r, a in zip(rows, adj):
            r[out_key] = float(a)

    out = {"n_draws": 20, "n_comparisons": len(rows), "rows": rows,
           "min_p_holm_wilcoxon": float(min(r["p_holm_wilcoxon"] for r in rows)),
           "min_p_holm_signflip": float(min(r["p_holm_signflip"] for r in rows))}
    (RES / "v19_holm_adapt.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for r in rows:
        print(f"k={r['k']} {r['regime']:8s} d={r['mean_diff']:+.3f} pos={r['n_positive']}/20 "
              f"p_raw={r['p_raw']:.4f} p_holm={r['p_holm_wilcoxon']:.4f} "
              f"p_sf_holm={r['p_holm_signflip']:.4f}")
    print("min Holm (Wilcoxon):", out["min_p_holm_wilcoxon"])
    print("min Holm (sign-flip):", out["min_p_holm_signflip"])


if __name__ == "__main__":
    main()
