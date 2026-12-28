"""E1 paired Wilcoxon comparisons with the long-budget TT out-of-fold predictions.

All other methods are read from the archived v0.19 result files
(OOF_E1_DIR, default: the 2026-12-24 workspace results directory); the Temporal
Transformer is replaced by results/v20_oof_e1_{key}_tt.npz (long-budget control).
Holm family: all pairwise comparisons within each dataset, as in stats_compare.py.
"""
from __future__ import annotations

import json
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
import exp_core as ec
from metrics import spearman
from splits import group_kfold

OOF_DIR = Path(os.environ.get("OOF_E1_DIR",
                              "C:/Users/Lenovo/WorkBuddy/2026-12-24-01-01-32/results"))
TAB_KEYS = ["mean", "item", "ridge", "histgb"]
DEEP_KEYS = ["skelgcn", "stgcnpp", "tt"]
ORDER = TAB_KEYS + DEEP_KEYS


def fold_rhos(key):
    ds = ec.load_dataset(key)
    folds = {s: list(group_kfold(ds["g"], 5, seed=s)) for s in range(5)}
    out = {}
    for m in ORDER:
        p = RES / f"v20_oof_e1_{key}_tt.npz" if m == "tt" else OOF_DIR / f"oof_e1_{key}_{m}.npz"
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
        if np.all(np.isfinite(vals)):
            out[m] = vals
    return out


def holm(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (n - i) * p[idx])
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
        adj = holm([r["p"] for r in rows])
        for r, q in zip(rows, adj):
            r["p_holm"] = float(q)
        best = max(ms, key=lambda m: np.mean(fr[m]))
        res[key] = {"best": best,
                    "mean_fold_rho": {m: float(np.mean(v)) for m, v in fr.items()},
                    "sd_fold_rho": {m: float(np.std(v, ddof=1)) for m, v in fr.items()},
                    "pairs": rows}
        print(f"== {key}: best={best}")
        print("   mean fold rho:", {m: round(float(np.mean(fr[m])), 3) for m in ms})
        for r in sorted(rows, key=lambda x: x["p_holm"]):
            if "histgb" in (r["a"], r["b"]) or "tt" in (r["a"], r["b"]):
                print(f"   {r['a']:7s} vs {r['b']:7s}: d={r['mean_diff_rho']:+.3f} n={r['n_a_better']} "
                      f"p={r['p']:.3g} holm={r['p_holm']:.3g}")
    (RES / "v20_stats_wilcoxon.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
