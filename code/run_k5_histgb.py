"""k-shot HistGBR calibration: how far does the feature-based primary model get with only
k target KIMORE participants' recordings?

Same draws as E3: rng = default_rng(2026 + 100*k + d), k participants drawn without replacement
(d = 0..19), training on all recordings of those participants, testing on the remaining
participants. Fixed small-data configuration (no nested tuning at this sample size):
HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
min_samples_leaf=5, l2_regularization=1.0) on the 184-dim 17-joint features, target TS/50.

Output: results/k5_histgb.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_core as ec  # noqa: E402
from metrics import auroc, spearman  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
KS = [1, 3, 5]
DRAWS = list(range(20))


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor

    ds = ec.load_dataset("kimore")
    X, y, g, poor = ds["X"], ds["y"], ds["g"], ds["poor"]
    y01 = y / ds["scale"]
    subs = np.array(sorted(set(g.tolist())))
    out = {"ks": KS, "n_draws": len(DRAWS), "cells": {}}
    for k in KS:
        rows = []
        for d in DRAWS:
            rng = np.random.default_rng(2026 + 100 * k + d)
            chosen = set(rng.choice(subs, size=k, replace=False).tolist())
            trm = np.isin(g, list(chosen))
            tem = ~trm
            m = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.05, max_leaf_nodes=7,
                                              min_samples_leaf=1, l2_regularization=1.0,
                                              random_state=1000 * k + d)
            m.fit(X[trm], y01[trm])
            p = m.predict(X[tem])
            rows.append({"draw": d, "rho": float(spearman(y[tem], p)),
                         "auc": float(auroc(poor[tem], -p)),
                         "n_train": int(trm.sum()), "n_test": int(tem.sum())})
        r = np.array([x["rho"] for x in rows])
        a = np.array([x["auc"] for x in rows])
        out["cells"][str(k)] = {"rho_mean": float(r.mean()), "rho_sd": float(r.std(ddof=1)),
                                "auc_mean": float(a.mean()), "auc_sd": float(a.std(ddof=1)),
                                "rows": rows}
        print(f"k={k}: rho {r.mean():+.3f} ± {r.std(ddof=1):.3f}, AUC {a.mean():.3f} ± {a.std(ddof=1):.3f}")
    (RES / "k5_histgb.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
