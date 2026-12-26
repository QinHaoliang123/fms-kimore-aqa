"""Subject-level bootstrap CIs for the native 25-joint transfer cells (M8b).

Reads the tuned configurations stored by v17_joint25.py, refits each source
model once (5 seeds for HistGBR, deterministic Ridge), and bootstraps target
participants (2,000 resamples) using the seed-averaged prediction.
Output: results/v17_joint25_ci.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_core as ec

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v17_joint25 import load25, TARGETS, SEEDS

RES = ec.RESULTS
RNG = np.random.default_rng(20261226)
N_BOOT = 2000

main = json.loads((RES / "v17_joint25.json").read_text(encoding="utf-8"))
transfer = main["transfer"]
ds_all = {k: load25(k) for k in TARGETS}

out = {}
for src in TARGETS:
    d = ds_all[src]
    for tgt in TARGETS:
        if tgt == src:
            continue
        t = ds_all[tgt]
        y = t["y"].astype(float)
        g = t["g"].astype(str)
        subs = np.array(sorted(set(g.tolist())))
        idx = {s: np.where(g == s)[0] for s in subs}
        cell = transfer[f"{src}->{tgt}"]
        out[f"{src}->{tgt}"] = {}
        for meth in ("histgb", "ridge"):
            params = cell[meth]["params"]
            if meth == "histgb":
                preds = []
                for seed in SEEDS:
                    m = HistGradientBoostingRegressor(random_state=seed, **params["cfg"]).fit(d["X"], d["y"])
                    preds.append(m.predict(t["X"]))
                p = np.mean(preds, axis=0)
            else:
                m = make_pipeline(StandardScaler(), Ridge(alpha=float(params["alpha"]))).fit(d["X"], d["y01"])
                p = m.predict(t["X"])
            point = float(spearmanr(y, p).statistic)
            boots = []
            for _ in range(N_BOOT):
                pick = RNG.choice(subs, len(subs), replace=True)
                ii = np.concatenate([idx[s] for s in pick])
                if np.ptp(y[ii]) == 0 or np.ptp(p[ii]) == 0:
                    continue
                boots.append(spearmanr(y[ii], p[ii]).statistic)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            out[f"{src}->{tgt}"][meth] = {"rho": point, "ci": [float(lo), float(hi)],
                                          "n_subjects": int(len(subs)), "n_boot": len(boots)}
            print(f"{meth:6s} {src:10s}->{tgt:10s} rho={point:+.3f} [{lo:+.3f}, {hi:+.3f}] "
                  f"(n_subj={len(subs)})", flush=True)

(RES / "v17_joint25_ci.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("saved", RES / "v17_joint25_ci.json")
