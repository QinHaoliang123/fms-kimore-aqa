"""Recompute full in-domain metric set for the long-budget TT E1 runs.

Reads results/deep_long/long60/tt_{key}_s{seed}_f{fold}.json (5 seeds x 5 folds)
and writes:
  results/v20_oof_e1_{key}_tt.npz   (5, N) out-of-fold predictions on the [0,1] scale
  results/v20_e1_summary.json       mean +/- SD over seeds of rho/mae/qwk/auc_poor
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
LONG = RES / "deep_long" / "long60"
import exp_core as ec


def main():
    out = {}
    for key in ("fms_front", "kimore"):
        ds = ec.load_dataset(key)
        n = len(ds["y"])
        oof = np.full((5, n), np.nan)
        for s in range(5):
            for f in range(5):
                r = json.load(open(LONG / f"tt_{key}_s{s}_f{f}.json", encoding="utf-8"))
                idx = np.asarray(r["test_idx"], dtype=int)
                oof[s, idx] = np.asarray(r["pred"], dtype=float)
            assert np.isfinite(oof[s]).all(), (key, s, int(np.isnan(oof[s]).sum()))
        np.savez_compressed(RES / f"v20_oof_e1_{key}_tt.npz", oof=oof)
        ms = [ec.metric_bundle(ds, oof[s]) for s in range(5)]
        summ = {}
        for k in ("rho", "mae", "rmse", "r2", "qwk", "auc_poor", "auc_high"):
            v = np.array([m[k] for m in ms], float)
            summ[k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)),
                       "per_seed": v.tolist()}
        out[key] = summ
        print(key, {k: (round(summ[k]["mean"], 3), round(summ[k]["sd"], 3))
                    for k in ("rho", "mae", "rmse", "r2", "qwk", "auc_poor", "auc_high")})
    (RES / "v20_e1_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
