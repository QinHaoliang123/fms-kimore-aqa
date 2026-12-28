"""v0.17 adaptation uncertainty (review M4): per-draw metrics and two bootstraps.

Reads the per-draw test-set predictions of results/v20_e3_preds.npz (Temporal
Transformer regimes) and results/v17_histgb_preds.npz (k-shot and joint HistGBR),
both on the same 20 draws per k. Reports for every regime and k:

  * mean ± SD over the 20 draws (rho, AUROC);
  * paired difference against no adaptation;
  * a draw-level bootstrap CI (20,000 resamples of the 20 draws; the interval used in v0.16);
  * a subject-level cluster bootstrap CI (B = 2,000; resample the 76 KIMORE participants
    with replacement, then average the paired difference over the draws in which the
    resampled participants are in the test set).

Output: results/v20_boot.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_core as ec  # noqa: E402
from metrics import auroc  # noqa: E402

RES = ec.RESULTS
KS = [1, 3, 5]
DRAWS = list(range(20))
DEEP_REG = ["none", "linear", "adapter", "lora", "full"]
HIST_REG = ["kshot", "joint", "jointw"]
REGIMES = DEEP_REG + HIST_REG
N_BOOT_DRAW = 20000
N_BOOT_CLUSTER = 2000


def _rho_fast(ry, rp):
    a = ry - ry.mean()
    b = rp - rp.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else np.nan


def main():
    kd = ec.load_dataset("kimore")
    y, poor, g = kd["y"], kd["poor"], kd["g"]
    subs = np.array(sorted(set(g.tolist())))
    sub_idx = {s: np.where(g == s)[0] for s in subs}
    deep = np.load(RES / "v20_e3_preds.npz")
    hist = np.load(RES / "v17_histgb_preds.npz")

    preds, tem = {}, {}
    for k in KS:
        for d in DRAWS:
            tem[(k, d)] = deep[f"tem_{k}_{d}"]
            for r in REGIMES:
                src = deep if r in DEEP_REG else hist
                preds[(r, k, d)] = np.asarray(src[f"{r}_{k}_{d}"], dtype=float)

    out = {"ks": KS, "draws": DRAWS, "n_boot_draw": N_BOOT_DRAW,
           "n_boot_cluster": N_BOOT_CLUSTER, "cells": {}}
    rng = np.random.default_rng(20261226)

    # ---- per-draw metrics + draw-level paired bootstrap --------------------
    cells_all = {}
    for k in KS:
        cells = {}
        for r in REGIMES:
            rr = np.array([spearmanr(y[tem[(k, d)]], preds[(r, k, d)]).statistic for d in DRAWS])
            aa = np.array([auroc(poor[tem[(k, d)]], -preds[(r, k, d)]) for d in DRAWS])
            cells[r] = {"rho_mean": float(rr.mean()), "rho_sd": float(rr.std(ddof=1)),
                        "auc_mean": float(aa.mean()), "auc_sd": float(aa.std(ddof=1)),
                        "rho_per_draw": rr.tolist(), "auc_per_draw": aa.tolist()}
        for r in REGIMES:
            if r == "none":
                continue
            diffs = np.array([cells[r]["rho_per_draw"][d] - cells["none"]["rho_per_draw"][d]
                              for d in range(20)])
            bs = rng.choice(diffs, (N_BOOT_DRAW, 20), replace=True).mean(1)
            cells[r]["diff_vs_none"] = {
                "mean": float(diffs.mean()),
                "draw_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                "n_draws_higher": int((diffs > 0).sum())}
        cells_all[k] = cells

    # ---- subject-level cluster bootstrap -----------------------------------
    # precompute ranks of y on the full index for speed? ranks must be within subset.
    boot = {k: {r: np.full(N_BOOT_CLUSTER, np.nan) for r in REGIMES} for k in KS}
    for b in range(N_BOOT_CLUSTER):
        w = rng.multinomial(len(subs), np.full(len(subs), 1.0 / len(subs)))
        wmap = {s: int(w[i]) for i, s in enumerate(subs)}
        for k in KS:
            vals = {r: [] for r in REGIMES}
            for d in DRAWS:
                t = tem[(k, d)]
                test_sub = sorted(set(g[t].tolist()))
                parts = []
                for s in test_sub:
                    ws = wmap[s]
                    if ws > 0:
                        parts.extend([sub_idx[s]] * ws)
                if not parts:
                    continue
                idx = np.concatenate(parts)
                yv = y[idx]
                if np.ptp(yv) == 0:
                    continue
                ry = rankdata(yv)
                for r in REGIMES:
                    pv = preds[(r, k, d)][np.searchsorted(t, idx)]
                    vals[r].append(_rho_fast(ry, rankdata(pv)))
            for r in REGIMES:
                if vals[r]:
                    boot[k][r][b] = float(np.mean(vals[r]))
        if (b + 1) % 200 == 0:
            print("cluster bootstrap", b + 1, flush=True)

    for k in KS:
        cells = cells_all[k]
        for r in REGIMES:
            v = boot[k][r]
            v = v[np.isfinite(v)]
            cells[r]["cluster_ci_rho"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            if r != "none":
                dv = boot[k][r] - boot[k]["none"]
                dv = dv[np.isfinite(dv)]
                cells[r]["diff_vs_none"]["cluster_ci"] = [float(np.percentile(dv, 2.5)),
                                                          float(np.percentile(dv, 97.5))]
                cells[r]["diff_vs_none"]["cluster_mean"] = float(np.mean(dv))
                cells[r]["diff_vs_none"]["cluster_p_gt0"] = float(np.mean(dv > 0))
        out["cells"][str(k)] = cells

    (RES / "v20_boot.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    # console summary
    for k in KS:
        print(f"== k={k}")
        for r in REGIMES:
            c = out["cells"][str(k)][r]
            line = f"  {r:8s} rho {c['rho_mean']:+.3f}±{c['rho_sd']:.3f} auc {c['auc_mean']:.3f} clusterCI [{c['cluster_ci_rho'][0]:+.3f},{c['cluster_ci_rho'][1]:+.3f}]"
            if r != "none":
                dd = c["diff_vs_none"]
                line += f" | diff {dd['mean']:+.3f} draw[{dd['draw_ci'][0]:+.3f},{dd['draw_ci'][1]:+.3f}] cluster[{dd['cluster_ci'][0]:+.3f},{dd['cluster_ci'][1]:+.3f}] hi {dd['n_draws_higher']}/20"
            print(line)


if __name__ == "__main__":
    main()
