# -*- coding: utf-8 -*-
"""Participant-cluster bootstrap CIs for the long-budget zero-shot cells (all three backbones).

Run from the repository root:  python code/v29_boot_gcn.py
Writes results/v29_deep_long_gcn_boot.json.  Seed-averaged prediction per cell, 5000 resamples of
target participants ("g"), percentiles 2.5 / 97.5.  Also CIs for the item-controlled partial rho.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, rankdata

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "code"))
import v29_long_control_gcn as G  # noqa: E402
R, ec = G.R, G.ec
LONG = R.ROOT / "results" / "deep_long" / "long60"
SEEDS = [0, 1, 2, 3, 4]
B = 5000

dt = {k: ec.load_dataset(k) for k in R.SOURCES}
d01 = {k: R.load_full_ds(k) for k in R.SOURCES}


def partial_item(y, p, item):
    ry, rp = rankdata(y), rankdata(p)
    yc, pc = np.zeros_like(ry), np.zeros_like(rp)
    for it in np.unique(item):
        m = item == it
        yc[m] = ry[m] - ry[m].mean()
        pc[m] = rp[m] - rp[m].mean()
    return float(np.corrcoef(yc, pc)[0, 1])


def boot(y, p, item, g, rng):
    ug = np.unique(g)
    idx_by = {u: np.where(g == u)[0] for u in ug}
    rho0, par0 = float(spearmanr(y, p).statistic), partial_item(y, p, item)
    rs, ps = [], []
    n = len(ug)
    for _ in range(B):
        pick = rng.integers(0, n, n)
        ix = np.concatenate([idx_by[ug[i]] for i in pick])
        yy, pp, ii = y[ix], p[ix], item[ix]
        rs.append(float(spearmanr(yy, pp).statistic))
        ps.append(partial_item(yy, pp, ii))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"rho": rho0, "ci_rho": q(rs), "partial_item": par0, "ci_partial": q(ps),
            "n": int(len(y)), "n_subjects": int(n)}


out = {}
for m in ("skelgcn", "stgcnpp", "tt"):
    seeds = [s for s in SEEDS if (LONG / f"e2_{m}_fms_front_s{s}.json").exists()
             and (LONG / f"e2_{m}_fms_side_s{s}.json").exists()
             and (LONG / f"e2_{m}_kimore_s{s}.json").exists()]
    if len(seeds) < 5:
        print(m, "only", len(seeds), "seeds -> skipped")
        continue
    cells = {}
    for src in R.SOURCES:
        for tgt in R.SOURCES:
            if src == tgt:
                continue
            t0 = time.time()
            ps = []
            for s in seeds:
                r = json.loads((LONG / f"e2_{m}_{src}_s{s}.json").read_text(encoding="utf-8"))
                ps.append(np.asarray(r["preds"][tgt], float))
            p = np.mean(ps, axis=0)
            rng = np.random.default_rng(20261230 + 1000 * ("skelgcn", "stgcnpp", "tt").index(m) + 100 * len(cells) + 7)
            cells[f"{src}->{tgt}"] = boot(d01[tgt]["y01"], p, dt[tgt]["item"], dt[tgt]["g"], rng)
            print(m, src, tgt, round(cells[f"{src}->{tgt}"]["rho"], 3),
                  [round(x, 3) for x in cells[f"{src}->{tgt}"]["ci_rho"]], f"{time.time()-t0:.0f}s", flush=True)
    out[m] = {"seeds": seeds, "cells": cells}

(REPO / "results" / "v29_deep_long_gcn_boot.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("written")
