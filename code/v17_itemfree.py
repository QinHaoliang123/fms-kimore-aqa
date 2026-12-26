"""v0.17 item-free transfer analysis (review M1).

Removes the item-difficulty shortcut that inflated the FMS-side in-domain rho:
labels are centred within item on the source before training, and evaluated
against within-item-centred labels on the target.

  * item-free in-domain rho (5 seeds x 5 folds, pooled OOF) on FMS-front, FMS-side, KIMORE
  * item-free zero-shot transfer rho (4 cells), with the same cells also evaluated on raw labels
  * partial Spearman (controlling item) of the published raw-label transfer predictions
  * variance-decomposition upper bound on FMS-front

Output: results/v17_itemfree.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_core as ec  # noqa: E402
from metrics import spearman  # noqa: E402
from splits import group_kfold  # noqa: E402

RES = ec.RESULTS
SEEDS = list(range(5))
NAMES = ["fms_front", "fms_side", "kimore"]


def item_center(y, item):
    y = np.asarray(y, float)
    out = np.empty_like(y)
    for it in np.unique(item):
        m = item == it
        out[m] = y[m] - y[m].mean()
    return out


def partial_spearman(y, p, item):
    ry = rankdata(y).astype(float)
    rp = rankdata(p).astype(float)
    for it in np.unique(item):
        m = item == it
        ry[m] -= ry[m].mean()
        rp[m] -= rp[m].mean()
    den = np.sqrt((ry ** 2).sum() * (rp ** 2).sum())
    return float((ry * rp).sum() / den) if den > 0 else float("nan")


def _load():
    ds = {n: ec.load_dataset(n) for n in NAMES}
    for n in NAMES:
        ds[n]["yc"] = item_center(ds[n]["y"], ds[n]["item"])
        ds[n]["yc01"] = ds[n]["yc"] / ds[n]["scale"]
    return ds


def cfg_task(name):
    from sklearn.ensemble import HistGradientBoostingRegressor
    ds = _load()[name]
    cfg, _, recs = ec.fit_histgb_tuned(ds["X"], ds["yc01"], ds["g"], seed=0)
    return name, cfg


def indomain_task(args):
    name, seed, cfg = args
    from sklearn.ensemble import HistGradientBoostingRegressor
    ds = _load()[name]
    X, g = ds["X"], ds["g"]
    oof = np.zeros(len(g))
    for tr, te in group_kfold(g, 5, seed=seed):
        m = HistGradientBoostingRegressor(random_state=seed, **cfg).fit(X[tr], ds["yc01"][tr])
        oof[te] = m.predict(X[te])
    return name, seed, float(spearman(ds["yc"], oof))


def transfer_task(args):
    src, tgt, seed, cfg = args
    from sklearn.ensemble import HistGradientBoostingRegressor
    ds = _load()
    s, t = ds[src], ds[tgt]
    m = HistGradientBoostingRegressor(random_state=seed, **cfg).fit(s["X"], s["yc01"])
    p = m.predict(t["X"])
    return (src, tgt, seed, float(spearman(t["yc"], p)), float(spearman(t["y"], p)),
            float(partial_spearman(t["y"], p, t["item"])))


def main():
    workers = min(7, os.cpu_count() or 4)
    t0 = time.time()
    out = {"seeds": SEEDS, "cfg": {}, "indomain_itemfree": {}, "transfer": {}, "partial": {}}
    with ProcessPoolExecutor(max_workers=3) as ex:
        for name, cfg in ex.map(cfg_task, NAMES):
            out["cfg"][name] = cfg
            print("cfg", name, cfg, flush=True)

    jobs = [(n, s, out["cfg"][n]) for n in NAMES for s in SEEDS]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for name, seed, r in ex.map(indomain_task, jobs):
            out["indomain_itemfree"].setdefault(name, []).append((seed, r))
    for n in NAMES:
        vals = [r for _, r in sorted(out["indomain_itemfree"][n])]
        out["indomain_itemfree"][n] = {"rho_mean": float(np.mean(vals)),
                                       "rho_sd": float(np.std(vals, ddof=1)),
                                       "rho_per_seed": [float(x) for x in vals]}
        print("indomain item-free", n, f"{np.mean(vals):+.3f} ± {np.std(vals, ddof=1):.3f}", flush=True)

    tjobs = [(s, t, sd, out["cfg"][s]) for s in NAMES for t in NAMES if s != t for sd in SEEDS]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for src, tgt, seed, rc, rr, rp in ex.map(transfer_task, tjobs):
            out["transfer"].setdefault(f"{src}->{tgt}", []).append((seed, rc, rr, rp))
    for key, rows in out["transfer"].items():
        rows = sorted(rows)
        rc = [r[1] for r in rows]
        rr = [r[2] for r in rows]
        rp = [r[3] for r in rows]
        out["transfer"][key] = {
            "rho_itemfree_mean": float(np.mean(rc)), "rho_itemfree_sd": float(np.std(rc, ddof=1)),
            "rho_raw_eval_mean": float(np.mean(rr)), "rho_raw_eval_sd": float(np.std(rr, ddof=1)),
            "partial_spearman_mean": float(np.mean(rp)),
            "rho_itemfree_per_seed": [float(x) for x in rc]}
        print("transfer", key, f"{np.mean(rc):+.3f}", flush=True)

    # published raw-label transfer predictions, evaluated within item
    ds = _load()
    for src in NAMES:
        z = np.load(RES / f"e2_histgb_{src}.npz")
        for tgt in NAMES:
            if tgt == src:
                continue
            P = z[f"pred_{tgt}"]
            pp = [partial_spearman(ds[tgt]["y"], P[s], ds[tgt]["item"]) for s in range(P.shape[0])]
            raw = [float(spearman(ds[tgt]["y"], P[s])) for s in range(P.shape[0])]
            out["partial"][f"{src}->{tgt}"] = {
                "raw_rho_per_seed": raw, "raw_rho_mean": float(np.mean(raw)),
                "partial_rho_per_seed": [float(x) for x in pp],
                "partial_rho_mean": float(np.mean(pp))}

    rho_full, rho_item = 0.3620851192806677, 0.295273
    out["fms_bound"] = {"rho_full": rho_full, "rho_item": rho_item,
                        "upper_bound_itemfree": float(np.sqrt(max(rho_full ** 2 - rho_item ** 2, 0.0) /
                                                             (1 - rho_item ** 2)))}
    out["elapsed_s"] = time.time() - t0
    (RES / "v17_itemfree.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("done", out["elapsed_s"])


if __name__ == "__main__":
    main()
