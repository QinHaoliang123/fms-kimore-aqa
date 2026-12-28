"""Summarise the long-budget deep controls (results/deep_long/long60) into one JSON.

Output: results/v20_long_control.json with
  * indomain[model][key] = per-seed mean fold rho (mean +- SD over 5 seeds), per-seed OOF rho,
    in-sample training rho (mean +- SD over 25 runs) and pooled OOF rho over seeds;
  * transfer[model][source][target] = per-seed rho and AUROC (mean +- SD over 5 seeds);
  * budget comparison table rows (long vs short).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_core as ec  # noqa: E402
import run_deep_long as R  # noqa: E402
from metrics import auroc, spearman  # noqa: E402

RES = Path(__file__).resolve().parent.parent / "results"
TAG = "long60"
SEEDS = [0, 1, 2, 3, 4]


def main():
    d = RES / "deep_long" / TAG
    out = {"tag": TAG, "seeds": SEEDS, "indomain": {}, "transfer": {}}

    for key in ("fms_front", "kimore"):
        ds = R.load_full_ds(key)
        per_seed, oofs, trains = [], [], []
        oof_rank = []
        for s in SEEDS:
            rhos, oof = [], np.full(len(ds["y01"]), np.nan)
            for f in range(5):
                r = json.loads((d / f"tt_{key}_s{s}_f{f}.json").read_text(encoding="utf-8"))
                rhos.append(r["test_rho"])
                trains.append(r["train_rho"])
                oof[r["test_idx"]] = r["pred"]
            per_seed.append(float(np.mean(rhos)))
            oofs.append(float(spearman(ds["y01"], oof)))
            from scipy.stats import rankdata
            oof_rank.append(rankdata(oof))
        rank_avg = np.mean(oof_rank, axis=0)
        out["indomain"][key] = {
            "fold_mean_per_seed": per_seed,
            "rho_mean": float(np.mean(per_seed)), "rho_sd": float(np.std(per_seed, ddof=1)),
            "oof_per_seed": oofs,
            "oof_rankavg_rho": float(spearman(ds["y01"], rank_avg)),
            "train_rho_mean": float(np.mean(trains)), "train_rho_sd": float(np.std(trains, ddof=1)),
                "train_rho_min": float(np.min(trains)), "train_rho_max": float(np.max(trains)),
            "_diag": "per-seed value = mean of 5 fold rhos; train_rho from the 25 fold runs",
        }

    for src in R.SOURCES:
        dt = {k: ec.load_dataset(k) for k in R.SOURCES}
        dt01 = {k: R.load_full_ds(k) for k in R.SOURCES}
        cell = {}
        rho_s = {k: [] for k in R.SOURCES}
        auc_s = {k: [] for k in R.SOURCES}
        for s in SEEDS:
            r = json.loads((d / f"e2_tt_{src}_s{s}.json").read_text(encoding="utf-8"))
            for tg in R.SOURCES:
                p = np.asarray(r["preds"][tg], float)
                assert len(p) == len(dt[tg]["poor"])
                rho_s[tg].append(float(spearman(dt01[tg]["y01"], p)))
                auc_s[tg].append(float(auroc(dt[tg]["poor"], -p)))
        for tg in R.SOURCES:
            cell[tg] = {"rho_per_seed": rho_s[tg], "rho_mean": float(np.mean(rho_s[tg])),
                        "rho_sd": float(np.std(rho_s[tg], ddof=1)),
                        "auc_mean": float(np.mean(auc_s[tg])), "auc_sd": float(np.std(auc_s[tg], ddof=1))}
        out["transfer"][src] = cell

    (RES / "v20_long_control.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["indomain"], indent=1))
    for src, cell in out["transfer"].items():
        print(src, {k: (round(v["rho_mean"], 3), round(v["auc_mean"], 3)) for k, v in cell.items()})


if __name__ == "__main__":
    main()
