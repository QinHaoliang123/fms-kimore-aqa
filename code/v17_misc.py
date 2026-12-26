"""v0.17 miscellaneous analyses (review M6, M7, M8c and duration facts).

1. Occlusion agreement: 96-cell (12 joints x 8 windows) Spearman between FMS and KIMORE,
   per-window agreement, permutation tests (10,000 label permutations) and cell bootstrap;
   plus a 12-joint permutation test for the 0.720 same-model agreement.
2. QWK binning sensitivity on KIMORE (51 / 11 / 5 bins) and FMS (4 bins), from the
   published out-of-fold predictions.
3. In-domain vs transfer correlation across the five KIMORE exercises and seven FMS families.
4. Duration / frame-count distributions from the QC tables.

Output: results/v17_misc.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import qwk  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
CACHE = ROOT / "cache"


def occlusion():
    z = np.load(RES / "e6_attr_histgb.npz")
    A, B = z["jp_fms"], z["jp_kim"]
    assert A.shape == B.shape == (12, 8)
    rho96 = float(spearmanr(A.ravel(), B.ravel()).statistic)
    per_win = [float(spearmanr(A[:, j], B[:, j]).statistic) for j in range(8)]
    rng = np.random.default_rng(7)
    n_perm = 10000
    # joint-row permutation (same joint relabelling in every window)
    null = np.empty(n_perm)
    for i in range(n_perm):
        perm = rng.permutation(12)
        null[i] = spearmanr(A.ravel(), B[perm, :].ravel()).statistic
    p_pos_joint = float((1 + (null >= rho96).sum()) / (n_perm + 1))
    p_two_joint = float((1 + (np.abs(null) >= abs(rho96)).sum()) / (n_perm + 1))
    # cell permutation
    null_c = np.empty(n_perm)
    bf = B.ravel()
    for i in range(n_perm):
        null_c[i] = spearmanr(A.ravel(), rng.permutation(bf)).statistic
    p_two_cell = float((1 + (np.abs(null_c) >= abs(rho96)).sum()) / (n_perm + 1))
    # cell bootstrap
    af, bf2 = A.ravel(), B.ravel()
    boots = []
    for i in range(2000):
        idx = rng.integers(0, 96, 96)
        boots.append(spearmanr(af[idx], bf2[idx]).statistic)
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]

    # 12-joint same-model agreement 0.720: permutation test on 12 labels
    v = z["fms_v"][0] / 1.0
    fk = z["fms_on_kim"][0]
    obs = float(spearmanr(v, fk).statistic)
    null12 = np.array([spearmanr(v, rng.permutation(fk)).statistic for _ in range(n_perm)])
    p12 = float((1 + (null12 >= obs).sum()) / (n_perm + 1))
    p12_two = float((1 + (np.abs(null12) >= abs(obs)).sum()) / (n_perm + 1))

    return {
        "rho_96": rho96, "ci_96_cells_boot": ci,
        "per_window_rho": per_win,
        "per_window_mean": float(np.mean(per_win)),
        "per_window_positive": int(sum(1 for x in per_win if x > 0)),
        "perm_p_two_sided_joint_rows": p_two_joint,
        "perm_p_one_sided_positive_joint_rows": p_pos_joint,
        "perm_p_two_sided_cells": p_two_cell,
        "null_joint_rows_mean": float(null.mean()), "null_joint_rows_sd": float(null.std(ddof=1)),
        "same_model_12j_rho": obs, "same_model_12j_perm_p_one_sided": p12,
        "same_model_12j_perm_p_two_sided": p12_two,
        "same_model_12j_null_sd": float(null12.std(ddof=1)),
    }


def qwk_sensitivity():
    out = {}
    kd = np.load(RES / "oof_e1_kimore_histgb.npz")
    yk = np.load(CACHE / "kimore_features_v1.npz", allow_pickle=True)["label"].astype(float)
    oof = kd["oof"].astype(float) * 50.0
    res = {}
    for name, width, ncls in [("51 bins (published)", 1, 51), ("11 bins (width 5)", 5, 11),
                              ("5 bins (width 10)", 10, 5)]:
        vals = []
        for s in range(oof.shape[0]):
            yt = np.clip(np.rint(yk / width), 0, ncls - 1).astype(int)
            yp = np.clip(np.rint(oof[s] / width), 0, ncls - 1).astype(int)
            vals.append(qwk(yt, yp, ncls))
        res[name] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)),
                     "per_seed": [float(x) for x in vals]}
    out["kimore_histgb"] = res
    fd = np.load(RES / "oof_e1_fms_front_histgb.npz")
    yf = np.load(CACHE / "fms_features_v1.npz", allow_pickle=True)
    m = yf["ok"] & (yf["view"] == "front")
    yfv = yf["label"][m].astype(float)
    of = fd["oof"].astype(float) * 3.0
    vals = []
    for s in range(of.shape[0]):
        yt = np.clip(np.rint(yfv), 0, 3).astype(int)
        yp = np.clip(np.rint(of[s]), 0, 3).astype(int)
        vals.append(qwk(yt, yp, 4))
    out["fms_front_histgb"] = {"4 bins (published)": {"mean": float(np.mean(vals)),
                                                     "sd": float(np.std(vals, ddof=1))}}
    return out


def exercise_tension():
    kim = {"Es1": (0.580, -0.091), "Es2": (0.709, -0.195), "Es3": (0.687, -0.071),
           "Es4": (0.702, 0.109), "Es5": (0.749, -0.307)}
    fms = {"active_straight_leg_raise": (0.453, 0.093), "deep_squat": (0.375, -0.039),
           "hurdle_step": (0.310, -0.003), "inline_lunge": (0.291, -0.120),
           "rotary_stability": (0.224, 0.062), "shoulder_mobility": (0.300, 0.148),
           "trunk_stability_pushup": (0.162, -0.068)}
    out = {}
    for name, d in [("kimore_exercises", kim), ("fms_families", fms)]:
        a = np.array([v[0] for v in d.values()])
        b = np.array([v[1] for v in d.values()])
        out[name] = {"n": len(a), "spearman_indomain_vs_transfer": float(spearmanr(a, b).statistic)}
    out["kimore_detail"] = kim
    out["fms_detail"] = fms
    return out


def durations():
    fq = json.load(open(CACHE / "fms_qc_rows.json"))
    kq = json.load(open(CACHE / "kimore_qc_rows.json"))
    fn = np.array([r["n_frames"] for r in fq], float)
    kn = np.array([r["n_frames"] for r in kq if r.get("ok", True)], float)
    kd = np.array([r["duration_s"] for r in kq if r.get("ok", True)], float)
    out = {
        "fms_frames": {"min": float(fn.min()), "q25": float(np.percentile(fn, 25)),
                       "median": float(np.median(fn)), "q75": float(np.percentile(fn, 75)),
                       "max": float(fn.max()),
                       "seconds_at_30fps": [float(fn.min() / 30), float(np.median(fn) / 30),
                                            float(fn.max() / 30)]},
        "kimore_frames": {"min": float(kn.min()), "q25": float(np.percentile(kn, 25)),
                          "median": float(np.median(kn)), "q75": float(np.percentile(kn, 75)),
                          "max": float(kn.max())},
        "kimore_seconds": {"min": float(kd.min()), "q25": float(np.percentile(kd, 25)),
                           "median": float(np.median(kd)), "q75": float(np.percentile(kd, 75)),
                           "max": float(kd.max())},
    }
    return out


def main():
    out = {"occlusion": occlusion(), "qwk": qwk_sensitivity(),
           "exercise_tension": exercise_tension(), "durations": durations()}
    (RES / "v17_misc.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("occlusion", "exercise_tension", "durations")}, indent=1)[:3000])
    print(json.dumps(out["qwk"], indent=1))


if __name__ == "__main__":
    main()
