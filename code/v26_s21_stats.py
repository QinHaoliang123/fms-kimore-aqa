# -*- coding: utf-8 -*-
"""Deterministic recomputation of every number in Table S21.

The table is a sensitivity check on temporal aggregation: each KIMORE recording is cut
into single repetitions by an automated phase detector (code/v26_repeat_probe.py), each
segment is resampled to 64 frames, the model is applied unchanged and segment scores are
averaged per recording.

Inputs (prediction arrays archived in the repository, results/):
  results/v26_repeat_probe_histgb_preds.npz   pw, pp, pr (386,), y, ok, strict
        Feature + HistGBR trained on FMS-front; predictions on KIMORE for the whole
        recording (pw), the phase-segmented recording (pp) and the equal five-way cut (pr).
        HistGradientBoostingRegressor is deterministic for fixed data and configuration,
        so the five seeds of the protocol give identical predictions.
  results/v26_repeat_probe_tt_preds.npz       PW, PS, PR (20, 386), y, ok, strict
        Long-budget Temporal Transformer, 20 full-source checkpoints; seeds 0-4 are the
        five models of Table 5, seeds 0-19 the source models of Section 3.4.
  results/v26_repeat_probe_qc.npy             (386, 3): number of segments, length CV, coverage
Output
  results/v26_s21_stats.json

Definitions
  * Cell = Spearman rho on the QC subset (or the strict subset).
  * Feature + HistGBR: rho of the (seed-invariant) prediction vector.
  * Temporal Transformer: mean over seeds 0-4 of the per-seed Spearman rho.
  * Paired difference = rho(segmented) - rho(whole). For the Temporal Transformer it is the
    mean over seeds 0-4 of the per-seed difference (bootstrap resamples records and keeps
    the five seeds paired).
  * Intervals: 5,000 record-level bootstrap resamples drawn once from
    numpy.random.RandomState(0) and reused for every statistic of a subset; percentile method.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "v26_s21_stats.json"
N_BOOT = 5000
BSEED = 0
TT_SEEDS = list(range(5))       # the five models of Table 5
TT_SEEDS_ALL = list(range(20))  # the twenty source models of Section 3.4


def rho(a, b):
    return float(spearmanr(a, b).statistic)


def pct(vals):
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    h = np.load(RES / "v26_repeat_probe_histgb_preds.npz", allow_pickle=True)
    t = np.load(RES / "v26_repeat_probe_tt_preds.npz", allow_pickle=True)
    qc = np.load(RES / "v26_repeat_probe_qc.npy")
    ok, strict, y = h["ok"].astype(bool), h["strict"].astype(bool), h["y"].astype(float)
    assert np.array_equal(ok, t["ok"].astype(bool)) and np.array_equal(strict, t["strict"].astype(bool))
    assert np.array_equal(y, t["y"].astype(float))
    n_ok = int(ok.sum())
    R = qc[:, 0]
    assert np.allclose(R[ok].mean(), 4.7, atol=0.05) and int(R[ok].sum()) == 1221

    out = {
        "meta": {
            "n": int(len(y)), "n_ok": n_ok, "n_strict": int(strict.sum()), "n_fail": int(len(y) - n_ok),
            "mean_segments_ok": round(float(R[ok].mean()), 2), "segments_ok": int(R[ok].sum()),
            "n_boot": N_BOOT, "boot_seed": BSEED,
            "note": "bootstrap: 5,000 record-level resamples, one index matrix per subset, percentile intervals",
        },
        "histgb": {"ok": {}, "strict": {}},
        "tt_5seed": {"ok": {}, "strict": {}},
        "tt_20seed": {"ok": {}, "strict": {}},
    }

    # ---------------- Feature + HistGBR (deterministic across seeds) ----------------
    hb = {"whole": h["pw"], "phase": h["pp"], "five_way": h["pr"]}
    for split, m in (("ok", ok), ("strict", strict)):
        n = int(m.sum())
        yv = y[m]
        B = np.random.RandomState(BSEED).randint(0, n, (N_BOOT, n))
        for name, p in hb.items():
            v = p[m]
            out["histgb"][split][name] = {
                "rho": rho(v, yv),
                "ci": pct([rho(v[b], yv[b]) for b in B]),
                "n": n,
            }
        if split == "ok":
            pw, pp = h["pw"][m], h["pp"][m]
            d = np.array([rho(pp[b], yv[b]) - rho(pw[b], yv[b]) for b in B])
            out["histgb"][split]["delta_phase_minus_whole"] = {
                "value": rho(pp, yv) - rho(pw, yv), "ci": pct(d)}

    # ---------------- Long-budget Temporal Transformer ----------------
    for key, seeds in (("tt_5seed", TT_SEEDS), ("tt_20seed", TT_SEEDS_ALL)):
        for split, m in (("ok", ok), ("strict", strict)):
            yv = y[m]
            for name, P in (("whole", t["PW"]), ("phase", t["PS"]), ("five_way", t["PR"])):
                per = [rho(P[s, m], yv) for s in seeds]
                out[key][split][name] = {"rho": float(np.mean(per)), "seeds": per}
        if key == "tt_5seed" and seeds == TT_SEEDS:
            m, yv, n = ok, y[ok], n_ok
            B = np.random.RandomState(BSEED).randint(0, n, (N_BOOT, n))
            d = np.empty(N_BOOT)
            for j, b in enumerate(B):
                d[j] = np.mean([rho(t["PS"][s, m][b], yv[b]) - rho(t["PW"][s, m][b], yv[b]) for s in seeds])
            pt = float(np.mean([rho(t["PS"][s, m], yv) - rho(t["PW"][s, m], yv) for s in seeds]))
            out[key]["ok"]["delta_phase_minus_whole"] = {"value": pt, "ci": pct(d)}

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    def fmt(d):
        return {k: (round(v["rho"], 4) if "rho" in v else round(v["value"], 4),
                    [round(x, 3) for x in v.get("ci", [])]) for k, v in d.items()}

    print("meta", out["meta"])
    for key in ("histgb", "tt_5seed", "tt_20seed"):
        for split in ("ok", "strict"):
            print(key, split, json.dumps({k: (round(v["rho"], 4) if "rho" in v else round(v["value"], 4),
                                              [round(x, 4) for x in v.get("ci", [])]) for k, v in out[key][split].items()}))


if __name__ == "__main__":
    main()
