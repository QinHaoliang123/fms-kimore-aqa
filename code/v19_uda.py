"""v0.19 analysis B: label-free feature-alignment baselines for cross-dataset transfer.

Two unsupervised baselines that use the unlabelled target recordings (no target labels,
no target scores) are compared with zero-shot transfer of the primary model:

  * per-domain standardisation: source features z-scored with source statistics and
    target features z-scored with target statistics (AdaBN-style input normalisation);
  * CORAL (Sun, Feng & Saenko, 2016): target features are z-scored within domain and
    then linearly re-coloured to the source covariance, Xt' = Xt Ct^{-1/2} Cs^{1/2},
    with covariance regularisation lambda = 1 on standardised features.

Feature spaces are kept consistent: every aligned model is fitted in the standardised
source space (Xs_z) and predicts aligned target features in that same space.
  - Ridge: zero-shot = the published pipeline (StandardScaler on source, target mapped
    with source statistics); per-domain = fit on Xs_z, predict Xt_z; CORAL = fit on Xs_z,
    predict Xt_coral.
  - HistGBR: zero-shot = fit on raw Xs, predict raw Xt; per-domain = fit on Xs_z,
    predict Xt_z (a feature-wise monotone rescaling, hence an expected no-op); CORAL =
    fit on Xs_z, predict Xt_coral.

Protocol identical to the primary transfer cells of Table 4: nested source-side tuning
(seed 0), then five full-source fits (HistGBR seeds 0-4) or the tuned Ridge, evaluated
on the target. The zero-shot column is recomputed here and must reproduce Table 4.

Output: results/v19_uda.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_core as ec  # noqa: E402
from metrics import spearman  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

DIRECTIONS = [("fms_front", "kimore"), ("fms_side", "kimore"),
              ("kimore", "fms_front"), ("kimore", "fms_side")]
LAMBDA = 1.0


def zfit(A):
    m = A.mean(0)
    s = A.std(0)
    s = np.where(s < 1e-8, 1.0, s)
    return m, s


def coral(Xt_z, Xs_z, lam=LAMBDA):
    d = Xs_z.shape[1]
    Cs = np.cov(Xs_z, rowvar=False) + lam * np.eye(d)
    Ct = np.cov(Xt_z, rowvar=False) + lam * np.eye(d)
    ws, Vs = np.linalg.eigh(Cs)
    wt, Vt = np.linalg.eigh(Ct)
    Cs_half = (Vs * np.sqrt(np.clip(ws, 1e-10, None))) @ Vs.T
    Ct_minus = (Vt * (1.0 / np.sqrt(np.clip(wt, 1e-10, None)))) @ Vt.T
    return Xt_z @ Ct_minus @ Cs_half


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge

    tcache = RES / "v19_uda_tune.json"
    if tcache.exists():
        cache = json.loads(tcache.read_text(encoding="utf-8"))
    else:
        cache = {}
        for src, _ in DIRECTIONS:
            if src in cache:
                continue
            ds = ec.load_dataset(src)
            cfg, _, _ = ec.fit_histgb_tuned(ds["X"], ds["y01"], ds["g"], seed=0)
            alpha, _, _ = ec.fit_ridge_tuned(ds["X"], ds["y01"], ds["g"], seed=0)
            cache[src] = {"cfg": cfg, "alpha": alpha}
            print("tuned", src, cfg, alpha, flush=True)
        tcache.write_text(json.dumps(cache, indent=1), encoding="utf-8")

    out = {"lambda": LAMBDA, "directions": {}}
    for src, tgt in DIRECTIONS:
        ds = ec.load_dataset(src)
        dt = ec.load_dataset(tgt)
        Xs, ys = ds["X"].astype(float), ds["y01"]
        Xt = dt["X"].astype(float)
        mu_s, sd_s = zfit(Xs)
        mu_t, sd_t = zfit(Xt)
        Xs_z = (Xs - mu_s) / sd_s
        Xt_z = (Xt - mu_t) / sd_t
        Xt_c = coral(Xt_z, Xs_z)
        cfg, alpha = cache[src]["cfg"], cache[src]["alpha"]

        # HistGBR: five full-source fits
        hgb = {"zero": [], "zscore": [], "coral": []}
        for seed in range(5):
            m0 = HistGradientBoostingRegressor(random_state=seed, **cfg).fit(Xs, ys)
            hgb["zero"].append(float(spearman(dt["y"], m0.predict(Xt))))
            m1 = HistGradientBoostingRegressor(random_state=seed, **cfg).fit(Xs_z, ys)
            hgb["zscore"].append(float(spearman(dt["y"], m1.predict(Xt_z))))
            hgb["coral"].append(float(spearman(dt["y"], m1.predict(Xt_c))))

        # Ridge: deterministic once alpha is fixed. Zero-shot is the published pipeline
        # (StandardScaler on source, target mapped with source statistics); the aligned
        # variants fit in the standardised source space and predict aligned target
        # features in that same space.
        ridge = {}
        model0 = ec.fit_ridge_tuned(Xs, ys, ds["g"], seed=0)[1]
        r1 = Ridge(alpha=alpha).fit(Xs_z, ys)
        z_zero = float(spearman(dt["y"], model0.predict(Xt)))
        z_manual = float(spearman(dt["y"], r1.predict((Xt - mu_s) / sd_s)))
        assert abs(z_zero - z_manual) < 1e-9, (z_zero, z_manual)
        ridge["zero"] = z_zero
        ridge["zscore"] = float(spearman(dt["y"], r1.predict(Xt_z)))
        ridge["coral"] = float(spearman(dt["y"], r1.predict(Xt_c)))

        r = {"_meta": {"source": src, "target": tgt, "hgb_cfg": cfg, "ridge_alpha": alpha,
                       "n_source": int(len(Xs)), "n_target": int(len(Xt))}}
        for meth, d in [("histgb", hgb), ("ridge", ridge)]:
            for key in ["zero", "zscore", "coral"]:
                v = d[key]
                if isinstance(v, list):
                    r[f"{meth}_{key}"] = {"mean": float(np.mean(v)),
                                          "sd": float(np.std(v, ddof=1)),
                                          "per_seed": [float(x) for x in v]}
                else:
                    r[f"{meth}_{key}"] = {"mean": float(v)}
        out["directions"][f"{src}->{tgt}"] = r
        print(f"{src}->{tgt}:")
        for meth in ["histgb", "ridge"]:
            print(f"  {meth:6s} zero {r[f'{meth}_zero']['mean']:+.3f}  "
                  f"zscore {r[f'{meth}_zscore']['mean']:+.3f}  "
                  f"coral {r[f'{meth}_coral']['mean']:+.3f}", flush=True)
    (RES / "v19_uda.json").write_text(json.dumps(out, indent=1, ensure_ascii=False),
                                      encoding="utf-8")
    print("saved", RES / "v19_uda.json")


if __name__ == "__main__":
    main()
