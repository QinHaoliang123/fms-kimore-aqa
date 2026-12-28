"""v0.20 adaptation rerun with long-budget (60 epochs, 64 frames, augmented) source models.

Identical to v17_e3.py except that the 20 source checkpoints are the long-budget
Temporal Transformer models trained on the full FMS-front pool (results/deep_long/long60).

For the Temporal Transformer source model (20 seeds, checkpoints s0..s19):
  * pooled 64-dim features and zero-shot scores are computed once for all KIMORE recordings;
  * for k in {1,3,5} and d in 0..19: no adaptation, tuned linear probe (alpha chosen by
    inner pooled cross-validation: leave-one-recording-out at k = 1, leave-one-subject-out
    for k >= 2), adapter, LoRA and full fine-tuning (all seeded with 1000*k + d);
  * per-draw test-set predictions are stored for every regime, so that subject-level
    cluster bootstrap can be run afterwards.

HistGBR references on the same draws (k-shot and source + k joint training) are fitted
here too and their predictions stored in the same archive.

Output: results/v20_e3_preds.npz, results/v20_e3_records.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache"
RES = ROOT / "results"
CKPT = RES / "deep_long" / "long60"
KS = [1, 3, 5]
DRAWS = list(range(20))
ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
N_SUBJ = 76


def draw_split(g, k, d):
    subs = np.array(sorted(set(g.tolist())))
    rng = np.random.default_rng(2026 + 100 * k + d)
    chosen = set(rng.choice(subs, size=k, replace=False).tolist())
    trm = np.isin(g, list(chosen))
    tem = np.where(~trm)[0]
    return trm, tem, sorted(str(s) for s in chosen)


def build_pool():
    """Compute pooled features + zero-shot preds for the 20 TT checkpoints (saved once)."""
    import torch
    import run_deep
    import run_e3_adapt as e3

    torch.set_num_threads(4)
    kd = run_deep.load_seq_ds("kimore")
    X = kd["X"]
    xb = torch.from_numpy(np.ascontiguousarray(X))
    pool = np.zeros((20, len(X), 64), dtype=np.float32)
    q0 = np.zeros((20, len(X)), dtype=np.float32)
    for d in DRAWS:
        ck = torch.load(CKPT / f"ckpt_tt_fms_front_s{d}.pt", map_location="cpu", weights_only=False)
        model = run_deep.build_model("tt")
        model.load_state_dict(ck["state_dict"])
        model.eval()
        with torch.no_grad():
            q0[d] = model(xb).numpy().astype(np.float32)
            pool[d] = e3.pooled_features("tt", model, xb).numpy().astype(np.float32)
    np.savez_compressed(RES / "v20_tt_pool.npz", pool=pool, q0=q0)
    print("pool saved", pool.shape, flush=True)


def probe_tuned(F, y01, g, trm, tem, k, d):
    """Return (pred_test, alpha, inner_rho) for the tuned ridge probe."""
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_squared_error
    from sklearn.preprocessing import StandardScaler

    Xtr, ytr, gtr = F[trm], y01[trm], g[trm]
    n = len(ytr)
    if k == 1:
        folds = [(np.array([i for i in range(n) if i != j]), np.array([j])) for j in range(n)]
    else:
        folds = []
        for s in sorted(set(gtr.tolist())):
            va = np.where(gtr == s)[0]
            tr = np.where(gtr != s)[0]
            folds.append((tr, va))
    best = None
    for a in ALPHAS:
        inner = np.zeros(n)
        for tr, va in folds:
            sc = StandardScaler().fit(Xtr[tr])
            m = Ridge(alpha=a).fit(sc.transform(Xtr[tr]), ytr[tr])
            inner[va] = m.predict(sc.transform(Xtr[va]))
        from scipy.stats import spearmanr
        r = spearmanr(inner, ytr).statistic
        if not np.isfinite(r):
            r = -np.inf
        # ties -> larger alpha (more heavily regularised)
        if best is None or r > best[0] + 1e-12 or (abs(r - best[0]) <= 1e-12 and a > best[1]):
            best = (r, a)
    alpha = best[1]
    sc = StandardScaler().fit(Xtr)
    m = Ridge(alpha=alpha).fit(sc.transform(Xtr), ytr)
    pred = m.predict(sc.transform(F[tem]))
    return pred, alpha, best[0]


def deep_task(args):
    d, k, pool_path = args
    import torch
    import run_deep
    import run_e3_adapt as e3
    from metrics import auroc, spearman
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    t0 = time.time()
    kd = run_deep.load_seq_ds("kimore")
    X, y, g = kd["X"], kd["y"], kd["g"]
    y01 = y / 50.0
    poor = (y < 25.0).astype(int)
    trm, tem, chosen = draw_split(g, k, d)
    z = np.load(pool_path)
    pool, q0 = z["pool"][d].astype(float), z["q0"][d].astype(float)
    yt, pt = y[tem], poor[tem]

    rec = {"draw": d, "k": k, "chosen_subjects": chosen,
           "n_train": int(trm.sum()), "n_test": int(tem.sum())}
    preds = {}

    q_none = q0[tem]
    preds["none"] = q_none
    rec["none"] = {"rho": float(spearman(yt, q_none)), "auc": float(auroc(pt, -q_none))}

    p, alpha, inner = probe_tuned(pool, y01, g, trm, tem, k, d)
    preds["linear"] = p
    rec["linear"] = {"rho": float(spearman(yt, p)), "auc": float(auroc(pt, -p)),
                     "alpha": float(alpha), "inner_rho": float(inner),
                     "params": int(pool.shape[1] + 1)}
    # legacy fixed-alpha probe for the record
    clf = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    clf.fit(pool[trm], y01[trm])
    p1 = clf.predict(pool[tem])
    rec["linear_alpha1"] = {"rho": float(spearman(yt, p1)), "auc": float(auroc(pt, -p1))}

    ckpt = str(CKPT / f"ckpt_tt_fms_front_s{d}.pt")
    for regime in ("adapter", "lora", "full"):
        torch.manual_seed(1000 * k + d)
        np.random.seed(1000 * k + d)
        t1 = time.time()
        model, adapter, npar = e3.adapt_torch("tt", ckpt, regime, X[trm], y01[trm],
                                              seed=1000 * k + d, epochs=40)
        sc = e3.score_pred("tt", model, adapter, X[tem])
        preds[regime] = sc
        rec[regime] = {"rho": float(spearman(yt, sc)), "auc": float(auroc(pt, -sc)),
                       "params": int(npar), "secs": float(time.time() - t1)}
        del model
    rec["total_secs"] = float(time.time() - t0)
    np.savez_compressed(RES / f"_v20_tmp_{d}_{k}.npz",
                        **{f"p_{r}": v.astype(np.float32) for r, v in preds.items()},
                        tem=tem.astype(np.int32),
                        **{f"rho_{r}": np.array(v["rho"]) for r, v in rec.items()
                           if isinstance(v, dict)})
    return rec


def histgb_refs():
    """k-shot HistGBR and source + k joint HistGBR on the same 20 draws."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    import exp_core as ec
    from metrics import auroc, spearman

    kd = ec.load_dataset("kimore")
    Xk, yk, gk, pk = kd["X"], kd["y"], kd["g"], kd["poor"]
    y01k = yk / kd["scale"]
    fs = ec.load_dataset("fms_front")
    Xf, y01f = fs["X"], fs["y01"]
    preds, recs = {}, []
    cfg = dict(max_iter=100, learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=1,
               l2_regularization=1.0)
    for k in KS:
        for d in DRAWS:
            trm, tem, chosen = draw_split(gk, k, d)
            yt, pt = yk[tem], pk[tem]
            rec = {"k": k, "draw": d, "chosen_subjects": chosen,
                   "n_train": int(trm.sum()), "n_test": int(tem.sum())}
            m = HistGradientBoostingRegressor(random_state=1000 * k + d, **cfg).fit(Xk[trm], y01k[trm])
            p = m.predict(Xk[tem])
            preds[f"kshot_{k}_{d}"] = p.astype(np.float64)
            rec["kshot"] = {"rho": float(spearman(yt, p)), "auc": float(auroc(pt, -p))}

            Xj = np.vstack([Xf, Xk[trm]])
            yj = np.concatenate([y01f, y01k[trm]])
            mj = HistGradientBoostingRegressor(random_state=2000 + 1000 * k + d, **cfg).fit(Xj, yj)
            pj = mj.predict(Xk[tem])
            preds[f"joint_{k}_{d}"] = pj.astype(np.float64)
            rec["joint"] = {"rho": float(spearman(yt, pj)), "auc": float(auroc(pt, -pj))}

            w = np.concatenate([np.ones(len(Xf)), np.full(int(trm.sum()), 10.0)])
            mw = HistGradientBoostingRegressor(random_state=3000 + 1000 * k + d, **cfg).fit(Xj, yj, sample_weight=w)
            pw = mw.predict(Xk[tem])
            preds[f"jointw_{k}_{d}"] = pw.astype(np.float64)
            rec["jointw"] = {"rho": float(spearman(yt, pw)), "auc": float(auroc(pt, -pw))}
            recs.append(rec)
            print(f"histgb k={k} d={d} kshot {rec['kshot']['rho']:+.3f} joint {rec['joint']['rho']:+.3f} "
                  f"jointw {rec['jointw']['rho']:+.3f}", flush=True)
    return recs, preds


def merge_deep_preds():
    z = {}
    for k in KS:
        for d in DRAWS:
            f = RES / f"_v20_tmp_{d}_{k}.npz"
            t = np.load(f)
            z[f"tem_{k}_{d}"] = t["tem"]
            for r in ("none", "linear", "adapter", "lora", "full"):
                z[f"{r}_{k}_{d}"] = t[f"p_{r}"]
    np.savez_compressed(RES / "v20_e3_preds.npz", **z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--build-pool", action="store_true")
    a = ap.parse_args()
    if a.build_pool:
        build_pool()
        return
    if a.stage in ("all", "deep"):
        if not (RES / "v20_tt_pool.npz").exists():
            build_pool()
        tasks = [(d, k, str(RES / "v20_tt_pool.npz")) for d in DRAWS for k in KS]
        recs = []
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(deep_task, t) for t in tasks]
            for i, f in enumerate(as_completed(futs), 1):
                r = f.result()
                recs.append(r)
                print(f"[{i}/{len(tasks)}] {time.time()-t0:.0f}s draw{r['draw']} k={r['k']} "
                      f"a={r['linear']['alpha']:g} lin={r['linear']['rho']:+.3f} "
                      f"none={r['none']['rho']:+.3f}", flush=True)
        recs.sort(key=lambda r: (r["k"], r["draw"]))
        (RES / "v20_e3_records.json").write_text(json.dumps(recs, indent=1), encoding="utf-8")
        merge_deep_preds()
    if a.stage in ("all", "histgb"):
        recs, preds = histgb_refs()
        (RES / "v17_histgb_records.json").write_text(json.dumps(recs, indent=1), encoding="utf-8")
        np.savez_compressed(RES / "v17_histgb_preds.npz", **preds)
    print("done")


if __name__ == "__main__":
    main()
