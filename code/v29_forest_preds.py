"""Inputs for the factor forest plot of Figure 5 (v0.29).

Re-fits, under the exact protocols of the published tables, the models whose
per-record predictions were not archived at the time (joint-layout, feature
variants, label-free alignment, item-centred labels), dumps every prediction
array needed by the figure, and checks each re-fit against the published
aggregate values:

  * Table 9 / results/v17_featvars.json    Feature + HistGBR variants (fixed hyper-parameters)
  * Table 7 / results/joint_layout_sens.json   17 vs 12 limb joints (HistGBR)
  * Table 10 / results/v19_uda.json        per-domain standardisation and CORAL (HistGBR)
  * Table 6 / results/v17_itemfree.json    item-centred labels (HistGBR, tuned config)
  * Table 4 / Table 7                      view, cohort, sex, exercise (archived OOF and
                                            full-source predictions, copied in unchanged)

Output: results/v29_forest_arrays.npz (every prediction array and label the figure needs).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_core as ec  # noqa: E402
import v19_uda as uda  # noqa: E402
from splits import group_kfold  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache"
RES = ROOT / "results"
SEEDS = list(range(5))
FV = ["orig184", "seg184", "noenergy181", "shape28", "smooth184"]


def rho(a, b):
    return float(spearmanr(a, b).statistic)


def item_center(y, item):
    y = np.asarray(y, float)
    out = np.empty_like(y)
    for it in np.unique(item):
        m = item == it
        out[m] = y[m] - y[m].mean()
    return out


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB

    out = {}
    t0 = time.time()

    # ---------------------------------------------------------------- metadata
    ff = ec.load_dataset("fms_front")
    fs = ec.load_dataset("fms_side")
    kk = ec.load_dataset("kimore")
    out.update(
        fms_y=ff["y"].astype(np.float64), fms_g=ff["g"].astype("U8"),
        fms_sex=ff["meta"]["sex"].astype("U2"), fms_family=ff["meta"]["family"].astype("U32"),
        fms_side_y=fs["y"].astype(np.float64), fms_side_g=fs["g"].astype("U8"),
        kim_y=kk["y"].astype(np.float64), kim_g=kk["g"].astype("U8"),
        kim_cohort=kk["meta"]["cohort"].astype("U4"), kim_sex=kk["meta"]["sex"].astype("U2"),
        kim_ex=kk["meta"]["exercise"].astype("U4"), kim_item=kk["item"].astype("U12"),
    )

    # -------------------------------------------------- A block: archived OOF
    oofF = np.load(RES / "oof_e1_fms_front_histgb.npz")["mean_rank"].astype(np.float64)
    oofS = np.load(RES / "oof_e1_fms_side_histgb.npz")["mean_rank"].astype(np.float64)
    oofK = np.load(RES / "oof_e1_kimore_histgb.npz")["mean_rank"].astype(np.float64)
    out.update(oofF=oofF, oofS=oofS, oofK=oofK)
    pred_fk = np.load(RES / "e2_histgb_fms_front.npz")["pred_kimore"].astype(np.float64)
    pred_sk = np.load(RES / "e2_histgb_fms_side.npz")["pred_kimore"].astype(np.float64)
    out["pred_fk"] = pred_fk
    out["pred_sk"] = pred_sk
    print("archived: F %.3f S %.3f K %.3f | F->K %.3f" % (
        rho(oofF, ff["y"]), rho(oofS, fs["y"]), rho(oofK, kk["y"]), np.mean([rho(pred_fk[s], kk["y"]) for s in SEEDS])),
        flush=True)

    # -------------------------------------------------- Table 9 feature variants
    fv = np.load(CACHE / "fms_featvars_v17.npz")
    kv = np.load(CACHE / "kimore_featvars_v17.npz")
    fm = np.load(CACHE / "fms_features_v1.npz", allow_pickle=True)
    km = np.load(CACHE / "kimore_features_v1.npz", allow_pickle=True)
    mf = fm["ok"] & (fm["view"] == "front")
    mk = km["ok"]
    yf, gf = fm["label"][mf].astype(float), fm["subject"][mf]
    yk, gk = km["label"][mk].astype(float), km["subject"][mk]
    pub = json.loads((RES / "v17_featvars.json").read_text(encoding="utf-8"))
    for v in FV:
        Xf = np.asarray(fv[v][mf], dtype=np.float64)
        Xk = np.asarray(kv[v][mk], dtype=np.float64)
        ind = np.empty((5, len(yf)))
        for s in SEEDS:
            oof = np.zeros(len(yf))
            for tr, te in group_kfold(gf, 5, seed=s):
                m = HGB(random_state=s).fit(Xf[tr], yf[tr])
                oof[te] = m.predict(Xf[te])
            ind[s] = oof
        tr = np.empty((5, len(yk)))
        for s in SEEDS:
            tr[s] = HGB(random_state=s).fit(Xf, yf).predict(Xk)
        out[f"fv_ind_{v}"] = ind
        out[f"fv_tr_{v}"] = tr
        got = (np.mean([rho(ind[s], yf) for s in SEEDS]), np.mean([rho(tr[s], yk) for s in SEEDS]))
        ref = (pub["indomain"][v]["fms_front"]["rho_mean"], pub["transfer"][v]["fms_front->kimore"]["rho_mean"])
        print("featvars %-12s in %.4f (pub %.4f)  transfer %.4f (pub %.4f)" % (v, got[0], ref[0], got[1], ref[1]),
              flush=True)
        assert abs(got[0] - ref[0]) < 2e-3 and abs(got[1] - ref[1]) < 2e-3, (v, got, ref)

    # -------------------------------------------------- Table 7 joint layout
    jl = json.loads((RES / "joint_layout_sens.json").read_text(encoding="utf-8"))
    for tag, key, ref_key in (("17", "fms_front", "indomain_fms_17"), ("12", "fms_front12", "indomain_fms_12")):
        ds = ec.load_dataset(key)
        ind = np.empty((5, len(ds["y"])))
        for s in SEEDS:
            oof = np.zeros(len(ds["y"]))
            for tr_, te in group_kfold(ds["g"], 5, seed=s):
                m = HGB(random_state=s).fit(ds["X"][tr_], ds["y"][tr_])
                oof[te] = m.predict(ds["X"][te])
            ind[s] = oof
        out[f"jl_ind_{tag}"] = ind
        ref = np.array(jl[ref_key]["HistGBR"]["rho"])
        got = np.array([rho(ind[s], ds["y"]) for s in SEEDS])
        print("joint %s-joint in-domain mean %.4f (pub %.4f)" % (tag, got.mean(), ref.mean()), flush=True)
        assert np.abs(got - ref).max() < 2e-6, (tag, got, ref)
        tgt = ec.load_dataset("kimore12" if tag == "12" else "kimore")
        tr = np.empty((5, len(tgt["y"])))
        for s in SEEDS:
            m = HGB(random_state=s).fit(ds["X"], ds["y"])
            tr[s] = m.predict(tgt["X"])
        out[f"jl_tr_{tag}"] = tr
        refc = np.array(jl["cross_" + tag]["HistGBR"]["rho"])
        gotc = np.array([rho(tr[s], tgt["y"]) for s in SEEDS])
        print("joint %s-joint transfer mean %.4f (pub %.4f)" % (tag, gotc.mean(), refc.mean()), flush=True)
        assert np.abs(gotc - refc).max() < 2e-6, (tag, gotc, refc)

    # -------------------------------------------------- Table 10 label-free alignment
    tune = json.loads((RES / "v19_uda_tune.json").read_text(encoding="utf-8"))
    u = json.loads((RES / "v19_uda.json").read_text(encoding="utf-8"))
    src, tgt = "fms_front", "kimore"
    ds, dt = ec.load_dataset(src), ec.load_dataset(tgt)
    Xs, ys = ds["X"].astype(float), ds["y01"]
    Xt = dt["X"].astype(float)
    mu_s, sd_s = uda.zfit(Xs)
    mu_t, sd_t = uda.zfit(Xt)
    Xs_z = (Xs - mu_s) / sd_s
    Xt_z = (Xt - mu_t) / sd_t
    Xt_c = uda.coral(Xt_z, Xs_z)
    cfg = tune[src]["cfg"]
    uda_pred = {k: np.empty((5, len(dt["y"]))) for k in ("zero", "zscore", "coral")}
    for s in SEEDS:
        m0 = HGB(random_state=s, **cfg).fit(Xs, ys)
        m1 = HGB(random_state=s, **cfg).fit(Xs_z, ys)
        uda_pred["zero"][s] = m0.predict(Xt)
        uda_pred["zscore"][s] = m1.predict(Xt_z)
        uda_pred["coral"][s] = m1.predict(Xt_c)
    for k in ("zero", "zscore", "coral"):
        out[f"uda_{k}"] = uda_pred[k]
        ref = u["directions"]["fms_front->kimore"][f"histgb_{k}"]["per_seed"]
        got = [rho(uda_pred[k][s], dt["y"]) for s in SEEDS]
        print("uda %-6s mean %.4f (pub %.4f)" % (k, np.mean(got), np.mean(ref)), flush=True)
        assert np.abs(np.array(got) - np.array(ref)).max() < 2e-6, (k, got, ref)

    # -------------------------------------------------- Table 6 item-centred labels
    itf = json.loads((RES / "v17_itemfree.json").read_text(encoding="utf-8"))
    cfg_i = itf["cfg"]["fms_front"]
    ycF = item_center(ff["y"], ff["item"])
    ycK = item_center(kk["y"], kk["item"])
    ind = np.empty((5, len(ycF)))
    tr = np.empty((5, len(ycK)))
    for s in SEEDS:
        oof = np.zeros(len(ycF))
        for tr_, te in group_kfold(ff["g"], 5, seed=s):
            m = HGB(random_state=s, **cfg_i).fit(ff["X"][tr_], (ycF / 3.0)[tr_])
            oof[te] = m.predict(ff["X"][te])
        ind[s] = oof
        m = HGB(random_state=s, **cfg_i).fit(ff["X"], ycF / 3.0)
        tr[s] = m.predict(kk["X"])
    out["if_ind"] = ind
    out["if_tr"] = tr
    ref_i = itf["indomain_itemfree"]["fms_front"]["rho_per_seed"]
    got_i = [rho(ind[s], ycF) for s in SEEDS]
    ref_t = itf["transfer"]["fms_front->kimore"]["rho_itemfree_per_seed"]
    got_t = [rho(tr[s], ycK) for s in SEEDS]
    print("itemfree in-domain %.4f (pub %.4f) | transfer %.4f (pub %.4f)" % (
        np.mean(got_i), np.mean(ref_i), np.mean(got_t), np.mean(ref_t)), flush=True)
    assert np.abs(np.array(got_i) - np.array(ref_i)).max() < 2e-6, (got_i, ref_i)
    assert np.abs(np.array(got_t) - np.array(ref_t)).max() < 2e-6, (got_t, ref_t)

    # -------------------------------------------------- item arrays for the archive
    out["fms_item"] = ff["item"].astype("U12")
    out["fms_label_c"] = ycF
    out["kim_label_c"] = ycK
    np.savez_compressed(RES / "v29_forest_arrays.npz", **out)
    print("saved", RES / "v29_forest_arrays.npz", "%.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
