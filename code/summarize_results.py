"""汇总正式实验（E1–E6）→ results/formal_results.md + results/tables.json。

用法：python code/summarize_results.py [--primary histgb] [--deep stgcnpp]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_core as ec  # noqa: E402
from metrics import auroc, spearman  # noqa: E402

TAB = {"mean": "Mean predictor", "item": "Item-only", "ridge": "Feature + Ridge",
       "histgb": "Feature + HistGBR"}
DEEP = {"skelgcn": "SkeletonGCN", "stgcnpp": "ST-GCN++", "ctrgcn": "CTR-GCN", "tt": "Temporal Transformer"}
ORDER = ["mean", "item", "ridge", "histgb", "skelgcn", "stgcnpp", "ctrgcn", "tt"]
LABEL = {**TAB, **DEEP}
FACTOR_MODEL = "histgb"


def metric_safe(fn, *a):
    try:
        v = fn(*a)
        return float(v) if np.isfinite(v) else float("nan")
    except Exception:  # noqa: BLE001
        return float("nan")


def fmt(m, s, nd=3):
    if not np.isfinite(m):
        return "—"
    return f"{m:.{nd}f} ± {s:.{nd}f}" if np.isfinite(s) else f"{m:.{nd}f}"


def load_oof(key, method):
    p = ec.RESULTS / f"oof_e1_{key}_{method}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    oof = z["oof"]
    if oof.ndim != 2 or np.isnan(oof).any():
        return None
    return oof


def oof_summary(key, method):
    ds = ec.load_dataset(key)
    oof = load_oof(key, method)
    if oof is None:
        return None
    ms = [ec.metric_bundle(ds, oof[s]) for s in range(oof.shape[0])]
    out = {}
    for k in ("rho", "mae", "qwk", "auc_poor", "rmse", "r2", "auc_high"):
        v = np.array([m[k] for m in ms], float)
        out[k] = (float(np.nanmean(v)), float(np.nanstd(v, ddof=1)) if len(v) > 1 else float("nan"))
    out["per_seed"] = ms
    return out


def infold_mean(key):
    """Fold-internal mean predictor (results/mean_predictor_infold.json).

    The pooled-OOF constant predictor reverses order across folds (rho < 0,
    AUROC < 0.5); recomputing within each fold gives the no-signal value
    (rho = 0, QWK = 0, AUROC = 0.5) and keeps the code path reproducible.
    """
    p = ec.RESULTS / "mean_predictor_infold.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    m = d.get(key, {}).get("metric")
    if not m:
        return None
    def _c(x):
        return 0.0 if abs(float(x)) < 5e-4 else float(x)
    return {k: (_c(v["mean"]), _c(v["sd"])) for k, v in m.items()}


def e1_table(key):
    rows, raw = [], {}
    infold = infold_mean(key)
    for m in ORDER:
        if m not in TAB and m not in DEEP:
            continue
        if m == "mean" and infold is not None:
            s = infold
        else:
            s = oof_summary(key, m)
        if s is None:
            continue
        raw[m] = {k: s[k] for k in ("rho", "mae", "qwk", "auc_poor")}
        rows.append([LABEL[m], fmt(*s["rho"]), fmt(*s["mae"], nd=3), fmt(*s["qwk"]), fmt(*s["auc_poor"])])
    return rows, raw


def load_e2(method, source):
    p = ec.RESULTS / f"e2_{method}_{source}.npz"
    if not p.exists():
        return None
    return np.load(p)


def cross_metrics(method, source, target):
    """零样本：返回 (score_mean_rank, rho, auc, ci_rho, ci_auc, y, g, poor, ds)。"""
    z = load_e2(method, source)
    if z is None:
        return None
    key = f"pred_{target}"
    if key not in z.files:
        return None
    ds = ec.load_dataset(target)
    pred = z[key]
    score = ec.rankavg_score(pred)
    g = ds["g"]
    y = ds["y"]
    poor = ds["poor"]

    def f_rho(idx):
        return spearman(y[idx], score[idx])

    def f_auc(idx):
        p = poor[idx]
        if p.min() == p.max():
            return float("nan")
        return auroc(p, -score[idx])

    rho = f_rho(np.arange(len(y)))
    auc = f_auc(np.arange(len(y)))
    _, r_lo, r_hi = ec.bootstrap_ci_subject(y, score, g, f_rho, n_boot=2000, seed=0)
    _, a_lo, a_hi = ec.bootstrap_ci_subject(y, score, g, f_auc, n_boot=2000, seed=1)
    return dict(score=score, rho=rho, auc=auc, rho_ci=(r_lo, r_hi), auc_ci=(a_lo, a_hi),
                y=y, g=g, poor=poor, ds=ds)


def diag_metrics(method, key):
    ds = ec.load_dataset(key)
    oof = load_oof(key, method)
    if oof is None:
        return None
    score = ec.rankavg_score(oof)
    y, poor, g = ds["y"], ds["poor"], ds["g"]

    def f_rho(idx):
        return spearman(y[idx], score[idx])

    def f_auc(idx):
        p = poor[idx]
        if p.min() == p.max():
            return float("nan")
        return auroc(p, -score[idx])

    rho = f_rho(np.arange(len(y)))
    auc = f_auc(np.arange(len(y)))
    _, r_lo, r_hi = ec.bootstrap_ci_subject(y, score, g, f_rho, n_boot=2000, seed=0)
    _, a_lo, a_hi = ec.bootstrap_ci_subject(y, score, g, f_auc, n_boot=2000, seed=1)
    return dict(score=score, rho=rho, auc=auc, rho_ci=(r_lo, r_hi), auc_ci=(a_lo, a_hi),
                y=y, g=g, poor=poor, ds=ds)


def cell_str(m):
    return f"{m['rho']:.3f} [{m['rho_ci'][0]:.3f}, {m['rho_ci'][1]:.3f}] ({m['auc']:.3f})"


def table4(primary):
    rows, raw = [], {}
    srcs = ["fms_front", "fms_side", "kimore"]
    for src in srcs:
        row = {"Train → Test": {"fms_front": "FMS-front", "fms_side": "FMS-side", "kimore": "KIMORE"}[src]}
        for tgt in srcs:
            if src == tgt:
                m = diag_metrics(primary, tgt)
            else:
                m = cross_metrics(primary, src, tgt)
            if m is None:
                row[tgt] = "—"
            else:
                row[tgt] = cell_str(m)
                raw[f"{src}->{tgt}"] = {k: m[k] for k in ("rho", "auc", "rho_ci", "auc_ci")}
        rows.append(row)
    return rows, raw


# --------------------------------------------------------------------------- #
# Table 5 因素消融（HistGBR）
# --------------------------------------------------------------------------- #
def _sub(ds, score, mask):
    y = ds["y"][mask]
    sc = score[mask]
    poor = ds["poor"][mask]
    n = int(mask.sum())
    rho = metric_safe(spearman, y, sc)
    auc = metric_safe(auroc, poor, -sc) if 0 < poor.mean() < 1 else float("nan")
    prev = float(poor.mean()) if n else float("nan")
    return dict(n=n, rho=rho, auc=auc, prev=prev, unstable_rho=(n < 30),
                unstable_auc=(n < 30 or (n > 0 and max(prev, 1 - prev) > 0.9)))


def table5():
    """返回 (rows, detail, spreads)。所有值为 HistGBR 的规则。"""
    kd = ec.load_dataset("kimore")
    fd = ec.load_dataset("fms_front")
    fsd = ec.load_dataset("fms_side")
    det = {}
    # ---- 基本分数 ----
    s_kim_in = ec.rankavg_score(load_oof("kimore", FACTOR_MODEL))
    s_fms_in = ec.rankavg_score(load_oof("fms_front", FACTOR_MODEL))
    s_side_in = ec.rankavg_score(load_oof("fms_side", FACTOR_MODEL))
    s_kim_x = cross_metrics(FACTOR_MODEL, "fms_front", "kimore")
    s_fms_from_kim = cross_metrics(FACTOR_MODEL, "kimore", "fms_front")
    s_kim_from_side = cross_metrics(FACTOR_MODEL, "fms_side", "kimore")
    # 12 关节对比：固定超参敏感性协议（run_joint_layout_sens.py，HistGBR 默认超参）
    js = json.loads((ec.RESULTS / "joint_layout_sens.json").read_text(encoding="utf-8"))

    def full(ds, score):
        return _sub(ds, score, np.ones(len(ds["y"]), bool))

    # 1) joint layout（固定超参：HistGBR 默认，见 joint_layout_sens.json）
    def _js(tag):
        r = np.array(js[tag]["HistGBR"]["rho"], float)
        a = np.array(js[tag]["HistGBR"]["auc"], float)
        return {"rho": float(r.mean()), "rho_sd": float(r.std(ddof=1)),
                "auc": float(a.mean()), "auc_sd": float(a.std(ddof=1)), "per_seed_rho": r.tolist()}
    det["joint_layout"] = {"fms_17": _js("indomain_fms_17"), "fms_12": _js("indomain_fms_12"),
                           "kim_17": _js("indomain_kim_17"), "kim_12": _js("indomain_kim_12"),
                           "cross_17": _js("cross_17"), "cross_12": _js("cross_12")}
    jl = det["joint_layout"]
    row_jl = ["Joint layout", "17 joints / 12 limb joints",
              f"FMS {jl['fms_17']['rho']:.3f} / {jl['fms_12']['rho']:.3f}; "
              f"KIM {jl['kim_17']['rho']:.3f} / {jl['kim_12']['rho']:.3f}",
              f"{jl['cross_17']['rho']:.3f} / {jl['cross_12']['rho']:.3f}",
              f"{jl['cross_17']['auc']:.3f} / {jl['cross_12']['auc']:.3f}"]

    # 2) view (FMS as source)
    det["view"] = {"front_in": full(fd, s_fms_in), "side_in": full(fsd, s_side_in),
                   "front_cross": full(kd, s_kim_x["score"]),
                   "side_cross": full(kd, s_kim_from_side["score"])}
    v = det["view"]
    row_v = ["View (FMS source)", "Front / Side",
             f"{v['front_in']['rho']:.3f} / {v['side_in']['rho']:.3f} (FMS OOF)",
             f"{v['front_cross']['rho']:.3f} / {v['side_cross']['rho']:.3f}",
             f"{v['front_cross']['auc']:.3f} / {v['side_cross']['auc']:.3f}"]

    # 3) cohort (KIMORE)
    def by(ds, score, field, keys):
        return {k: _sub(ds, score, ds["meta"][field] == k) for k in keys}

    det["cohort"] = {"in": by(kd, s_kim_in, "cohort", ["CG", "GPP"]),
                     "cross": by(kd, s_kim_x["score"], "cohort", ["CG", "GPP"])}
    c = det["cohort"]
    row_c = ["Cohort (KIMORE)", "CG / GPP",
             " / ".join(f"{k} {c['in'][k]['rho']:.3f}" for k in ["CG", "GPP"]),
             " / ".join(f"{k} {c['cross'][k]['rho']:.3f}" for k in ["CG", "GPP"]),
             " / ".join(f"{k} {c['cross'][k]['auc']:.3f}" + ("*" if c['cross'][k]["unstable_auc"] else "")
                        for k in ["CG", "GPP"])]

    # 4) subgroup
    sg = ["Expert", "NotExpert", "BackPain", "Parkinson", "Stroke"]
    det["subgroup"] = {"in": by(kd, s_kim_in, "subgroup", sg), "cross": by(kd, s_kim_x["score"], "subgroup", sg)}
    g = det["subgroup"]

    def rng_cell(d, keys, key):
        vals = [d[k][key] for k in keys if np.isfinite(d[k][key])]
        return f"{min(vals):.3f}–{max(vals):.3f}" if vals else "—"

    un_sub = [k for k in sg if g["in"][k]["unstable_auc"] or g["cross"][k]["unstable_auc"]]
    n_un = sum(1 for k in sg if g["cross"][k]["unstable_auc"])
    row_g = ["Subgroup (KIMORE)", f"5 subgroups ({len(un_sub)} unstable: {', '.join(un_sub)})",
             f"{rng_cell(g['in'], sg, 'rho')} (range)", f"{rng_cell(g['cross'], sg, 'rho')} (range)",
             f"{rng_cell(g['cross'], sg, 'auc')} (range; {n_un} unstable*)"]

    # 5) sex
    det["sex_kimore"] = {"in": by(kd, s_kim_in, "sex", ["F", "M"]), "cross": by(kd, s_kim_x["score"], "sex", ["F", "M"])}
    det["sex_fms"] = {"in": by(fd, s_fms_in, "sex", ["F", "M"])}
    sx = det["sex_kimore"]
    row_s = ["Participant sex", "Women / Men",
             " / ".join(f"{k} {sx['in'][k]['rho']:.3f}" for k in ["F", "M"]),
             " / ".join(f"{k} {sx['cross'][k]['rho']:.3f}" for k in ["F", "M"]),
             " / ".join(f"{k} {sx['cross'][k]['auc']:.3f}" for k in ["F", "M"])]

    # 6) movement family
    fam = sorted(set(fd["meta"]["family"].tolist()))
    ex = sorted(set(kd["meta"]["exercise"].tolist()))
    det["family"] = {"fms_in": by(fd, s_fms_in, "family", fam),
                     "kim_in": by(kd, s_kim_in, "exercise", ex),
                     "kim_cross": by(kd, s_kim_x["score"], "exercise", ex),
                     "fms_cross": by(fd, s_fms_from_kim["score"], "family", fam)}
    fa = det["family"]
    row_f = ["Movement family",
             "FMS 7 families / KIMORE 5 exercises",
             f"FMS {rng_cell(fa['fms_in'], fam, 'rho')}; KIM {rng_cell(fa['kim_in'], ex, 'rho')}",
             f"KIM {rng_cell(fa['kim_cross'], ex, 'rho')}; FMS(←KIM) {rng_cell(fa['fms_cross'], fam, 'rho')}",
             f"KIM {rng_cell(fa['kim_cross'], ex, 'auc')}; FMS(←KIM) {rng_cell(fa['fms_cross'], fam, 'auc')}"]

    # 7) item layer (FMS 15 items)
    it = sorted(set(fd["meta"]["move"].tolist()))
    det["item"] = {"fms_in": by(fd, s_fms_in, "move", it),
                   "fms_cross": by(fd, s_fms_from_kim["score"], "move", it),
                   "kim_in": det["family"]["kim_in"], "kim_cross": det["family"]["kim_cross"]}
    itm = det["item"]
    row_i = ["Item layer", "FMS 15 items / KIMORE 5 exercises",
             f"FMS {rng_cell(itm['fms_in'], it, 'rho')}; KIM {rng_cell(itm['kim_in'], ex, 'rho')}",
             f"FMS(←KIM) {rng_cell(itm['fms_cross'], it, 'rho')}; KIM {rng_cell(itm['kim_cross'], ex, 'rho')}",
             f"FMS(←KIM) {rng_cell(itm['fms_cross'], it, 'auc')}; KIM {rng_cell(itm['kim_cross'], ex, 'auc')}"]

    # 8) threshold
    def thr(ds, score):
        rho = metric_safe(spearman, ds["y"], score)
        ap = metric_safe(auroc, ds["poor"], -score)
        ah = metric_safe(auroc, ds["high"], score)
        return dict(rho=rho, auc_poor=ap, auc_high=ah)

    det["threshold"] = {"kim_in": thr(kd, s_kim_in), "fms_in": thr(fd, s_fms_in),
                        "cross_fms_kim": thr(kd, s_kim_x["score"]), "cross_kim_fms": thr(fd, s_fms_from_kim["score"])}
    th = det["threshold"]
    row_t = ["Binarisation threshold", "poor (lower tail) / high (upper tail)",
             f"ρ same ({th['kim_in']['rho']:.3f}); AUROC {th['kim_in']['auc_poor']:.3f} / {th['kim_in']['auc_high']:.3f}",
             f"ρ same ({th['cross_fms_kim']['rho']:.3f})",
             f"{th['cross_fms_kim']['auc_poor']:.3f} / {th['cross_fms_kim']['auc_high']:.3f}"]

    rows = [row_jl, row_v, row_c, row_g, row_s, row_f, row_i, row_t]

    # 因素跨度（用于“主导因素”自动判读）
    spreads = {
        "joint_layout_rho_cross": abs(jl["cross_17"]["rho"] - jl["cross_12"]["rho"]),
        "joint_layout_auc_cross": abs(jl["cross_17"]["auc"] - jl["cross_12"]["auc"]),
        "joint_layout_rho_in_fms": abs(jl["fms_17"]["rho"] - jl["fms_12"]["rho"]),
        "joint_layout_rho_in_kim": abs(jl["kim_17"]["rho"] - jl["kim_12"]["rho"]),
        "view_rho_in": abs(v["front_in"]["rho"] - v["side_in"]["rho"]),
        "view_rho_cross": abs(v["front_cross"]["rho"] - v["side_cross"]["rho"]),
        "view_auc_cross": abs(v["front_cross"]["auc"] - v["side_cross"]["auc"]),
        "cohort_rho_in": abs(c["in"]["CG"]["rho"] - c["in"]["GPP"]["rho"]),
        "cohort_rho_cross": abs(c["cross"]["CG"]["rho"] - c["cross"]["GPP"]["rho"]),
        "cohort_auc_cross": abs(c["cross"]["CG"]["auc"] - c["cross"]["GPP"]["auc"]),
        "subgroup_rho_in": max(g["in"][k]["rho"] for k in sg) - min(g["in"][k]["rho"] for k in sg),
        "subgroup_rho_cross": max(g["cross"][k]["rho"] for k in sg) - min(g["cross"][k]["rho"] for k in sg),
        "subgroup_auc_cross": max(g["cross"][k]["auc"] for k in sg) - min(g["cross"][k]["auc"] for k in sg),
        "sex_rho_in": abs(sx["in"]["F"]["rho"] - sx["in"]["M"]["rho"]),
        "sex_rho_cross": abs(sx["cross"]["F"]["rho"] - sx["cross"]["M"]["rho"]),
        "sex_auc_cross": abs(sx["cross"]["F"]["auc"] - sx["cross"]["M"]["auc"]),
        "family_rho_in_fms": max(fa["fms_in"][k]["rho"] for k in fam) - min(fa["fms_in"][k]["rho"] for k in fam),
        "family_rho_in_kim": max(fa["kim_in"][k]["rho"] for k in ex) - min(fa["kim_in"][k]["rho"] for k in ex),
        "family_rho_cross_kim": max(fa["kim_cross"][k]["rho"] for k in ex) - min(fa["kim_cross"][k]["rho"] for k in ex),
        "family_auc_cross_kim": max(fa["kim_cross"][k]["auc"] for k in ex) - min(fa["kim_cross"][k]["auc"] for k in ex),
        "family_rho_cross_fms": max(fa["fms_cross"][k]["rho"] for k in fam) - min(fa["fms_cross"][k]["rho"] for k in fam),
        "item_rho_in_fms": max(itm["fms_in"][k]["rho"] for k in it) - min(itm["fms_in"][k]["rho"] for k in it),
        "item_rho_cross_fms": max(itm["fms_cross"][k]["rho"] for k in it) - min(itm["fms_cross"][k]["rho"] for k in it),
        "threshold_auc_cross_fms_kim": abs(th["cross_fms_kim"]["auc_poor"] - th["cross_fms_kim"]["auc_high"]),
        "threshold_auc_in_kim": abs(th["kim_in"]["auc_poor"] - th["kim_in"]["auc_high"]),
    }
    return rows, det, spreads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", default=None, help="Table 4 主模型 method key；默认取 E1 ρ 最高者")
    ap.add_argument("--deep", default="tt", help="E3 使用的深度主干（同时作为 E6 的深度对照）")
    ap.add_argument("--attr", default="histgb", help="E6 主归因模型（Table 4 主模型）")
    a = ap.parse_args()

    L = []
    out = {"e1": {}, "table4": {}, "table5": {}, "table6": {}, "e6": {}}
    L.append("# 正式实验结果（自动汇总：`code/summarize_results.py`）\n")
    L.append(f"- 生成时间：{np.datetime64('now')}；数据：FMS-front n=1811、FMS-side n=1807、KIMORE n=386。\n")
    # ---- Table 2/3 ----
    for key, title in (("fms_front", "Table 2. FMS-front in-domain (5-fold subject CV, mean ± sd over 5 seeds)"),
                       ("kimore", "Table 3. KIMORE in-domain (5-fold subject CV, mean ± sd over 5 seeds)")):
        rows, raw = e1_table(key)
        out["e1"][key] = raw
        L.append(f"\n## {title}\n\n| Method | Spearman ρ | MAE | QWK | AUROC(poor) |\n|---|---|---|---|---|\n")
        for r in rows:
            L.append("| " + " | ".join(r) + " |\n")
        L.append("\n- Mean predictor 行为折内口径（`results/mean_predictor_infold.json`）：常数预测在折间汇总排序时反向，"
                 "故读作无信号参照（ρ = 0、QWK = 0、AUROC = 0.5）。\n")
    # primary
    primary = a.primary
    if primary is None:
        best, bv = None, -np.inf
        for m in ORDER:
            vals = [out["e1"].get(k, {}).get(m, {}).get("rho", (np.nan,))[0] for k in ("fms_front", "kimore")]
            if all(np.isfinite(v) for v in vals):
                sc = float(np.mean(vals))
                if sc > bv:
                    best, bv = m, sc
        primary = best
    L.append(f"\n- Table 4 主模型（两库 in-domain ρ 的均值最高）：**{LABEL[primary]}**（均值 {bv:.3f}）。\n")
    out["primary"] = primary
    # ---- Table 4 ----
    rows4, raw4 = table4(primary)
    out["table4"] = {"primary": primary, "rows": rows4, "cells": raw4}
    L.append("\n## Table 4. 跨库零样本（ρ [95% CI] (AUROC poor)；对角=库内 5 折 OOF，非对角=源域全量训练零样本）\n\n")
    L.append("| Train → Test | FMS-front | FMS-side | KIMORE |\n|---|---|---|---|\n")
    for r in rows4:
        L.append(f"| {r['Train → Test']} | {r['fms_front']} | {r['fms_side']} | {r['kimore']} |\n")
    # gap 摘要
    e1f = out["e1"].get("fms_front", {}).get(primary)
    e1k = out["e1"].get("kimore", {}).get(primary)
    if e1f and e1k:
        c_fk = raw4.get("fms_front->kimore")
        c_kf = raw4.get("kimore->fms_front")
        if c_fk:
            L.append(f"\n- FMS→KIMORE 落差：ρ {e1f['rho'][0]:.3f} → {c_fk['rho']:.3f}"
                     f"（−{(e1f['rho'][0]-c_fk['rho'])/e1f['rho'][0]*100:.1f}%）；"
                     f"AUROC {e1f['auc_poor'][0]:.3f} → {c_fk['auc']:.3f}（−{e1f['auc_poor'][0]-c_fk['auc']:.3f}）。\n")
        if c_kf:
            L.append(f"- KIMORE→FMS 落差：ρ {e1k['rho'][0]:.3f} → {c_kf['rho']:.3f}"
                     f"（−{(e1k['rho'][0]-c_kf['rho'])/e1k['rho'][0]*100:.1f}%）；"
                     f"AUROC {e1k['auc_poor'][0]:.3f} → {c_kf['auc']:.3f}（−{e1k['auc_poor'][0]-c_kf['auc']:.3f}）。\n")
    # ---- Table 5 ----
    try:
        rows5, det5, spr = table5()
        out["table5"] = {"rows": rows5, "detail": det5, "spreads": spr}
        L.append("\n## Table 5. 因素消融（Feature + HistGBR）\n\n")
        L.append("| Factor | Setting | ρ (in-domain) | ρ (cross-domain) | AUROC (cross) |\n|---|---|---|---|---|\n")
        for r in rows5:
            L.append("| " + " | ".join(r) + " |\n")
        L.append("\n### 因素跨度（|Δ|，自动排序）\n\n")
        for k, v in sorted(spr.items(), key=lambda kv: -kv[1]):
            L.append(f"- {k}: {v:.3f}\n")
        L.append("\n#### Table 5 明细\n\n")
        def _rnd(o):
            if isinstance(o, dict):
                return {k: _rnd(v) for k, v in o.items() if k != "per_seed_rho"}
            if isinstance(o, list):
                return [_rnd(v) for v in o]
            if isinstance(o, float):
                return round(o, 3)
            return o
        def _flat(grp, dd):
            """把嵌套 detail 展平为 {path: metrics-dict}。"""
            out = {}
            if isinstance(dd, dict) and "rho" in dd and "n" in dd:
                return {grp: dd}
            if isinstance(dd, dict):
                for k, v in dd.items():
                    out.update(_flat(f"{grp}/{k}" if grp else k, v))
            return out
        for grp, d in det5.items():
            if grp == "joint_layout":
                L.append("- **joint_layout** (fixed-protocol sensitivity, HistGBR): " + json.dumps(_rnd(d)) + "\n")
                continue
            L.append(f"- **{grp}**:\n")
            for path, v in _flat("", d).items():
                if not isinstance(v, dict) or "rho" not in v:
                    continue
                L.append(f"  - {path}: n={v['n']} rho={v['rho']:.3f} auc={v['auc']:.3f} "
                         f"prev={v['prev']:.2f}{' *unstable' if v['unstable_auc'] else ''}\n")
    except Exception as e:  # noqa: BLE001
        L.append(f"\n- Table 5 汇总失败：{type(e).__name__}: {e}\n")
    # ---- E3 ----
    e3p = ec.RESULTS / f"e3_adapt_{a.deep}.json"
    if e3p.exists():
        d = json.loads(e3p.read_text(encoding="utf-8"))
        out["table6"] = d
        s = d["summary"]
        L.append(f"\n## Table 6. 少样本适配（主干 {LABEL.get(a.deep, a.deep)}，KIMORE 目标域，{len(d['draws'])} 次抽样）\n\n")
        L.append("| Regime | k | Trainable params | Ratio | Time (s) | ρ | AUROC |\n|---|---|---|---|---|---|---|\n")
        nfull = d["n_params_full"]
        # none：与各 k 同一 held-out 补集上的零样本（按 draw 平均）
        for k in ["1", "3", "5"]:
            r = s["none"][k]
            L.append(f"| No adaptation | {k} | 0 | 0% | 0.0 | {r['rho_mean']:.3f} ± {r['rho_sd']:.3f} | "
                     f"{r['auc_mean']:.3f} ± {r['auc_sd']:.3f} |\n")
        zm = cross_metrics(a.deep, "fms_front", "kimore")
        if zm:
            L.append(f"\n- 参考：同一 FMS 模型在全量 KIMORE 上的零样本 ρ={zm['rho']:.3f}、AUROC={zm['auc']:.3f}（Table 4 非对角）；"
                     f"无适配行为同一抽样下 held-out 补集的均值。\n\n")
        for reg in ("linear", "adapter", "lora", "full"):
            for k in ["1", "3", "5"]:
                r = s[reg][k]
                L.append(f"| {reg} | {k} | {r['params']} | {r['params']/nfull*100:.1f}% | "
                         f"{r['secs_mean']:.1f} | {r['rho_mean']:.3f} ± {r['rho_sd']:.3f} | "
                         f"{r['auc_mean']:.3f} ± {r['auc_sd']:.3f} |\n")
        pdp = ec.RESULTS / "e3_paired_diffs.json"
        if pdp.exists():
            L.append("\n- 配对差值（同 draw，对 no adaptation，bootstrap 95% 区间）：`results/e3_paired_diffs.json`。\n")
    # ---- E6 ----
    e6p = ec.RESULTS / f"e6_attr_{a.attr}.json"
    if e6p.exists():
        d = json.loads(e6p.read_text(encoding="utf-8"))
        out["e6"] = d
        L.append(f"\n## E6 归因（主模型 {LABEL.get(a.attr, a.attr)}）\n\n")
        L.append(f"- 本域模型跨域一致性（12 肢体关节敏感度向量）：ρ_attr = {d['agreement_indomain']['rho_mean']:.3f} "
                 f"(sd {d['agreement_indomain']['rho_sd']:.3f}, per-seed {[round(x, 3) for x in d['agreement_indomain']['rho_per_seed']]}), "
                 f"J@5 = {d['agreement_indomain']['j5_mean']:.2f}\n")
        L.append(f"- 同一 FMS 模型在两域数据上的归因一致性：ρ = "
                 f"{d['agreement_same_model_across_domain']['rho_mean']:.3f}, "
                 f"J@5 = {d['agreement_same_model_across_domain']['j5_mean']:.2f}\n")
        L.append(f"- top5 FMS: {d['top5_fms']}; top5 KIMORE: {d['top5_kimore']}; 共有: {d['top5_both']}\n")
        L.append(f"- FMS 12 关节敏感度（均值，0–1 分单位）：" + ", ".join(
            f"{n}={v:.4f}" for n, v in zip(d["joints"], d["fms_mean"])) + "\n")
        L.append(f"- KIMORE 12 关节敏感度（均值）：" + ", ".join(
            f"{n}={v:.4f}" for n, v in zip(d["joints"], d["kimore_mean"])) + "\n")
        L.append(f"- 相位遮挡 8 窗口 FMS: {[round(x, 4) for x in d['phase']['fms']]}\n")
        L.append(f"- 相位遮挡 8 窗口 KIMORE: {[round(x, 4) for x in d['phase']['kimore']]}\n")
        L.append(f"- 相位 ρ(FMS,KIMORE) = {d['phase']['rho_fms_vs_kimore']:.3f}; "
                 f"前半/后半 = {d['phase']['fms_firsthalf_vs_secondhalf']:.2f} / "
                 f"{d['phase']['kimore_firsthalf_vs_secondhalf']:.2f}; "
                 f"关节×相位平坦 ρ = {d['joint_phase']['rho_flat']:.3f}\n")
    e6d = ec.RESULTS / f"e6_attr_{a.deep}.json"
    if e6d.exists() and a.deep != a.attr:
        dd = json.loads(e6d.read_text(encoding="utf-8"))
        out["e6_deep"] = dd
        L.append(f"\n### E6 深度主干对照（{LABEL.get(a.deep, a.deep)}，辅助证据）\n\n")
        L.append(f"- 本域跨库一致性：ρ_attr = {dd['agreement_indomain']['rho_mean']:.3f} "
                 f"(sd {dd['agreement_indomain']['rho_sd']:.3f}), J@5 = {dd['agreement_indomain']['j5_mean']:.2f}; "
                 f"同一 FMS 模型跨域 ρ = {dd['agreement_same_model_across_domain']['rho_mean']:.3f}, "
                 f"J@5 = {dd['agreement_same_model_across_domain']['j5_mean']:.2f}\n")
        L.append(f"- top5 FMS: {dd['top5_fms']}; top5 KIMORE: {dd['top5_kimore']}; 共有: {dd['top5_both']}\n")
        L.append(f"- 相位 ρ(FMS,KIMORE) = {dd['phase']['rho_fms_vs_kimore']:.3f}\n")

    ec.RESULTS.mkdir(exist_ok=True)
    (ec.RESULTS / "formal_results.md").write_text("".join(L), encoding="utf-8")
    ec.save_json(ec.RESULTS / "tables.json", out)
    print("".join(L))


if __name__ == "__main__":
    main()
