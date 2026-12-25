"""生成 Supplementary Material（S1–S5）markdown：draft/supplementary_v0.5.md，供 build_supp_docx.py 转 Word。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_core as ec  # noqa: E402
from metrics import auroc, spearman  # noqa: E402

LAB = {"mean": "Mean predictor", "item": "Item-only", "ridge": "Feature + Ridge",
       "histgb": "Feature + HistGBR", "skelgcn": "SkeletonGCN", "stgcnpp": "ST-GCN++",
       "tt": "Temporal Transformer"}
ORDER = ["mean", "item", "ridge", "histgb", "skelgcn", "stgcnpp", "tt"]


def ms(v, nd=3):
    v = np.asarray(v, float)
    return f"{np.nanmean(v):.{nd}f} ± {np.nanstd(v, ddof=1):.{nd}f}"


def full_metrics(key):
    ds = ec.load_dataset(key)
    rows = {}
    for m in ORDER:
        p = ec.RESULTS / f"oof_e1_{key}_{m}.npz"
        if not p.exists():
            continue
        oof = np.load(p)["oof"]
        if np.isnan(oof).any():
            continue
        ms_ = [ec.metric_bundle(ds, oof[s]) for s in range(oof.shape[0])]
        rows[m] = {k: [x[k] for x in ms_] for k in ("rho", "mae", "rmse", "r2", "qwk", "auc_poor", "auc_high")}
    return rows


def main():
    L = []
    L.append("# Supplementary Material\n\n")
    L.append("Cross-Dataset Transfer of Skeleton-Based Action Quality Assessment from Functional Movement "
             "Screening to Physical Rehabilitation: Degradation Attribution and Low-Data Adaptation\n\n")
    # S1
    L.append("## Table S1. Hyperparameter search spaces and evaluation partitions\n\n")
    L.append("- **Splits.** Every outer split is a subject-grouped 5-fold partition reproduced by "
             "`code/splits.py` (`group_kfold(groups, 5, seed)`), for seeds 0–4; a participant never appears on "
             "both sides. Inner splits for feature models: 3 subject-grouped folds of the outer training set. "
             "Inner split for deep backbones: 15% of the outer training participants (at least 3) held out for "
             "early stopping.\n")
    L.append("- **Feature + Ridge.** StandardScaler + Ridge; α ∈ {0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000}; "
             "α selected by inner-fold mean Spearman ρ (9 candidates × 3 inner folds per outer fold).\n")
    L.append("- **Feature + HistGBR.** HistGradientBoostingRegressor; random search over 12 configurations per "
             "outer fold drawn from learning_rate ∈ {0.03, 0.06, 0.1}, max_iter ∈ {100, 200, 400}, max_leaf_nodes "
             "∈ {15, 31}, min_samples_leaf ∈ {10, 20}, l2_regularization ∈ {0, 1}; selected by inner-fold mean "
             "Spearman ρ (12 × 3 inner fits per outer fold).\n")
    L.append("- **Deep backbones (fixed, no per-fold search).** SkeletonGCN: 3 graph blocks, hidden 32, dropout "
             "0.1; ST-GCN++: base channels 16, 8 stages, inflate at (4, 7), downsample at (4, 7); Temporal "
             "Transformer: d = 64, 4 heads, 2 encoder layers. All read 32 frames (stride 2 of the 64-frame "
             "sequence), batch 64, AdamW lr 1e-3 / wd 1e-4, cosine schedule (T_max = 14 epochs), L1 loss on the "
             "[0, 1] score, gradient clipping 1.0, at most 14 epochs, early stopping patience 4 on inner-validation "
             "Spearman ρ.\n")
    L.append("- **Cross-dataset E2.** For each source domain, the same nested procedure (HistGBR/Ridge) or full-"
             "source training (deep, 15% inner validation) is run on all source recordings, 5 seeds, and applied "
             "zero-shot to each target domain.\n\n")

    # S2
    L.append("## Table S2. Full metric set (mean ± SD over 5 seeds; in-domain subject-wise 5-fold OOF)\n\n")
    for key, name in (("fms_front", "FMS-front"), ("kimore", "KIMORE")):
        rows = full_metrics(key)
        L.append(f"**{name}** (n = {len(ec.load_dataset(key)['y'])})\n\n")
        L.append("| Method | ρ | MAE | RMSE | R² | QWK | AUROC (poor) | AUROC (high) |\n|---|---|---|---|---|---|---|---|\n")
        for m in ORDER:
            if m not in rows:
                continue
            r = rows[m]
            L.append(f"| {LAB[m]} | {ms(r['rho'])} | {ms(r['mae'])} | {ms(r['rmse'])} | {ms(r['r2'])} | "
                     f"{ms(r['qwk'])} | {ms(r['auc_poor'])} | {ms(r['auc_high'])} |\n")
        L.append("\n")

    # S3/S4 from tables.json detail
    t = json.loads((ec.RESULTS / "tables.json").read_text(encoding="utf-8"))
    det = t["table5"]["detail"]
    L.append("## Table S3. KIMORE per-exercise results (Feature + HistGBR)\n\n")
    L.append("| Exercise | n | ρ in-domain | AUROC in-domain | ρ cross (FMS-front→) | AUROC cross | Note |\n"
             "|---|---|---|---|---|---|---|\n")
    for ex in ["Es1", "Es2", "Es3", "Es4", "Es5"]:
        a, b = det["family"]["kim_in"][ex], det["family"]["kim_cross"][ex]
        note = "unstable" if (a["unstable_auc"] or b["unstable_auc"]) else ""
        L.append(f"| {ex} | {a['n']} | {a['rho']:.3f} | {a['auc']:.3f} | {b['rho']:.3f} | {b['auc']:.3f} | {note} |\n")
    L.append("\n## Table S4. FMS per-family and per-item results (Feature + HistGBR)\n\n")
    L.append("**Per family (7)**\n\n| Family | n | ρ in-domain | ρ KIMORE→FMS | AUROC KIMORE→FMS |\n|---|---|---|---|---|\n")
    for fam in sorted(det["family"]["fms_in"].keys()):
        a, b = det["family"]["fms_in"][fam], det["family"]["fms_cross"][fam]
        note = " *unstable*" if (a["unstable_auc"] or b["unstable_auc"]) else ""
        L.append(f"| {fam} | {a['n']} | {a['rho']:.3f} | {b['rho']:.3f} | {b['auc']:.3f}{note} |\n")
    L.append("\n**Per item (15)**\n\n| Item | n | ρ in-domain | AUROC in-domain | ρ KIMORE→FMS | AUROC KIMORE→FMS |\n"
             "|---|---|---|---|---|---|\n")
    for it in sorted(det["item"]["fms_in"].keys()):
        a, b = det["item"]["fms_in"][it], det["item"]["fms_cross"][it]
        note = "*" if (a["unstable_auc"] or b["unstable_auc"]) else ""
        L.append(f"| {it}{note} | {a['n']} | {a['rho']:.3f} | {a['auc']:.3f} | {b['rho']:.3f} | {b['auc']:.3f} |\n")
    L.append("\n\\* unstable cell (n < 30 or majority class > 90%).\n\n")

    # S5: cross-dataset zero-shot, all models with E2
    L.append("## Table S5. Zero-shot cross-dataset results for all models with a full-source fit\n\n")
    L.append("| Model | Source → Target | ρ | AUROC (poor) |\n|---|---|---|---|\n")
    for m in ["ridge", "histgb", "skelgcn", "stgcnpp", "tt"]:
        for src in ["fms_front", "fms_side", "kimore"]:
            for tgt in ["fms_front", "fms_side", "kimore"]:
                if src == tgt:
                    continue
                p = ec.RESULTS / f"e2_{m}_{src}.npz"
                if not p.exists():
                    continue
                z = np.load(p)
                key = f"pred_{tgt}"
                if key not in z.files:
                    continue
                ds = ec.load_dataset(tgt)
                score = ec.rankavg_score(z[key])
                L.append(f"| {LAB[m]} | {src.replace('_', '-')} → {tgt.replace('_', '-')} | "
                         f"{spearman(ds['y'], score):+.3f} | {auroc(ds['poor'], -score):.3f} |\n")
    L.append("\n")

    # S6/S7: E6 detail（主模型 HistGBR 为 S6，深度对照 TT 为 S7）
    def _e6_table(d, title):
        rows = []
        rows.append(f"## {title} ({d['model']}; mean |Δscore| on the 0–1 score scale, mean ± SD over seeds)\n\n")
        rows.append("| Joint | FMS-front | KIMORE |\n|---|---|---|\n")
        fv = np.array(d["fms_vec_per_seed"]); kv = np.array(d["kimore_vec_per_seed"])
        for i, j in enumerate(d["joints"]):
            rows.append(f"| {j} | {fv[:, i].mean():.4f} ± {fv[:, i].std(ddof=1):.4f} | "
                        f"{kv[:, i].mean():.4f} ± {kv[:, i].std(ddof=1):.4f} |\n")
        rows.append(f"\nTop-5 FMS: {', '.join(d['top5_fms'])}; top-5 KIMORE: {', '.join(d['top5_kimore'])}; "
                    f"shared: {', '.join(d['top5_both']) if d['top5_both'] else 'none'}.\n\n")
        rows.append(f"Cross-domain agreement (per-seed ρ between the two in-domain 12-joint vectors): "
                    f"{[round(x, 3) for x in d['agreement_indomain']['rho_per_seed']]}; "
                    f"J@5 per seed: {[round(x, 2) for x in d['agreement_indomain']['jaccard5_per_seed']]}.\n\n")
        rows.append(f"Same model across domains: ρ per seed "
                    f"{[round(x, 3) for x in d['agreement_same_model_across_domain']['rho_per_seed']]}; "
                    f"J@5 per seed {[round(x, 2) for x in d['agreement_same_model_across_domain']['jaccard5_per_seed']]}.\n\n")
        rows.append(f"Temporal-phase occlusion (8 windows): FMS {[round(x, 4) for x in d['phase']['fms']]}; "
                    f"KIMORE {[round(x, 4) for x in d['phase']['kimore']]}; "
                    f"ρ(FMS,KIMORE) = {d['phase']['rho_fms_vs_kimore']:.3f}.\n\n")
        return "".join(rows)

    e6p = ec.RESULTS / "e6_attr_histgb.json"
    if e6p.exists():
        L.append(_e6_table(json.loads(e6p.read_text(encoding="utf-8")),
                           "Table S6. Joint-occlusion sensitivity, primary model (Feature + HistGBR)"))
    e6t = ec.RESULTS / "e6_attr_tt.json"
    if e6t.exists():
        L.append(_e6_table(json.loads(e6t.read_text(encoding="utf-8")),
                           "Table S7. Joint-occlusion sensitivity, deep backbone control (Temporal Transformer)"))

    ec.ROOT.joinpath("draft").mkdir(exist_ok=True)
    out = ec.ROOT / "draft" / "supplementary_v0.5.md"
    out.write_text("".join(L), encoding="utf-8")
    print("saved", out, len("".join(L)), "chars")


if __name__ == "__main__":
    main()
