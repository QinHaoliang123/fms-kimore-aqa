"""生成 Figure 1–4（matplotlib，无中文字体依赖，英文标签）→ draft/figures/fig1.png ... fig4.png。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIG = ROOT / "draft" / "figures"

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 300, "savefig.dpi": 600, "savefig.bbox": "tight"})

C_FMS = "#2f6db3"
C_KIM = "#c8553d"
C_GREY = "#8a8a8a"


def fig4(tables):
    prim = tables["table4"]["primary"]
    cells = tables["table4"]["cells"]
    e1 = tables["e1"]
    # 方向 1: FMS-front -> KIMORE；方向 2: KIMORE -> FMS-front
    data = {}
    if prim in e1["fms_front"] and prim in e1["kimore"]:
        rho_in_f = e1["fms_front"][prim]["rho"][0]
        auc_in_f = e1["fms_front"][prim]["auc_poor"][0]
        rho_in_k = e1["kimore"][prim]["rho"][0]
        auc_in_k = e1["kimore"][prim]["auc_poor"][0]
    else:
        # deep primary: read from table4 cells
        rho_in_f = cells["fms_front->fms_front"]["rho"]
        auc_in_f = cells["fms_front->fms_front"]["auc"]
        rho_in_k = cells["kimore->kimore"]["rho"]
        auc_in_k = cells["kimore->kimore"]["auc"]
    fk = cells["fms_front->kimore"]
    kf = cells["kimore->fms_front"]
    labels = ["FMS→FMS\n(in-domain)", "FMS→KIM\n(cross)", "KIM→KIM\n(in-domain)", "KIM→FMS\n(cross)"]
    rhos = [rho_in_f, fk["rho"], rho_in_k, kf["rho"]]
    aucs = [auc_in_f, fk["auc"], auc_in_k, kf["auc"]]
    cols = [C_FMS, C_KIM, C_FMS, C_KIM]
    hatches = ["", "///", "", "///"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, vals, title, ylim in ((axes[0], rhos, "Spearman ρ", (-0.3, 1)), (axes[1], aucs, "AUROC (poor)", (0.3, 1))):
        bars = ax.bar(range(4), vals, color=cols, hatch=hatches, edgecolor="white", width=0.62)
        for i, b in enumerate(bars):
            if vals[i] >= 0:
                ax.text(b.get_x() + b.get_width() / 2, vals[i] + 0.02, f"{vals[i]:.2f}",
                        ha="center", va="bottom", fontsize=8)
            else:
                ax.text(b.get_x() + b.get_width() / 2, vals[i] - 0.02, f"{vals[i]:.2f}",
                        ha="center", va="top", fontsize=8)
        ax.set_xticks(range(4))
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=10)
        ax.axhline(0.5 if "AUROC" in title else 0, color="black", lw=0.6, ls=":")
    fig.suptitle("Zero-shot cross-dataset transfer (Feature + HistGBR, primary model)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig1.png", dpi=600)
    plt.close(fig)


def fig5(e3):
    s = e3["summary"]
    ks = [1, 3, 5]
    regimes = [("linear", "Linear probe"), ("adapter", "Bottleneck adapter"),
               ("lora", "LoRA r=8"), ("full", "Full fine-tuning")]
    recs = e3["records"]
    none_rho = {k: float(np.mean([r["none"]["rho"] for r in recs if r["k"] == k])) for k in ks}
    none_auc = {k: float(np.mean([r["none"]["auc"] for r in recs if r["k"] == k])) for k in ks}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))
    for ax, key, none, ttl in ((axes[0], "rho", none_rho, "Spearman ρ"), (axes[1], "auc", none_auc, "AUROC (poor)")):
        ax.plot(ks, [none[k] for k in ks], color=C_GREY, ls="--", lw=1.2, marker="s", ms=4,
                label="No adaptation (same held-out set)")
        for reg, lab in regimes:
            ys = [s[reg][str(k)][f"{key}_mean"] for k in ks]
            ax.plot(ks, ys, marker="o", ms=4, lw=1.4, label=lab)
        ax.set_xlabel("k target participants")
        ax.set_xticks(ks)
        ax.set_xlim(0.6, 5.4)
        ax.set_title(ttl, fontsize=10)
        ax.grid(alpha=0.25, lw=0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, -0.02), handlelength=1.8, columnspacing=1.0)
    name = {"tt": "Temporal Transformer", "stgcnpp": "ST-GCN++", "skelgcn": "SkeletonGCN"}.get(e3["model"], e3["model"])
    fig.suptitle(f"Few-shot adaptation to KIMORE ({name} backbone, KIMORE clinical score supervision)", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "fig2.png", dpi=600)
    plt.close(fig)


def fig6(e6):
    joints = e6["joints"]
    fms = np.array(e6["fms_vec_per_seed"])
    kim = np.array(e6["kimore_vec_per_seed"])
    x = np.arange(len(joints))
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.bar(x - 0.19, fms.mean(0), 0.38, yerr=fms.std(0, ddof=1), capsize=2, color=C_FMS, label="FMS-front")
    ax.bar(x + 0.19, kim.mean(0), 0.38, yerr=kim.std(0, ddof=1), capsize=2, color=C_KIM, label="KIMORE")
    ax.set_xticks(x)
    ax.set_xticklabels([j.replace("_", " ") for j in joints], rotation=40, ha="right", fontsize=7.5)
    ax.set_ylabel("mean |Δscore| (0–1 scale)")
    ai = e6["agreement_indomain"]
    ax.set_title(rf"Joint occlusion sensitivity: $\rho_{{\mathrm{{attr}}}}$ = {ai['rho_mean']:.2f}, J@5 = {ai['j5_mean']:.2f}", fontsize=9.5)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig3.png", dpi=600)
    plt.close(fig)


def fig7(e6):
    jf = np.array(e6["joint_phase"]["fms"])
    jk = np.array(e6["joint_phase"]["kimore"])
    vmax = max(jf.max(), jk.max())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, M, ttl in ((axes[0], jf, "FMS-front"), (axes[1], jk, "KIMORE")):
        im = ax.imshow(M, aspect="auto", cmap="viridis", vmin=0, vmax=vmax)
        ax.set_xticks(range(M.shape[1]))
        ax.set_xticklabels([f"{i+1}" for i in range(M.shape[1])], fontsize=7)
        ax.set_title(ttl, fontsize=9.5)
        edges = e6.get("phase", {}).get("edges")
        nw = len(edges) - 1 if edges else M.shape[1]
        wl = (edges[1] - edges[0]) if edges else 4
        ax.set_xlabel(f"temporal window ({nw} windows of {wl} frames)")
    axes[0].set_yticks(range(len(e6["joints"])))
    axes[0].set_yticklabels([j.replace("_", " ") for j in e6["joints"]], fontsize=7.5)
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="mean |Δscore|")
    fig.savefig(FIG / "fig4.png", dpi=600)
    plt.close(fig)


def main(deep="tt", attr="histgb"):
    FIG.mkdir(parents=True, exist_ok=True)
    tables = json.loads((RESULTS / "tables.json").read_text(encoding="utf-8"))
    fig4(tables)
    if (RESULTS / f"e3_adapt_{deep}.json").exists():
        fig5(json.loads((RESULTS / f"e3_adapt_{deep}.json").read_text(encoding="utf-8")))
    e6p = RESULTS / f"e6_attr_{attr}.json"
    if e6p.exists():
        e6 = json.loads(e6p.read_text(encoding="utf-8"))
        fig6(e6)
        fig7(e6)
    print("figures ->", FIG)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--deep", default="tt")
    ap.add_argument("--attr", default="histgb")
    a = ap.parse_args()
    main(a.deep, a.attr)
