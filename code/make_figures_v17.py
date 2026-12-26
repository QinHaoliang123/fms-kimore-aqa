"""v0.17 figures 1-4 (review M5, minor 4, 5, 6, 7).

Fig 1: in-domain + zero-shot bars (title no longer says only 'zero-shot'; unicode minus).
Fig 2: few-shot adaptation curves with ±1 SD bands and the two HistGBR references
       (k-shot and FMS + k joint) from results/v17_boot.json.
Fig 3: joint occlusion profiles (unicode minus in title).
Fig 4: temporal occlusion heat maps, each panel on its own colour scale.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "draft" / "figures"

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 300, "savefig.dpi": 600, "savefig.bbox": "tight",
                     "axes.unicode_minus": True})
C_FMS = "#2f6db3"
C_KIM = "#c8553d"
C_GREY = "#8a8a8a"
MINUS = "\u2212"


def _minus(s):
    return s.replace("-", MINUS)


def fig1():
    t = json.loads((RES / "tables.json").read_text(encoding="utf-8"))
    cells = t["table4"]["cells"]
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
    for ax, vals, title, ylim in ((axes[0], rhos, "Spearman ρ", (-0.3, 1)),
                                  (axes[1], aucs, "AUROC (poor)", (0.3, 1))):
        bars = ax.bar(range(4), vals, color=cols, hatch=hatches, edgecolor="white", width=0.62)
        for i, b in enumerate(bars):
            if vals[i] >= 0:
                ax.text(b.get_x() + b.get_width() / 2, vals[i] + 0.02, _minus(f"{vals[i]:.2f}"),
                        ha="center", va="bottom", fontsize=8)
            else:
                ax.text(b.get_x() + b.get_width() / 2, vals[i] - 0.02, _minus(f"{vals[i]:.2f}"),
                        ha="center", va="top", fontsize=8)
        ax.set_xticks(range(4))
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=10)
        ax.axhline(0.5 if "AUROC" in title else 0, color="black", lw=0.6, ls=":")
    fig.suptitle("In-domain and zero-shot cross-dataset performance (Feature + HistGBR)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig1.png", dpi=600)
    plt.close(fig)


def fig2(boot):
    ks = [1, 3, 5]
    styles = [
        ("linear", "Linear probe", "#1f77b4", "-", "o"),
        ("adapter", "Bottleneck adapter", "#ff7f0e", "-", "s"),
        ("lora", "LoRA r=8", "#2ca02c", "-", "^"),
        ("full", "Full fine-tuning", "#d62728", "-", "v"),
        ("kshot", "HistGBR, k-shot", "#000000", "--", "D"),
        ("joint", "HistGBR, FMS + k joint", "#9467bd", ":", "P"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4))
    for ax, key, ttl in ((axes[0], "rho", "Spearman ρ"), (axes[1], "auc", "AUROC (poor)")):
        c = boot["cells"]
        none_m = [c[str(k)]["none"][f"{key}_mean"] for k in ks]
        none_s = [c[str(k)]["none"][f"{key}_sd"] for k in ks]
        ax.plot(ks, none_m, color=C_GREY, ls="--", lw=1.2, marker="s", ms=4,
                label="No adaptation")
        ax.fill_between(ks, np.array(none_m) - none_s, np.array(none_m) + none_s,
                        color=C_GREY, alpha=0.15, lw=0)
        for reg, lab, col, ls, mk in styles:
            m = np.array([c[str(k)][reg][f"{key}_mean"] for k in ks])
            s = np.array([c[str(k)][reg][f"{key}_sd"] for k in ks])
            ax.plot(ks, m, color=col, ls=ls, lw=1.4, marker=mk, ms=4, label=lab)
            ax.fill_between(ks, m - s, m + s, color=col, alpha=0.12, lw=0)
        ax.set_xlabel("k target participants")
        ax.set_xticks(ks)
        ax.set_xlim(0.6, 5.4)
        ax.set_title(ttl, fontsize=10)
        ax.grid(alpha=0.25, lw=0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=6.8, frameon=False,
               bbox_to_anchor=(0.5, -0.04), handlelength=1.8, columnspacing=0.9)
    fig.suptitle("Few-shot adaptation to KIMORE (Temporal Transformer backbone; mean ± SD over 20 draws)",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(FIG / "fig2.png", dpi=600)
    plt.close(fig)


def fig3():
    e6 = json.loads((RES / "e6_attr_histgb.json").read_text(encoding="utf-8"))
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
    ax.set_title(_minus(rf"Joint occlusion sensitivity: $\rho_{{\mathrm{{attr}}}}$ = {ai['rho_mean']:.2f}, "
                        rf"J@5 = {ai['j5_mean']:.2f}"), fontsize=9.5)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig3.png", dpi=600)
    plt.close(fig)


def fig4():
    e6 = json.loads((RES / "e6_attr_histgb.json").read_text(encoding="utf-8"))
    jf = np.array(e6["joint_phase"]["fms"])
    jk = np.array(e6["joint_phase"]["kimore"])
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True)
    for ax, M, ttl in ((axes[0], jf, "FMS-front"), (axes[1], jk, "KIMORE")):
        im = ax.imshow(M, aspect="auto", cmap="viridis", vmin=0, vmax=float(M.max()))
        ax.set_xticks(range(M.shape[1]))
        ax.set_xticklabels([f"{i+1}" for i in range(M.shape[1])], fontsize=7)
        ax.set_title(ttl, fontsize=9.5)
        ax.set_xlabel("temporal window (8 windows of 8 frames)")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=6.5)
        cb.set_label("mean |Δscore|", fontsize=7)
    axes[0].set_yticks(range(len(e6["joints"])))
    axes[0].set_yticklabels([j.replace("_", " ") for j in e6["joints"]], fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig4.png", dpi=600)
    plt.close(fig)


def main():
    fig1()
    if (RES / "v17_boot.json").exists():
        boot = json.loads((RES / "v17_boot.json").read_text(encoding="utf-8"))
        fig2(boot)
    fig3()
    fig4()
    print("figures written")


if __name__ == "__main__":
    main()
