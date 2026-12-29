"""Figure 5 (v0.29): forest plot of the factor screens.

One row per factor level; two points per row (in-domain rho and zero-shot rho), each with a
95% subject-cluster bootstrap interval.  All point estimates are those of the cited tables
(Tables 4, 6, 7, 9, 10); intervals are computed here from the per-record prediction arrays
in results/v29_forest_arrays.npz (built by code/v29_forest_preds.py).

Outputs
  results/v29_factor_forest.json   every point, interval and n, plus the published value
  draft/figures/fig5.png           the camera-ready figure (600 dpi)

Bootstrap: participants (subject ids) are resampled with replacement within the subset of
the row, 5,000 resamples drawn from numpy.random.RandomState(0); for rows whose estimate is
a mean over the five fitted models the same resample is applied to all five.  Percentile
interval.  This is a descriptive interval for fixed predictions, as elsewhere in the paper.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "draft" / "figures"
N_BOOT = 5000
BSEED = 0

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 300, "savefig.dpi": 600, "savefig.bbox": "tight",
                     "axes.unicode_minus": True})
C_FMS = "#2f6db3"
C_KIM = "#c8553d"
C_TX = "#333333"
MINUS = "\u2212"


def _rho(a, b):
    ra = rankdata(a).astype(np.float64)
    rb = rankdata(b).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    return float((ra * rb).sum() / np.sqrt((ra * ra).sum() * (rb * rb).sum()))


def _stat(P, y):
    # P: (S, n) array of fixed predictions; mean over rows of Spearman rho
    return float(np.mean([_rho(P[s], y) for s in range(P.shape[0])]))


def point_ci(P, y, g, mask=None, n_boot=N_BOOT, seed=BSEED):
    P = np.atleast_2d(P)
    if mask is None:
        mask = np.ones(len(y), bool)
    Pm, ym, gm = P[:, mask], y[mask], g[mask]
    pt = _stat(Pm, ym)
    subs = np.unique(gm)
    idx = [np.where(gm == s)[0] for s in subs]
    rng = np.random.RandomState(seed)
    draws = rng.randint(0, len(subs), (n_boot, len(subs)))
    vals = np.empty(n_boot)
    for b in range(n_boot):
        ii = np.concatenate([idx[j] for j in draws[b]])
        vals[b] = _stat(Pm[:, ii], ym[ii])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return pt, float(lo), float(hi), int(mask.sum()), int(len(subs))


def build_rows(A):
    """Row specification.  Returned dicts carry the data needed for the bootstrap."""
    yF, gF, sexF = A["fms_y"], A["fms_g"], A["fms_sex"]
    yS, gS = A["fms_side_y"], A["fms_side_g"]
    yK, gK = A["kim_y"], A["kim_g"]
    coh, sexK, ex = A["kim_cohort"], A["kim_sex"], A["kim_ex"]

    P_fk = A["pred_fk"]           # FMS-front -> KIMORE, five full-source fits
    P_sk = A["pred_sk"]           # FMS-side -> KIMORE
    oofF, oofS, oofK = A["oofF"][None, :], A["oofS"][None, :], A["oofK"][None, :]

    rows = []

    def add(block, label, ind, tr, note=""):
        # ind / tr: dict(P, y, g, mask)
        rows.append(dict(block=block, label=label, ind=ind, tr=tr, note=note))

    # ---- A: KIMORE target strata (in-domain: KIMORE OOF; transfer: FMS-front -> KIMORE)
    def A_ind(mask): return dict(P=oofK, y=yK, g=gK, mask=mask)
    def A_tr(mask): return dict(P=P_fk, y=yK, g=gK, mask=mask)

    allK = np.ones(len(yK), bool)
    add("A", "All KIMORE (reference)", A_ind(allK), A_tr(allK))
    add("A", "Controls (CG)*", A_ind(coh == "CG"), A_tr(coh == "CG"))
    add("A", "Patients (GPP)", A_ind(coh == "GPP"), A_tr(coh == "GPP"))
    add("A", "Women", A_ind(sexK == "F"), A_tr(sexK == "F"))
    add("A", "Men", A_ind(sexK == "M"), A_tr(sexK == "M"))
    for e in ("Es1", "Es2", "Es3", "Es4", "Es5"):
        add("A", e, A_ind(ex == e), A_tr(ex == e))

    # ---- B: FMS source and input controls (in-domain: FMS-front, FMS-side for the view row)
    allF = np.ones(len(yF), bool)
    add("B", "17 joints, 184 features (reference)", dict(P=A["fv_ind_orig184"], y=yF, g=gF, mask=allF),
        dict(P=A["fv_tr_orig184"], y=yK, g=gK, mask=allK))
    add("B", "12 limb joints (139 features)", dict(P=A["jl_ind_12"], y=yF, g=gF, mask=allF),
        dict(P=A["jl_tr_12"], y=yK, g=gK, mask=allK))
    allS = np.ones(len(yS), bool)
    add("B", "FMS-side as source (in-domain: FMS-side)", dict(P=oofS, y=yS, g=gS, mask=allS),
        dict(P=P_sk, y=yK, g=gK, mask=allK))
    names = {"seg184": "Segment-level scale",
             "noenergy181": "No energy / length entries (181)",
             "shape28": "Angles + symmetry only (28)",
             "smooth184": "3-point smoothing"}
    for k, lab in names.items():
        add("B", lab, dict(P=A[f"fv_ind_{k}"], y=yF, g=gF, mask=allF),
            dict(P=A[f"fv_tr_{k}"], y=yK, g=gK, mask=allK))
    add("B", "Item-centred labels", dict(P=A["if_ind"], y=A["fms_label_c"], g=gF, mask=allF),
        dict(P=A["if_tr"], y=A["kim_label_c"], g=gK, mask=allK))
    add("B", "Per-domain standardisation", dict(P=oofF, y=yF, g=gF, mask=allF),
        dict(P=A["uda_zscore"], y=yK, g=gK, mask=allK))
    add("B", "CORAL", dict(P=oofF, y=yF, g=gF, mask=allF),
        dict(P=A["uda_coral"], y=yK, g=gK, mask=allK))
    return rows


def main():
    replot = "--replot" in sys.argv
    if replot and (RES / "v29_factor_forest.json").exists():
        out = json.loads((RES / "v29_factor_forest.json").read_text(encoding="utf-8"))
        out_rows = out["rows"]
        print("replot from", RES / "v29_factor_forest.json")
    else:
        A = np.load(RES / "v29_forest_arrays.npz", allow_pickle=True)
        rows = build_rows(A)
        out_rows = []
        for r in rows:
            ipt = point_ci(r["ind"]["P"], r["ind"]["y"], r["ind"]["g"], r["ind"]["mask"])
            tpt = point_ci(r["tr"]["P"], r["tr"]["y"], r["tr"]["g"], r["tr"]["mask"])
            out_rows.append(dict(block=r["block"], label=r["label"],
                                 in_domain=dict(rho=ipt[0], ci=[ipt[1], ipt[2]], n=ipt[3], subjects=ipt[4]),
                                 transfer=dict(rho=tpt[0], ci=[tpt[1], tpt[2]], n=tpt[3], subjects=tpt[4])))
            print("%-46s  in %+.3f [%+.3f, %+.3f]  tr %+.3f [%+.3f, %+.3f]" % (
                r["label"], ipt[0], ipt[1], ipt[2], tpt[0], tpt[1], tpt[2]), flush=True)

        out = dict(meta=dict(n_boot=N_BOOT, boot_seed=BSEED, unit="participant (subject-cluster bootstrap)",
                             estimator="Spearman rho; mean over fitted models where several",
                             n_rows=len(out_rows)),
                   rows=out_rows)
        (RES / "v29_factor_forest.json").write_text(json.dumps(out, indent=1, ensure_ascii=False),
                                                    encoding="utf-8")
        print("saved", RES / "v29_factor_forest.json")

    # ------------------------------------------------------------------ figure
    entries = []
    entries.append(("header", "KIMORE target strata"))
    for o in out_rows:
        if o["block"] == "A":
            entries.append(("row", o))
    entries.append(("header", "FMS source and input controls"))
    for o in out_rows:
        if o["block"] == "B":
            entries.append(("row", o))

    n_lines = len(entries) + 1.2
    fig, ax = plt.subplots(figsize=(6.10, 0.265 * n_lines + 1.05))
    y = n_lines
    ytick_pos, ytick_lab, ytick_style = [], [], []
    for i, it in enumerate(entries):
        if it[0] == "header":
            y -= 0.15
            ax.text(-0.015, y, it[1], transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=7.8, fontweight="bold", color="#222222")
            y -= 1.0
        else:
            _, o = it
            ind, tr = o["in_domain"], o["transfer"]
            col = C_KIM if o["block"] == "A" else C_FMS
            ax.plot([tr["rho"], ind["rho"]], [y, y], color="#bbbbbb", lw=0.9, zorder=1)
            ax.errorbar(ind["rho"], y, xerr=[[ind["rho"] - ind["ci"][0]], [ind["ci"][1] - ind["rho"]]],
                        fmt="o", color=col, mfc=col, mec=col, ms=4.2, elinewidth=1.0, capsize=1.8, zorder=4)
            ax.errorbar(tr["rho"], y, xerr=[[tr["rho"] - tr["ci"][0]], [tr["ci"][1] - tr["rho"]]],
                        fmt="s", color=C_TX, mfc="white", mec=C_TX, ms=3.8, mew=0.9,
                        elinewidth=0.9, capsize=1.8, zorder=3, alpha=0.95)
            y += 0
            ytick_pos.append(y)
            ytick_lab.append(o["label"])
            y -= 1.0

    ax.set_ylim(0.2, n_lines + 0.35)
    ax.set_xlabel("Spearman \u03c1 (rank agreement with the true score)", fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.set_yticks(ytick_pos)
    ax.set_yticklabels(ytick_lab, fontsize=7.6)
    ax.tick_params(axis="x", labelsize=8)

    lo = min(o[k]["ci"][0] for o in out_rows for k in ("in_domain", "transfer"))
    hi = max(o[k]["ci"][1] for o in out_rows for k in ("in_domain", "transfer"))
    ax.set_xlim(lo - 0.035, hi + 0.035)
    ax.set_xticks(np.arange(-0.4, 0.81, 0.2))
    ax.axvline(0.0, color="#555555", lw=0.7, ls=(0, (1.5, 1.5)), zorder=0)
    ax.axvspan(ax.get_xlim()[0], 0.0, color="#f2f2f2", zorder=-1)
    ax.text(0.0, ax.get_ylim()[1], " chance", fontsize=7.2, color="#555555", va="top", ha="left")

    handles = [
        Line2D([], [], marker="o", ls="", color=C_FMS, mfc=C_FMS, mec=C_FMS, ms=4.2,
               label="In-domain, FMS (out-of-fold)"),
        Line2D([], [], marker="o", ls="", color=C_KIM, mfc=C_KIM, mec=C_KIM, ms=4.2,
               label="In-domain, KIMORE (out-of-fold)"),
        Line2D([], [], marker="s", ls="", color=C_TX, mfc="white", mec=C_TX, ms=3.8, mew=0.9,
               label="Zero-shot to KIMORE"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.42, 1.005), ncol=3,
              frameon=False, fontsize=7.4, handletextpad=0.35, columnspacing=1.1)

    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig5.png", dpi=600)
    plt.close(fig)
    print("saved", FIG / "fig5.png")


if __name__ == "__main__":
    main()
