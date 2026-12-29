"""Joint-layout 敏感性（Table 7 第 1 行）：17 关节（面部 5 槽含 Head 填充，184 维）vs
12 个实测肢体关节（139 维），固定超参协议（与 Table 9 / v17_featvars_runs.py 相同）：
  Ridge(alpha=100, StandardScaler) 与 HistGBR(默认超参)，5 seeds × 5 折受试者分组；
  in-domain（FMS-front、KIMORE）与零样本跨库（FMS-front → KIMORE）。
目标为原始评分（FMS 0–3 均分、KIMORE 0–50 总分），与 Table 9 的固定超参协议一致；
（v0.29 之前本脚本用 0–1 归一目标，sklearn 的默认 HistGBR 对该目标缩放并非尺度不变，
17 关节基线因此落在 −0.062 而非 −0.122，见修订说明。）
输出：results/joint_layout_sens.json
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_core as ec  # noqa: E402
from metrics import auroc, spearman  # noqa: E402
from scipy.stats import rankdata  # noqa: E402
from splits import group_kfold  # noqa: E402


def _models(seed):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return {
        "Ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=100.0)),
        "HistGBR": lambda: HistGradientBoostingRegressor(random_state=seed),
    }


def in_domain(key):
    ds = ec.load_dataset(key)
    out = {}
    for mname in ("Ridge", "HistGBR"):
        rows = []
        for s in range(5):
            oof = np.zeros(len(ds["y"]))
            for tr, te in group_kfold(ds["g"], 5, seed=s):
                m = _models(s)[mname]()
                m.fit(ds["X"][tr], ds["y"][tr])
                oof[te] = m.predict(ds["X"][te])
            rows.append(dict(rho=spearman(ds["y"], oof), auc=auroc(ds["poor"], -oof)))
        out[mname] = {k: [float(r[k]) for r in rows] for k in ("rho", "auc")}
    return out


def cross(src_key, tgt_key):
    src, tgt = ec.load_dataset(src_key), ec.load_dataset(tgt_key)
    out = {}
    for mname in ("Ridge", "HistGBR"):
        rows = []
        for s in range(5):
            m = _models(s)[mname]()
            m.fit(src["X"], src["y"])
            pred = m.predict(tgt["X"])
            rows.append(dict(rho=spearman(tgt["y"], pred), auc=auroc(tgt["poor"], -pred)))
        out[mname] = {k: [float(r[k]) for r in rows] for k in ("rho", "auc")}
    return out


def main():
    res = {
        "indomain_fms_17": in_domain("fms_front"), "indomain_fms_12": in_domain("fms_front12"),
        "indomain_kim_17": in_domain("kimore"), "indomain_kim_12": in_domain("kimore12"),
        "cross_17": cross("fms_front", "kimore"), "cross_12": cross("fms_front12", "kimore12"),
    }
    for mname in ("Ridge", "HistGBR"):
        print(f"== {mname}")
        for tag in ("indomain_fms", "indomain_kim", "cross"):
            a = np.array(res[f"{tag}_17"][mname]["rho"]); b = np.array(res[f"{tag}_12"][mname]["rho"])
            aa = np.array(res[f"{tag}_17"][mname]["auc"]); ab = np.array(res[f"{tag}_12"][mname]["auc"])
            print(f"  {tag:14s} 17j rho {a.mean():.3f}±{a.std(ddof=1):.3f} auc {aa.mean():.3f} | "
                  f"12j rho {b.mean():.3f}±{b.std(ddof=1):.3f} auc {ab.mean():.3f}")
    ec.save_json(ec.RESULTS / "joint_layout_sens.json", res)


if __name__ == "__main__":
    main()
