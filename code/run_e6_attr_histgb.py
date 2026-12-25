"""E6 归因（主模型 Feature + HistGBR）：关节遮挡敏感度 + 时间相位遮挡，协议与 run_e6_attr.py 一致，
但对象是 Table 4 的主模型（HistGBR，184 维特征），因此在两个库上都有实际判别力的模型上测量归因。

定义（与深度版一致）：
  * 关节遮挡：把该关节整段轨迹替换为其片段内时间均值（关节冻结在平均位置）→ 重新提取 184 维特征 →
    预测；敏感度 s_j = mean_i |score_orig(i) - score_occ_j(i)|（0–1 归一分数单位），12 个实测肢体关节。
  * 时间相位：T=64 帧 → 8 个 8 帧窗口，窗口内所有关节替换为整段平均姿态；关节 × 相位热图（12×8，seed 0）。
  * 跨库一致性：FMS-front 本域模型（在 FMS-front 全量拟合）vs KIMORE 本域模型（在 KIMORE 全量拟合）的
    12 维敏感度向量的 per-seed Spearman ρ 与 top-5 Jaccard；另给同一 FMS 模型用在 KIMORE 数据上的对比。

历史背景：每个源域用 E2 相同程序（nest 12 配置 × 3 内层折，seed=0）选超参，然后每 seed 全量重拟合。
输出：results/e6_attr_histgb.json + results/e6_attr_histgb.npz
用法：python code/run_e6_attr_histgb.py [--workers 5]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_core as ec  # noqa: E402
from run_e6_attr import LIMB_IDX, LIMB_NAMES, _jaccard_topk, _spearman  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CACHE = ROOT / "cache"
SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import features  # noqa: E402

T_FEAT = 64
N_WIN = 8
SEEDS = list(range(5))


def _load_source(source: str):
    """返回 (ds, S)：ds 为 exp_core 数据集（184 维特征顺序），S 为与其逐行对齐的归一化 64 帧序列。"""
    ds = ec.load_dataset(source)
    feat = np.load(CACHE / "fms_features_v1.npz", allow_pickle=True) if source.startswith("fms") \
        else np.load(CACHE / "kimore_features_v1.npz", allow_pickle=True)
    if source.startswith("fms"):
        seq = np.load(CACHE / "fms_seq_v1.npy", mmap_mode="r")
        view = "front" if "front" in source else "side"
        mask = feat["ok"] & (feat["view"] == view)
    else:
        seq = np.load(CACHE / "kimore_seq_v1.npy", mmap_mode="r")
        mask = feat["ok"]
    S = np.ascontiguousarray(seq[mask], dtype=np.float64)
    assert S.shape[0] == ds["X"].shape[0], (S.shape, ds["X"].shape)
    return ds, S


def _featurize(Z):
    """批量把 (n, T, V, 3) 序列转 184 维特征矩阵。"""
    return np.stack([features.sequence_features(Z[i]) for i in range(len(Z))])


def _occl_feats(S, joints):
    """对每个关节 j 返回遮挡后的特征矩阵（复制 S 并冻结该关节，重新提特征）。"""
    out = []
    for j in joints:
        Z = S.copy()
        Z[:, :, j, :] = Z[:, :, j, :].mean(axis=1, keepdims=True)
        out.append(_featurize(Z))
    return out


def _phase_feats(S, n_win=N_WIN):
    """8 窗口整体姿态遮挡后的特征矩阵列表；以及关节 × 相位矩阵所需的逐 (关节, 窗口) 特征。"""
    T = S.shape[1]
    edges = np.linspace(0, T, n_win + 1).astype(int)
    mu = S.mean(axis=1, keepdims=True)              # 整段平均姿态 (n, 1, V, 3)
    ph = []
    for w in range(n_win):
        Z = S.copy()
        Z[:, edges[w]:edges[w + 1], :, :] = mu
        ph.append(_featurize(Z))
    jp = {}
    for k, j in enumerate(LIMB_IDX):
        for w in range(n_win):
            Z = S.copy()
            Z[:, edges[w]:edges[w + 1], j, :] = mu[:, 0, j, :][:, None, :]
            jp[(k, w)] = _featurize(Z)
    return edges, ph, jp


def _vec_from(model, base, feats):
    return np.array([float(np.mean(np.abs(base - model.predict(F)))) for F in feats])


def _tune_task(source):
    t0 = time.time()
    ds = ec.load_dataset(source)
    cfg, _model, recs = ec.fit_histgb_tuned(ds["X"], ds["y01"], ds["g"], seed=0)
    return source, cfg, recs, time.time() - t0


def _attr_task(args):
    source, seed, cfg, do_jp = args
    from sklearn.ensemble import HistGradientBoostingRegressor
    t0 = time.time()
    ds, S = _load_source(source)
    X, y01 = ds["X"], ds["y01"]
    model = HistGradientBoostingRegressor(random_state=seed, **cfg).fit(X, y01)
    base = model.predict(X)
    feats = _occl_feats(S, LIMB_IDX)
    vec = _vec_from(model, base, feats)
    signed = np.array([float(np.mean(base - model.predict(F))) for F in feats])
    # 该模型用到另一库数据上的关节敏感度
    other = "kimore" if source == "fms_front" else "fms_front"
    do, So = _load_source(other)
    bo = model.predict(do["X"])
    vec_o = _vec_from(model, bo, _occl_feats(So, LIMB_IDX))
    # 时间相位（整段 + 关节×相位）
    edges, ph, jp = _phase_feats(S)
    phase = np.array([float(np.mean(np.abs(base - model.predict(F)))) for F in ph])
    jp_mat = None
    if do_jp:
        jp_mat = np.zeros((len(LIMB_IDX), len(edges) - 1))
        for (k, w), F in jp.items():
            jp_mat[k, w] = float(np.mean(np.abs(base - model.predict(F))))
    return dict(model="histgb", source=source, seed=seed, vec=vec, signed=signed,
                vec_other=vec_o, other=other, phase=phase, joint_phase=jp_mat,
                edges=edges.tolist(), secs=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--no-parallel", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    sources = ["fms_front", "kimore"]
    if a.no_parallel:
        tuned = {s: _tune_task(s) for s in sources}
    else:
        with ProcessPoolExecutor(max_workers=2) as ex:
            tuned = {r[0]: r for r in ex.map(_tune_task, sources)}
    cfgs = {s: tuned[s][1] for s in sources}
    for s in sources:
        print(f"[tune] {s}: cfg={cfgs[s]} secs={tuned[s][3]:.0f} inner_rho={max(r['inner_rho'] for r in tuned[s][2]):.3f}", flush=True)
    jobs = [(s, seed, cfgs[s], seed == 0) for s in sources for seed in SEEDS]
    out = {}
    if a.no_parallel:
        for j in jobs:
            r = _attr_task(j)
            out[f"{r['source']}_s{r['seed']}"] = r
            print(f"  attr {r['source']} s{r['seed']} done {time.time()-t0:.0f}s ({r['secs']:.0f}s)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for r in ex.map(_attr_task, jobs):
                out[f"{r['source']}_s{r['seed']}"] = r
                print(f"  attr {r['source']} s{r['seed']} done {time.time()-t0:.0f}s ({r['secs']:.0f}s)", flush=True)

    fms_v = np.array([out[f"fms_front_s{s}"]["vec"] for s in range(5)])
    kim_v = np.array([out[f"kimore_s{s}"]["vec"] for s in range(5)])
    fms_on_kim = np.array([out[f"fms_front_s{s}"]["vec_other"] for s in range(5)])
    kim_on_fms = np.array([out[f"kimore_s{s}"]["vec_other"] for s in range(5)])
    rho_seed = [_spearman(fms_v[s], kim_v[s]) for s in range(5)]
    jac_seed = [_jaccard_topk(fms_v[s], kim_v[s]) for s in range(5)]
    rho_same = [_spearman(fms_v[s], fms_on_kim[s]) for s in range(5)]
    jac_same = [_jaccard_topk(fms_v[s], fms_on_kim[s]) for s in range(5)]
    mean_fms, mean_kim = fms_v.mean(0), kim_v.mean(0)
    top5_fms = [LIMB_NAMES[i] for i in np.argsort(-mean_fms)[:5]]
    top5_kim = [LIMB_NAMES[i] for i in np.argsort(-mean_kim)[:5]]
    top5_both = [LIMB_NAMES[i] for i in range(12)
                 if i in set(np.argsort(-mean_fms)[:5].tolist()) & set(np.argsort(-mean_kim)[:5].tolist())]
    ph_fms = np.array([out[f"fms_front_s{s}"]["phase"] for s in range(5)]).mean(0)
    ph_kim = np.array([out[f"kimore_s{s}"]["phase"] for s in range(5)]).mean(0)
    jp_fms = np.array(out["fms_front_s0"]["joint_phase"])
    jp_kim = np.array(out["kimore_s0"]["joint_phase"])
    res = {
        "model": "histgb",
        "joints": LIMB_NAMES,
        "fms_vec_per_seed": fms_v.tolist(), "kimore_vec_per_seed": kim_v.tolist(),
        "fms_mean": mean_fms.tolist(), "kimore_mean": mean_kim.tolist(),
        "top5_fms": top5_fms, "top5_kimore": top5_kim, "top5_both": top5_both,
        "agreement_indomain": {"rho_per_seed": rho_seed, "jaccard5_per_seed": jac_seed,
                               "rho_mean": float(np.mean(rho_seed)), "rho_sd": float(np.std(rho_seed, ddof=1)),
                               "j5_mean": float(np.mean(jac_seed))},
        "agreement_same_model_across_domain": {
            "direction": "fms_model_on_kimore",
            "rho_per_seed": rho_same, "jaccard5_per_seed": jac_same,
            "rho_mean": float(np.mean(rho_same)), "j5_mean": float(np.mean(jac_same)),
            "fms_model_on_kimore_mean": fms_on_kim.mean(0).tolist(),
            "kimore_model_on_fms_mean": kim_on_fms.mean(0).tolist(),
            "kimore_model_on_fms_rho": [_spearman(kim_v[s], kim_on_fms[s]) for s in range(5)],
            "kimore_model_on_fms_j5": [_jaccard_topk(kim_v[s], kim_on_fms[s]) for s in range(5)],
        },
        "phase": {"fms": ph_fms.tolist(), "kimore": ph_kim.tolist(),
                  "rho_fms_vs_kimore": _spearman(ph_fms, ph_kim),
                  "fms_firsthalf_vs_secondhalf": float(ph_fms[:4].mean() / max(ph_fms[4:].mean(), 1e-9)),
                  "kimore_firsthalf_vs_secondhalf": float(ph_kim[:4].mean() / max(ph_kim[4:].mean(), 1e-9)),
                  "edges": out["fms_front_s0"]["edges"], "n_windows": N_WIN},
        "joint_phase": {"fms": jp_fms.tolist(), "kimore": jp_kim.tolist(),
                        "rho_flat": _spearman(jp_fms.ravel(), jp_kim.ravel())},
        "configs": cfgs,
        "elapsed_s": time.time() - t0,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "e6_attr_histgb.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    np.savez_compressed(RESULTS / "e6_attr_histgb.npz", fms_v=fms_v, kim_v=kim_v,
                        fms_on_kim=fms_on_kim, jp_fms=jp_fms, jp_kim=jp_kim)
    print(json.dumps({k: res[k] for k in ("top5_fms", "top5_kimore", "top5_both",
                                          "agreement_indomain")}, indent=1))
    print("same-model rho:", res["agreement_same_model_across_domain"]["rho_mean"],
          "j5:", res["agreement_same_model_across_domain"]["j5_mean"])
    print("phase rho:", res["phase"]["rho_fms_vs_kimore"], "ratio 1st/2nd:",
          res["phase"]["fms_firsthalf_vs_secondhalf"], res["phase"]["kimore_firsthalf_vs_secondhalf"])
    print("elapsed", round(res["elapsed_s"], 1))


if __name__ == "__main__":
    main()
