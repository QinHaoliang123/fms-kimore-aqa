"""E6 归因可靠性：关节遮挡敏感度 + 时间相位遮挡。

模型：E2 保存的深度主干权重 results/ckpt/{model}_{source}_s{seed}.pt（source = fms_front / kimore，seed 0–4）。
遮挡定义：
  * 关节遮挡：把待遮挡关节的整段轨迹替换为该关节在片段内的时间均值（关节“冻结”在原平均位置），
    其余关节不变；敏感度 s_j = mean_i |score_orig(i) − score_occ_j(i)|（0–1 归一分数单位）。
  * 跨库一致性：FMS-front（本域模型 on 本域数据）vs KIMORE（本域模型 on 本域数据）的 12 维
    实测肢体关节敏感度向量的 Spearman ρ 与 top-5 Jaccard；另给同一 FMS 模型在两域数据上的对比。
  * 时间相位：T=32 → 8 个 4 帧窗口，窗口内所有关节替换为整段均值姿态（Temporal-phase occlusion）；
    另算 12 关节 × 8 相位的热图矩阵（seed 0）。

用法：python code/run_e6_attr.py --model stgcnpp [--workers 5]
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
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CKPT = RESULTS / "ckpt"
LIMB_IDX = list(range(5, 17))
LIMB_NAMES = ["l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
              "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
T_DEEP = 32


def _load_model(model_name: str, source: str, seed: int):
    import torch
    import run_deep
    ck = torch.load(CKPT / f"{model_name}_{source}_s{seed}.pt", map_location="cpu", weights_only=False)
    model = run_deep.build_model(model_name)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model


def _predict(model, X, bs=128):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model(torch.from_numpy(np.ascontiguousarray(X[i:i + bs]))).numpy())
    return np.concatenate(out)


def _occlude_joints(X, joints):
    """返回遮挡一个/多个关节后的副本列表（每个关节一份）。"""
    res = []
    for j in joints:
        Z = X.copy()
        Z[:, :, j, :] = Z[:, :, j, :].mean(axis=1, keepdims=True)
        res.append(Z)
    return res


def _cell_worker(args):
    """一个 (source, seed) 的关节遮挡任务：返回 12 维敏感度向量 + 原始/遮挡分数。"""
    model_name, source, seed, desc = args
    import torch
    torch.set_num_threads(1)
    import run_deep
    ds = run_deep.load_seq_ds(source)
    model = _load_model(model_name, source, seed)
    s0 = _predict(model, ds["X"])
    vec = np.zeros(12)
    signed = np.zeros(12)
    for k, Z in enumerate(_occlude_joints(ds["X"], LIMB_IDX)):
        sk = _predict(model, Z)
        vec[k] = np.mean(np.abs(s0 - sk))
        signed[k] = np.mean(s0 - sk)
    # 同一模型跨域：把该模型应用到另一域的数据
    other = "kimore" if source == "fms_front" else "fms_front"
    do = run_deep.load_seq_ds(other)
    s0o = _predict(model, do["X"])
    vec_o = np.zeros(12)
    for k, Z in enumerate(_occlude_joints(do["X"], LIMB_IDX)):
        sk = _predict(model, Z)
        vec_o[k] = np.mean(np.abs(s0o - sk))
    return dict(model=model_name, source=source, seed=seed, vec=vec.tolist(),
                signed=signed.tolist(), vec_other=vec_o.tolist(), other=other)


def _phase_worker(args):
    """seed 0 模型：时间相位遮挡（8 窗口整体 + 12 关节 × 8 相位热图）。"""
    model_name, source = args
    import torch
    torch.set_num_threads(1)
    import run_deep
    ds = run_deep.load_seq_ds(source)
    X = ds["X"]
    model = _load_model(model_name, source, 0)
    s0 = _predict(model, X)
    T = X.shape[1]
    nw = 8
    edges = np.linspace(0, T, nw + 1).astype(int)
    # 整体相位
    phase = np.zeros(nw)
    for w in range(nw):
        Z = X.copy()
        Z[:, edges[w]:edges[w + 1], :, :] = X.mean(axis=1, keepdims=True)
        phase[w] = np.mean(np.abs(s0 - _predict(model, Z)))
    # 关节 × 相位
    jp = np.zeros((12, nw))
    for k, j in enumerate(LIMB_IDX):
        Zj = X.copy()
        base = Zj.copy()
        mu = X[:, :, j, :].mean(axis=1, keepdims=True)
        for w in range(nw):
            Z = base.copy()
            Z[:, edges[w]:edges[w + 1], j, :] = mu
            jp[k, w] = np.mean(np.abs(s0 - _predict(model, Z)))
    return dict(model=model_name, source=source, phase=phase.tolist(), joint_phase=jp.tolist(),
                edges=edges.tolist())


def _spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def _jaccard_topk(a, b, k=5):
    A = set(np.argsort(-np.asarray(a))[:k].tolist())
    B = set(np.argsort(-np.asarray(b))[:k].tolist())
    return len(A & B) / len(A | B)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="stgcnpp")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    m = a.model
    seps = ["fms_front", "kimore"]
    jobs = [(m, src, s, "") for src in seps for s in range(5)]
    t0 = time.time()
    out = {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(_cell_worker, jobs):
            key = f"{r['source']}_s{r['seed']}"
            out[key] = r
            print(f"  joint occ {key} done {time.time()-t0:.0f}s", flush=True)
        phase = {}
        for r in ex.map(_phase_worker, [(m, src) for src in seps]):
            phase[f"{r['source']}_s0"] = r
            print(f"  phase {r['source']} done {time.time()-t0:.0f}s", flush=True)

    # 汇总：关节敏感度向量（按 seed），跨库一致性
    fms_v = np.array([out[f"fms_front_s{s}"]["vec"] for s in range(5)])
    kim_v = np.array([out[f"kimore_s{s}"]["vec"] for s in range(5)])
    # 同一 FMS 模型跨域（模型固定为 FMS，数据变为 KIMORE）
    fms_on_kim = np.array([out[f"fms_front_s{s}"]["vec_other"] for s in range(5)])
    rho_seed = [_spearman(fms_v[s], kim_v[s]) for s in range(5)]
    jac_seed = [_jaccard_topk(fms_v[s], kim_v[s]) for s in range(5)]
    rho_same_model = [_spearman(fms_v[s], fms_on_kim[s]) for s in range(5)]
    jac_same_model = [_jaccard_topk(fms_v[s], fms_on_kim[s]) for s in range(5)]
    mean_fms = fms_v.mean(0)
    mean_kim = kim_v.mean(0)
    top5_fms = [LIMB_NAMES[i] for i in np.argsort(-mean_fms)[:5]]
    top5_kim = [LIMB_NAMES[i] for i in np.argsort(-mean_kim)[:5]]
    top5_both = [LIMB_NAMES[i] for i in range(12)
                 if i in set(np.argsort(-mean_fms)[:5].tolist()) & set(np.argsort(-mean_kim)[:5].tolist())]

    # 相位
    ph_fms = np.array(phase["fms_front_s0"]["phase"])
    ph_kim = np.array(phase["kimore_s0"]["phase"])
    jp_fms = np.array(phase["fms_front_s0"]["joint_phase"])
    jp_kim = np.array(phase["kimore_s0"]["joint_phase"])
    res = {
        "model": m,
        "joints": LIMB_NAMES,
        "fms_vec_per_seed": fms_v.tolist(), "kimore_vec_per_seed": kim_v.tolist(),
        "fms_mean": mean_fms.tolist(), "kimore_mean": mean_kim.tolist(),
        "top5_fms": top5_fms, "top5_kimore": top5_kim, "top5_both": top5_both,
        "agreement_indomain": {"rho_per_seed": rho_seed, "jaccard5_per_seed": jac_seed,
                               "rho_mean": float(np.mean(rho_seed)), "rho_sd": float(np.std(rho_seed, ddof=1)),
                               "j5_mean": float(np.mean(jac_seed))},
        "agreement_same_model_across_domain": {
            "rho_per_seed": rho_same_model, "jaccard5_per_seed": jac_same_model,
            "rho_mean": float(np.mean(rho_same_model)), "j5_mean": float(np.mean(jac_same_model)),
            "fms_model_on_kimore_mean": fms_on_kim.mean(0).tolist()},
        "phase": {"fms": ph_fms.tolist(), "kimore": ph_kim.tolist(),
                  "rho_fms_vs_kimore": _spearman(ph_fms, ph_kim),
                  "fms_firsthalf_vs_secondhalf": float(ph_fms[:4].mean() / max(ph_fms[4:].mean(), 1e-9)),
                  "kimore_firsthalf_vs_secondhalf": float(ph_kim[:4].mean() / max(ph_kim[4:].mean(), 1e-9)),
                  "edges": phase["fms_front_s0"]["edges"]},
        "joint_phase": {"fms": jp_fms.tolist(), "kimore": jp_kim.tolist(),
                        "rho_flat": _spearman(jp_fms.ravel(), jp_kim.ravel())},
        "elapsed_s": time.time() - t0,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"e6_attr_{m}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    np.savez_compressed(RESULTS / f"e6_attr_{m}.npz",
                        fms_v=fms_v, kim_v=kim_v, fms_on_kim=fms_on_kim,
                        jp_fms=jp_fms, jp_kim=jp_kim)
    print(json.dumps({k: res[k] for k in ("top5_fms", "top5_kimore", "top5_both",
                                          "agreement_indomain", "agreement_same_model_across_domain")},
                     indent=1))
    print("phase rho:", res["phase"]["rho_fms_vs_kimore"], "ratio 1st/2nd:",
          res["phase"]["fms_firsthalf_vs_secondhalf"], res["phase"]["kimore_firsthalf_vs_secondhalf"])


if __name__ == "__main__":
    main()
