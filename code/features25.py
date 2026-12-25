"""KIMORE 原生 25 关节布局的手工特征（对照 17 关节主协议）。

与 features.py（COCO-17 布局）同一套构造，但保留 Kinect v2 的原生 25 关节：
  * 坐标统计：mean / std / range × 25 × 3 = 225 维
  * 运动能量：3 维
  * 8 个关节角（均值 + 标准差 = 16 维），三元组按 KIMORE 25 关节名对应 COCO-17 的语义
  * 左右对称：12 维
合计 256 维。

角度三元组（顶点在中间）：
  shoulder (elbow, shoulder, hip), elbow (shoulder, elbow, wrist),
  hip (shoulder, hip, knee), knee (hip, knee, ankle)，左右对称。
"""
from __future__ import annotations

import numpy as np

# Kinect v2 25 关节索引（见 joint_map.KIMORE_JOINT_NAMES_25）
TRIPLETS_25 = [
    ("shoulder_l", 5, 4, 12),    # ElbowLeft, ShoulderLeft, HipLeft
    ("shoulder_r", 9, 8, 16),
    ("elbow_l", 4, 5, 6),
    ("elbow_r", 8, 9, 10),
    ("hip_l", 4, 12, 13),
    ("hip_r", 8, 16, 17),
    ("knee_l", 12, 13, 14),
    ("knee_r", 16, 17, 18),
]
LATERAL_PAIRS_25 = [(0, 1), (2, 3), (4, 5), (6, 7)]


def normalize25(seq) -> np.ndarray:
    """(T, 25, 3) -> 以全关节质心为中心、平均关节距离为尺度的归一化序列。"""
    seq = np.asarray(seq, dtype=float)
    pelvis = seq.mean(axis=1, keepdims=True)
    x = seq - pelvis
    scale = np.linalg.norm(x, axis=-1).mean(axis=1)
    scale = np.maximum(scale, 1e-6)[:, None, None]
    return x / scale


def _angle(a, b, c):
    u = a - b
    v = c - b
    nu = np.linalg.norm(u, axis=-1)
    nv = np.linalg.norm(v, axis=-1)
    cos = np.sum(u * v, axis=-1) / np.maximum(nu * nv, 1e-8)
    return np.arccos(np.clip(cos, -1.0, 1.0))


def angles25(seq) -> np.ndarray:
    x = np.asarray(seq, dtype=float)
    cols = [_angle(x[:, i, :], x[:, j, :], x[:, k, :]) for _, i, j, k in TRIPLETS_25]
    return np.stack(cols, axis=1)


def symmetry25(seq) -> np.ndarray:
    ang = angles25(seq)
    feats = []
    for i, j in LATERAL_PAIRS_25:
        diff = np.abs(ang[:, i] - ang[:, j])
        feats.append(float(diff.mean()))
        feats.append(float(diff.std()))
        a = ang[:, i] - ang[:, i].mean()
        b = ang[:, j] - ang[:, j].mean()
        den = float(np.sqrt((a * a).sum() * (b * b).sum()))
        feats.append(float((a * b).sum() / den) if den > 1e-8 else 0.0)
    return np.array(feats, dtype=float)


def sequence_features25(seq) -> np.ndarray:
    """(T, 25, 3) 已归一化序列 -> 256 维特征。"""
    x = np.asarray(seq, dtype=float)
    if x.shape[1:] != (25, 3):
        raise ValueError(f"expect (T, 25, 3), got {x.shape}")
    t = x.shape[0]
    stats = np.concatenate([
        x.mean(axis=0).ravel(),
        x.std(axis=0).ravel(),
        (x.max(axis=0) - x.min(axis=0)).ravel(),
    ])
    if t > 1:
        speed = np.linalg.norm(np.diff(x, axis=0), axis=-1)
        energy = speed.mean(axis=1)
        dyn = np.array([energy.mean(), energy.std(), float(t)])
    else:
        dyn = np.array([0.0, 0.0, 1.0])
    ang = angles25(seq)
    ang_stats = np.concatenate([ang.mean(axis=0), ang.std(axis=0)])
    sym = symmetry25(seq)
    return np.concatenate([stats, dyn, ang_stats, sym])
