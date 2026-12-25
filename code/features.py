"""骨架序列的归一化、手工特征与运动学描述子。

输入约定（全项目统一）：
    seq: ndarray, shape = (T, V, C)
    T = 帧数（按动作片段裁好），V = 关节数，C = 坐标维数（3: x,y,z）

关节编号约定为 COCO-17（与 code/joint_map.py 、models_sota.build_graph 一致）：
    0 nose, 1/2 eyes, 3/4 ears,
    5 l_shoulder, 6 r_shoulder, 7 l_elbow, 8 r_elbow, 9 l_wrist, 10 r_wrist,
    11 l_hip, 12 r_hip, 13 l_knee, 14 r_knee, 15 l_ankle, 16 r_ankle

说明：
- 归一化以“全部关节质心”为中心、以“平均关节距离”为尺度；
  拿到真实数据、确认骨架定义后，建议改成“骨盆（双髋中点）为中心、躯干长为尺度”，
  改一个常量即可（见 TODO）。
- 手工特征 = 坐标统计 + 运动能量 + 关节角度统计 + 左右对称性（运动学描述子）；
  它们是表格基线（Ridge / HistGradientBoosting）的输入，也是深度模型特征对齐的参照。
  各段维度（V=17, C=3）：坐标统计 3*V*C = 153；动态 3；
  关节角度（8 个角 × 均值/标准差）= 16；左右对称 12（4 对关节 × 均值/标准差/左右相关）；
  合计 184 维。
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "normalize_sequence",
    "joint_angles",
    "symmetry_features",
    "sequence_features",
    "limb12_features",
]

# COCO-17 中的 12 个肢体实测关节（肩/肘/腕/髋/膝/踝 各左右），去掉 5 个面部槽位
LIMB12_IDX = list(range(5, 17))

# TODO(data): 确认 3D-Yoga / M3GYM 的骨架关节定义后，填入髋关节索引（如 3D-Yoga 用 Kinect 25 关节）
HIP_JOINT_IDX = None

# COCO-17 关节名 -> 索引
COCO17 = {
    "nose": 0,
    "l_shoulder": 5, "r_shoulder": 6,
    "l_elbow": 7, "r_elbow": 8,
    "l_wrist": 9, "r_wrist": 10,
    "l_hip": 11, "r_hip": 12,
    "l_knee": 13, "r_knee": 14,
    "l_ankle": 15, "r_ankle": 16,
}

# (名称, 近端点, 顶点, 远端点)：角度定义在顶点处，顺序固定，便于跨域对齐
ANGLE_TRIPLETS = [
    ("shoulder_l", 7, 5, 11),    # 肘-肩-髋
    ("shoulder_r", 8, 6, 12),
    ("elbow_l", 5, 7, 9),        # 肩-肘-腕
    ("elbow_r", 6, 8, 10),
    ("hip_l", 5, 11, 13),        # 肩-髋-膝
    ("hip_r", 6, 12, 14),
    ("knee_l", 11, 13, 15),      # 髋-膝-踝
    ("knee_r", 12, 14, 16),
]

# 左右对称的关节角对（索引对应 ANGLE_TRIPLETS 的顺序）
LATERAL_PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7)]


def normalize_sequence(seq) -> np.ndarray:
    """(T, V, C) -> 平移/尺度归一化后的同形数组。"""
    seq = np.asarray(seq, dtype=float)
    if seq.ndim != 3:
        raise ValueError(f"expect (T, V, C), got {seq.shape}")
    if HIP_JOINT_IDX is not None:
        pelvis = seq[:, [HIP_JOINT_IDX], :]
    else:
        pelvis = seq.mean(axis=1, keepdims=True)
    x = seq - pelvis
    scale = np.linalg.norm(x, axis=-1).mean(axis=1)  # (T,)
    scale = np.maximum(scale, 1e-6)[:, None, None]
    return x / scale


def _angle(a, b, c) -> np.ndarray:
    """顶点 b 处的夹角（弧度），a/b/c 形状均为 (T, 3)。"""
    u = a - b
    v = c - b
    nu = np.linalg.norm(u, axis=-1)
    nv = np.linalg.norm(v, axis=-1)
    cos = np.sum(u * v, axis=-1) / np.maximum(nu * nv, 1e-8)
    return np.arccos(np.clip(cos, -1.0, 1.0))


def joint_angles(seq) -> np.ndarray:
    """8 个关节角（弧度），返回 (T, 8)，列顺序与 ANGLE_TRIPLETS 一致。

    需要 COCO-17 关节布局；其他布局应先经 joint_map 重映射。
    角度对平移、旋转和各向同性缩放不变，故直接用原始坐标计算。
    """
    x = np.asarray(seq, dtype=float)
    if x.ndim != 3 or x.shape[1] < 17:
        raise ValueError(f"joint_angles expects (T, V>=17, C), got {x.shape}")
    cols = [_angle(x[:, i, :], x[:, j, :], x[:, k, :]) for _, i, j, k in ANGLE_TRIPLETS]
    return np.stack(cols, axis=1)


def symmetry_features(seq) -> np.ndarray:
    """左右对称性描述子，返回 (12,)：每对双侧关节角给出 3 个数。

    - 左右角差的均值、标准差（|θ_L − θ_R| 随时间）：衡量动作是否对称、是否单侧代偿；
    - 左右角序列的 Pearson 相关：衡量两侧是否“同节奏”联动（方差为 0 时记 0）。
    """
    ang = joint_angles(seq)  # (T, 8)
    feats = []
    for i, j in LATERAL_PAIRS:
        diff = np.abs(ang[:, i] - ang[:, j])
        feats.append(float(diff.mean()))
        feats.append(float(diff.std()))
        a = ang[:, i] - ang[:, i].mean()
        b = ang[:, j] - ang[:, j].mean()
        den = float(np.sqrt((a * a).sum() * (b * b).sum()))
        feats.append(float((a * b).sum() / den) if den > 1e-8 else 0.0)
    return np.array(feats, dtype=float)


def sequence_features(seq) -> np.ndarray:
    """把 (T, V, 3) 序列压成定长向量（V=17 时 184 维），供 GBDT / Ridge 等表格模型使用。"""
    x = normalize_sequence(seq)
    t, v, _ = x.shape
    stats = np.concatenate([
        x.mean(axis=0).ravel(),
        x.std(axis=0).ravel(),
        (x.max(axis=0) - x.min(axis=0)).ravel(),
    ])
    if t > 1:
        speed = np.linalg.norm(np.diff(x, axis=0), axis=-1)  # (T-1, V)
        energy = speed.mean(axis=1)
        dyn = np.array([energy.mean(), energy.std(), float(t)])
    else:
        dyn = np.array([0.0, 0.0, 1.0])

    ang = joint_angles(seq)
    ang_stats = np.concatenate([ang.mean(axis=0), ang.std(axis=0)])  # (16,)
    sym = symmetry_features(seq)                                    # (12,)
    return np.concatenate([stats, dyn, ang_stats, sym])


def limb12_features(seq) -> np.ndarray:
    """只用 12 个实测肢体关节（丢弃面部 5 槽）的敏感性特征，返回 (139,)。

    - 坐标统计（均值/标准差/幅度）与运动能量在 12 关节子序列上计算，质心也只用
      这 12 个关节（否则 Head 的 5 份副本会把质心拉向头部）；
    - 关节角（16 维）与左右对称（12 维）本来就只用 12 个肢体关节，数值与 184 维版一致；
    - 总计 3*12*3 = 108 + 3 + 16 + 12 = 139 维。
    """
    x = np.asarray(seq, dtype=float)
    if x.ndim != 3 or x.shape[1] != 17:
        raise ValueError(f"limb12_features expects (T, 17, 3), got {x.shape}")
    xl = normalize_sequence(x[:, LIMB12_IDX, :])
    t, v, _ = xl.shape
    stats = np.concatenate([
        xl.mean(axis=0).ravel(),
        xl.std(axis=0).ravel(),
        (xl.max(axis=0) - xl.min(axis=0)).ravel(),
    ])
    if t > 1:
        speed = np.linalg.norm(np.diff(xl, axis=0), axis=-1)
        energy = speed.mean(axis=1)
        dyn = np.array([energy.mean(), energy.std(), float(t)])
    else:
        dyn = np.array([0.0, 0.0, 1.0])
    ang = joint_angles(x)
    ang_stats = np.concatenate([ang.mean(axis=0), ang.std(axis=0)])
    sym = symmetry_features(x)
    return np.concatenate([stats, dyn, ang_stats, sym])


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    demo = rng.normal(size=(64, 17, 3))
    print("sequence_features dim:", sequence_features(demo).shape)
    print("joint_angles range:", joint_angles(demo).min(), joint_angles(demo).max())
    print("symmetry dim:", symmetry_features(demo).shape)
