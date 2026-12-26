"""构建 FMS 原生 32 关节 -> 25 关节（Kinect v2 布局）缓存，用于 25 关节迁移格。

FMS 原始 JSON 每帧 32 个 Azure Kinect 关节（毫米，相机坐标）。按名称对齐到
KIMORE 的 Kinect v2 25 关节布局（joint_map.KIMORE_JOINT_NAMES_25 顺序）：

  0 SpineBase   <- Pelvis (0)
  1 SpineMid    <- Spine navel (1)
  2 Neck        <- Neck (3)
  3 Head        <- Head (26)
  4 ShoulderLeft   <- Left shoulder (5)      8 ShoulderRight <- Right shoulder (12)
  5 ElbowLeft      <- 6                      9 ElbowRight    <- 13
  6 WristLeft      <- 7                     10 WristRight    <- 14
  7 HandLeft       <- 8                     11 HandRight     <- 15
 12 HipLeft     <- 18                     16 HipRight     <- 22
 13 KneeLeft    <- 19                     17 KneeRight    <- 23
 14 AnkleLeft   <- 20                     18 AnkleRight   <- 24
 15 FootLeft    <- 21                     19 FootRight    <- 25
 20 SpineShoulder <- Spine chest (2)       (最接近的躯干上端关节)
 21 HandTipLeft <- 9    22 ThumbLeft <- 10
 23 HandTipRight <- 16  24 ThumbRight <- 17

输出 cache/fms25_features_v1.npz（3624 x 256，行与 fms_features_v1.npz 完全对齐）。
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache"

# KIMORE Kinect v2 25 关节顺序 -> FMS Azure Kinect 32 关节索引
FMS_TO_25_IDX = [
    0,   # SpineBase      <- Pelvis
    1,   # SpineMid       <- Spine navel
    3,   # Neck           <- Neck
    26,  # Head           <- Head
    5,   # ShoulderLeft   <- Left shoulder
    6,   # ElbowLeft      <- Left elbow
    7,   # WristLeft      <- Left wrist
    8,   # HandLeft       <- Left hand
    12,  # ShoulderRight  <- Right shoulder
    13,  # ElbowRight     <- Right elbow
    14,  # WristRight     <- Right wrist
    15,  # HandRight      <- Right hand
    18,  # HipLeft        <- Left hip
    19,  # KneeLeft       <- Left knee
    20,  # AnkleLeft      <- Left ankle
    21,  # FootLeft       <- Left foot
    22,  # HipRight       <- Right hip
    23,  # KneeRight      <- Right knee
    24,  # AnkleRight     <- Right ankle
    25,  # FootRight      <- Right foot
    2,   # SpineShoulder  <- Spine chest
    9,   # HandTipLeft    <- Left hand tip
    10,  # ThumbLeft      <- Left thumb
    16,  # HandTipRight   <- Right hand tip
    17,  # ThumbRight     <- Right thumb
]
assert sorted(FMS_TO_25_IDX) == sorted(set(FMS_TO_25_IDX)) and len(FMS_TO_25_IDX) == 25


def _one(path: str):
    from fms_dataset import load_sequence, resample_sequence
    from features25 import normalize25, sequence_features25
    try:
        seq32, _, _ = load_sequence(path)             # (T, 32, 3)
        seq25 = seq32[:, FMS_TO_25_IDX, :]             # (T, 25, 3)
        s = resample_sequence(seq25, 64)               # (64, 25, 3)
        s = normalize25(s).astype(np.float32)
        f = sequence_features25(s).astype(np.float32)  # (256,)
        return f, ""
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"


def main():
    from fms_dataset import build_index

    feat = np.load(CACHE / "fms_features_v1.npz", allow_pickle=True)
    episodes, samples = build_index()
    assert len(samples) == len(feat["ok"])
    for k in ("subject", "move", "episode", "view"):
        assert list(feat[k]) == [s[k] for s in samples], f"order mismatch {k}"
    N = len(samples)
    X = np.full((N, 256), np.nan, dtype=np.float32)
    errs = []
    t0 = time.time()
    paths = [s["path"] for s in samples]
    with ProcessPoolExecutor(max_workers=7) as ex:
        for i, (f, err) in enumerate(ex.map(_one, paths, chunksize=16)):
            if f is not None:
                X[i] = f
            else:
                errs.append(f"{paths[i]}: {err}")
    ok = ~np.isnan(X).any(axis=1)
    print(f"fms25: N={N} ok={int(ok.sum())} errs={len(errs)} {time.time()-t0:.1f}s")
    assert np.array_equal(ok, feat["ok"]), (int(ok.sum()), int(feat["ok"].sum()))
    np.savez_compressed(CACHE / "fms25_features_v1.npz", X=X[:, :], **{
        k: feat[k] for k in ("ok", "subject", "move", "episode", "family", "view", "label", "poor", "high")})
    print("saved cache/fms25_features_v1.npz", X.shape)


if __name__ == "__main__":
    main()
