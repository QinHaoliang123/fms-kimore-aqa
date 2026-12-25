"""Joint remapping onto the common 17-joint layout used by the baselines.

Route as of 2026-12-25: FMS (Functional Movement Screen, Sci. Data 2022, BSU) as
source domain, KIMORE (IEEE TNSRE 2019) as target domain. The 17-joint layout is
kept unchanged so `features.py`, `models_torch.py`, `models_sota.py` and the
`(T, 17, 3)` input contract stay valid.

Filled tables (verified against the distributed files):
  * FMS_TO_17 — Azure Kinect 32-joint order, copied verbatim from the FMS paper
    Table 4 "Joints index and joints names" (Sci. Data 9:103, 2022) and checked
    against the released JSON files (32 joints, joint_positions in mm).
  * KIMORE_TO_17 — Kinect v2 25-joint order (documented below). KIMORE ships raw
    numeric CSVs (100 values/frame = 25 joints x [x, y, z, tracking state]), so
    the order was verified empirically on the released files rather than assumed:
      - left-side joints have smaller x than their right counterparts (250/250
        pairs over 25 random files),
      - index 3 (Head) is the highest joint and index 15/19 (feet) the lowest,
      - index 0 lies at pelvis height and indices 1/2/20 on the spine.
    KIMORE's sensor (Kinect v2, 25 joints) has **no facial landmarks**: nose,
    eyes and ears do not exist in its skeleton. The five facial slots of the
    17-joint layout are therefore filled with the Head joint (index 3) so that
    the (T, 17, 3) input contract is identical across the two datasets. This is
    an explicit, documented imputation (`KIMORE_FACE_IMPUTED`), not a measured
    joint: the five channels carry zero independent information for KIMORE.
    A limb-only (12-joint) sensitivity restricted to the shared measured joints
    is planned in the ablations.
  * Legacy placeholders for the abandoned 3D-Yoga / M3GYM route are kept empty so
    they cannot be mistaken for usable tables.

Target layout (order = channel order of the model input):
    0 nose, 1 left_eye, 2 right_eye, 3 left_ear, 4 right_ear,
    5 left_shoulder, 6 right_shoulder, 7 left_elbow, 8 right_elbow,
    9 left_wrist, 10 right_wrist, 11 left_hip, 12 right_hip,
    13 left_knee, 14 right_knee, 15 left_ankle, 16 right_ankle
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable

TARGET_17 = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

# --------------------------------------------------------------------------- #
# FMS — Azure Kinect DK body-tracking joint order (32 joints), exactly as
# printed in FMS paper Table 4 (joint index -> joint name).
# --------------------------------------------------------------------------- #
FMS_JOINT_NAMES_32 = [
    "Pelvis", "Spine navel", "Spine chest", "Neck",
    "Left clavicle", "Left shoulder", "Left elbow", "Left wrist",
    "Left hand", "Left hand tip", "Left thumb",
    "Right clavicle", "Right shoulder", "Right elbow", "Right wrist",
    "Right hand", "Right hand tip", "Right thumb",
    "Left hip", "Left knee", "Left ankle", "Left foot",
    "Right hip", "Right knee", "Right ankle", "Right foot",
    "Head", "Nose", "Left eye", "Left ear", "Right eye", "Right ear",
]

# target name -> index in the 32-joint Azure Kinect layout (FMS paper Table 4)
FMS_TO_17: dict[str, int] = {
    "nose": 27,
    "left_eye": 28,
    "right_eye": 30,
    "left_ear": 29,
    "right_ear": 31,
    "left_shoulder": 5,
    "right_shoulder": 12,
    "left_elbow": 6,
    "right_elbow": 13,
    "left_wrist": 7,
    "right_wrist": 14,
    "left_hip": 18,
    "right_hip": 22,
    "left_knee": 19,
    "right_knee": 23,
    "left_ankle": 20,
    "right_ankle": 24,
}

# --------------------------------------------------------------------------- #
# KIMORE — Kinect v2 25-joint order (Body::Joint enumeration of Kinect SDK 2.0),
# verified on the released CSV files (see module docstring).
# --------------------------------------------------------------------------- #
KIMORE_JOINT_NAMES_25 = [
    "SpineBase", "SpineMid", "Neck", "Head",
    "ShoulderLeft", "ElbowLeft", "WristLeft", "HandLeft",
    "ShoulderRight", "ElbowRight", "WristRight", "HandRight",
    "HipLeft", "KneeLeft", "AnkleLeft", "FootLeft",
    "HipRight", "KneeRight", "AnkleRight", "FootRight",
    "SpineShoulder", "HandTipLeft", "ThumbLeft", "HandTipRight", "ThumbRight",
]

KIMORE_HEAD_IDX = 3

# Kinect v2 has no facial joints: the five facial slots are imputed from Head.
KIMORE_FACE_IMPUTED: tuple[str, ...] = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
)

KIMORE_TO_17: dict[str, int] = {
    "nose": KIMORE_HEAD_IDX,
    "left_eye": KIMORE_HEAD_IDX,
    "right_eye": KIMORE_HEAD_IDX,
    "left_ear": KIMORE_HEAD_IDX,
    "right_ear": KIMORE_HEAD_IDX,
    "left_shoulder": 4,
    "right_shoulder": 8,
    "left_elbow": 5,
    "right_elbow": 9,
    "left_wrist": 6,
    "right_wrist": 10,
    "left_hip": 12,
    "right_hip": 16,
    "left_knee": 13,
    "right_knee": 17,
    "left_ankle": 14,
    "right_ankle": 18,
}

# --- abandoned 3D-Yoga / M3GYM route (kept empty on purpose) -----------------
YOGA_TO_17: dict[str, int] = {}
M3GYM_TO_17: dict[str, int] = {}


def validate_mapping(mapping: dict[str, int], n_native: int,
                     allow_duplicates_from: Iterable[str] = ()) -> None:
    """Fail loudly if a mapping cannot be used as an index table.

    `allow_duplicates_from` lists target names that are *imputed* (allowed to
    share a source index with each other); all other target names must be
    injective and every source index must be in range.
    """
    missing = [name for name in TARGET_17 if name not in mapping]
    if missing:
        raise ValueError(f"mapping is incomplete, missing: {missing}")
    idx = list(mapping.values())
    if min(idx) < 0 or max(idx) >= n_native:
        raise ValueError(f"source index out of range for n_native={n_native}")
    allowed = set(allow_duplicates_from)
    groups: dict[int, list[str]] = defaultdict(list)
    for name in TARGET_17:
        groups[mapping[name]].append(name)
    for src, names in groups.items():
        if len(names) > 1 and not set(names) <= allowed:
            raise ValueError(f"mapping is not injective at source index {src}: {names}")


def remap(skeleton, mapping: dict[str, int], allow_duplicates_from: Iterable[str] = ()):
    """skeleton: array-like (T, V_native, C) -> (T, 17, C) in TARGET_17 order."""
    import numpy as np

    x = np.asarray(skeleton)
    validate_mapping(mapping, x.shape[1], allow_duplicates_from)
    order = [mapping[name] for name in TARGET_17]
    return x[:, order, :]


if __name__ == "__main__":
    print("target joints:", len(TARGET_17))
    for name, table, n_native, imputed in (
        ("FMS (Azure Kinect 32)", FMS_TO_17, 32, ()),
        ("KIMORE (Kinect v2 25)", KIMORE_TO_17, 25, KIMORE_FACE_IMPUTED),
        ("3D-Yoga (abandoned)", YOGA_TO_17, 25, ()),
        ("M3GYM (abandoned)", M3GYM_TO_17, None, ()),
    ):
        if not table:
            print(f"{name}: TODO (waiting for files)")
            continue
        validate_mapping(table, n_native, imputed)
        print(f"{name}: filled and validated -> {[table[n] for n in TARGET_17]}")
        if imputed:
            print(f"   imputed joints (from Head, source idx {KIMORE_HEAD_IDX}): {list(imputed)}")
