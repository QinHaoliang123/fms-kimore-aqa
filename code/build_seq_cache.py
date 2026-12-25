"""构建统一序列缓存（(N, T=64, V=17, C=3) float32，已归一化）+ 对齐受试者元数据。

输出：
  cache/fms_seq_v1.npy         (3624, 64, 17, 3)  float32  —— 与 cache/fms_features_v1.npz 行对齐
  cache/fms_seq_meta.npz       subject/move/episode/family/view/ok + sex + age
  cache/kimore_seq_v1.npy      (386, 64, 17, 3)   float32  —— 与 cache/kimore_features_v1.npz 行对齐
  cache/kimore_seq_meta.npz    上述字段 + cohort/subgroup/exercise + sex + age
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


def _one_fms(path: str):
    from fms_dataset import prepare_sample
    try:
        return prepare_sample(path), ""
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"


def _one_kim(path: str):
    from kimore_dataset import prepare_sample
    try:
        return prepare_sample(path), ""
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"


def build_fms():
    from fms_dataset import build_index

    # 对齐到特征缓存的行顺序（特征缓存由 build_index 的 samples 顺序生成）
    feat = np.load(CACHE / "fms_features_v1.npz", allow_pickle=True)
    episodes, samples = build_index()
    assert len(samples) == len(feat["ok"])
    for k in ("subject", "move", "episode", "view"):
        assert list(feat[k]) == [s[k] for s in samples], f"order mismatch {k}"
    N = len(samples)
    X = np.zeros((N, 64, 17, 3), dtype=np.float32)
    t0 = time.time()
    paths = [s["path"] for s in samples]
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, (seq, err) in enumerate(ex.map(_one_fms, paths, chunksize=16)):
            if seq is not None:
                X[i] = seq
    sex = np.array([s.get("sex") or "" for s in samples])
    age = np.array([s.get("age") if s.get("age") is not None else np.nan for s in samples], dtype=np.float32)
    np.save(CACHE / "fms_seq_v1.npy", X)
    np.savez(CACHE / "fms_seq_meta.npz", ok=feat["ok"], sex=sex, age=age,
             subject=feat["subject"], move=feat["move"], episode=feat["episode"],
             family=feat["family"], view=feat["view"])
    print(f"fms seq {X.shape} {X.nbytes/1e6:.1f} MB, {time.time()-t0:.1f}s; sex {sorted(set(sex.tolist()))}")


def build_kimore():
    from kimore_dataset import build_index

    feat = np.load(CACHE / "kimore_features_v1.npz", allow_pickle=True)
    episodes, _, _ = build_index()
    key = lambda d: list(zip(d["subject"], d["exercise"], d["episode"]))
    ek = key({"subject": [e["subject"] for e in episodes], "exercise": [e["exercise"] for e in episodes],
              "episode": [e["episode"] for e in episodes]})
    fk = key(feat)
    assert ek == fk, "order mismatch"
    N = len(episodes)
    X = np.zeros((N, 64, 17, 3), dtype=np.float32)
    t0 = time.time()
    paths = [e["path"] for e in episodes]
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, (seq, err) in enumerate(ex.map(_one_kim, paths, chunksize=8)):
            if seq is not None:
                X[i] = seq
    sex = np.array([str(e.get("sex") or "") for e in episodes])
    age = np.array([e.get("age") if e.get("age") is not None else np.nan for e in episodes], dtype=np.float32)
    np.save(CACHE / "kimore_seq_v1.npy", X)
    np.savez(CACHE / "kimore_seq_meta.npz", ok=feat["ok"], sex=sex, age=age,
             cohort=feat["cohort"], subgroup=feat["subgroup"], exercise=feat["exercise"])
    print(f"kimore seq {X.shape} {X.nbytes/1e6:.1f} MB, {time.time()-t0:.1f}s; sex {sorted(set(sex.tolist()))}")


if __name__ == "__main__":
    build_fms()
    build_kimore()
