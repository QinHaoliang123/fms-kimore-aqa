"""构建 KIMORE 原生 25 关节缓存：cache/kimore25_seq_v1.npy 与 cache/kimore25_features_v1.npz。

与主缓存 cache/kimore_features_v1.npz 行对齐（同一 build_index 顺序、同一 ok 掩码）。
不做 KIMORE_TO_17 重映射（因此没有 5 个面部槽的 Head 复制），25 关节全部保留。

用法：KIMORE_ROOT=F:/.../Kimore python code/build_kimore25_cache.py
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache"


def _one(args):
    idx, path = args
    from kimore_dataset import load_sequence, resample_sequence
    from features25 import normalize25, sequence_features25
    try:
        seq, _, _ = load_sequence(path)          # (T, 25, 3)
        seq = resample_sequence(seq, 64)         # (64, 25, 3)
        seq = normalize25(seq).astype(np.float32)
        f = sequence_features25(seq).astype(np.float32)
        return idx, seq, f, ""
    except Exception as e:  # noqa: BLE001
        return idx, None, None, f"{type(e).__name__}: {e}"


def main():
    from kimore_dataset import build_index
    from features25 import sequence_features25  # noqa: F401

    feat17 = np.load(CACHE / "kimore_features_v1.npz", allow_pickle=True)
    episodes, _, _ = build_index()
    assert len(episodes) == len(feat17["label"]), (len(episodes), len(feat17["label"]))
    N = len(episodes)
    Xseq = np.zeros((N, 64, 25, 3), dtype=np.float32)
    Xf = np.full((N, 256), np.nan, dtype=np.float32)
    t0 = time.time()
    errs = []
    items = [(i, e["path"]) for i, e in enumerate(episodes)]
    with ProcessPoolExecutor(max_workers=8) as ex:
        for idx, seq, f, err in ex.map(_one, items, chunksize=8):
            if seq is None:
                errs.append(f"{episodes[idx]['path']}: {err}")
            else:
                Xseq[idx] = seq
                Xf[idx] = f
    ok = ~np.isnan(Xf).any(axis=1)
    assert ok.sum() == int(feat17["ok"].sum()), (ok.sum(), int(feat17["ok"].sum()))
    # 行对齐核验：同一 ok 掩码、同一标签
    assert np.array_equal(ok, feat17["ok"])
    assert np.allclose(feat17["label"][ok], np.array([episodes[i]["label"] for i in range(N)])[ok])
    np.save(CACHE / "kimore25_seq_v1.npy", Xseq)
    np.savez_compressed(
        CACHE / "kimore25_features_v1.npz", X=Xf, ok=ok,
        subject=feat17["subject"], cohort=feat17["cohort"], subgroup=feat17["subgroup"],
        exercise=feat17["exercise"], episode=feat17["episode"], label=feat17["label"],
        poor=feat17["poor"], high=feat17["high"],
    )
    print(f"done {ok.sum()}/{N} ok, {time.time()-t0:.1f}s, errs={len(errs)}")
    for e in errs[:5]:
        print("  FAIL:", e)


if __name__ == "__main__":
    main()
