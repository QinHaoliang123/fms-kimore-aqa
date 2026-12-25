"""FMS 12 关节（只用 12 个实测肢体关节）敏感性特征缓存。

从 cache/fms_seq_v1.npy 计算 features.limb12_features（139 维），存 cache/fms_features_limb12_v1.npz，
行顺序与 cache/fms_features_v1.npz 完全一致（供 Table 5 的 Joint layout 行使用）。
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


def _one(seq):
    from features import limb12_features
    return limb12_features(seq).astype(np.float32)


def main():
    seq = np.load(CACHE / "fms_seq_v1.npy")
    N = len(seq)
    out = np.empty((N, 139), dtype=np.float32)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, f in enumerate(ex.map(_one, seq, chunksize=64)):
            out[i] = f
    np.savez_compressed(CACHE / "fms_features_limb12_v1.npz", X=out)
    print(f"fms limb12 features {out.shape}, finite={np.isfinite(out).all()}, {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
