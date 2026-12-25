"""数据划分：一律按受试者/场次分组，禁止按帧随机划分。

- group_kfold：把受试者（或场次）分成 k 折，每折同一个人/场次只出现在一侧。
- leave_one_subject_out：留一受试者（小样本常用，但 k 折更省算力，二选一）。
- 划分只依赖 groups 数组和随机种子，可复现；调用方需固定 seed 并写进论文。
"""
from __future__ import annotations

from typing import Iterator, List, Tuple

import numpy as np

__all__ = ["group_kfold", "leave_one_subject_out", "assert_disjoint"]


def group_kfold(groups, n_splits: int = 5, seed: int = 0
                ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """按组（受试者/场次）做 k 折划分，产出 (train_idx, test_idx)。

    groups: 长度 N 的数组，元素为受试者 ID 或场次 ID。
    同一组的所有样本必然落在同一折里。
    """
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    if n_splits > len(uniq):
        raise ValueError(f"n_splits={n_splits} > 组数 {len(uniq)}")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    folds = np.array_split(perm, n_splits)
    idx = np.arange(len(groups))
    for f in folds:
        test_mask = np.isin(groups, f)
        yield idx[~test_mask], idx[test_mask]


def leave_one_subject_out(groups) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    groups = np.asarray(groups)
    idx = np.arange(len(groups))
    for g in np.unique(groups):
        mask = groups == g
        yield idx[~mask], idx[mask]


def assert_disjoint(groups, train_idx, test_idx) -> None:
    """自检：训练/测试的受试者集合不相交。"""
    g = np.asarray(groups)
    inter = np.intersect1d(np.unique(g[train_idx]), np.unique(g[test_idx]))
    if len(inter):
        raise AssertionError(f"受试者泄漏：{list(inter)}")


if __name__ == "__main__":
    # 小自检：20 个人 × 每人 5 条样本，5 折
    groups = np.repeat(np.array([f"S{i:02d}" for i in range(20)]), 5)
    fold_sizes = []
    for tr, te in group_kfold(groups, 5, seed=0):
        assert_disjoint(groups, tr, te)
        fold_sizes.append((len(tr), len(te)))
    print("fold (train, test) sizes:", fold_sizes)
