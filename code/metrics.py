"""评价指标：骨架动作质量评估（AQA）回归/分档主用指标。

设计原则（写入论文 Method / Evaluation protocol）：
- 主指标用 Spearman 秩相关：评分是序数/分档（completion score），且跨数据集量纲不同，
  秩相关对单调变换不敏感，比 MAE 更适合跨数据集比较。
- 辅助指标：MAE / RMSE / R2（仅在同一数据集内、同一量纲下报告）。
- 分档任务：macro-F1、二次加权 kappa（QWK）。
- 所有指标给出 bootstrap 95% 置信区间。
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, spearmanr

__all__ = [
    "spearman", "mae", "rmse", "r2", "auroc",
    "macro_f1", "qwk", "bootstrap_ci",
]


def _as_1d(a):
    return np.asarray(a, dtype=float).ravel()


def spearman(y_true, y_pred) -> float:
    """Spearman 秩相关。全常数输入时返回 nan。"""
    yt, yp = _as_1d(y_true), _as_1d(y_pred)
    if len(yt) < 3 or np.ptp(yt) == 0 or np.ptp(yp) == 0:
        return float("nan")
    return float(spearmanr(yt, yp).statistic)


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(_as_1d(y_true) - _as_1d(y_pred))))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((_as_1d(y_true) - _as_1d(y_pred)) ** 2)))


def r2(y_true, y_pred) -> float:
    yt, yp = _as_1d(y_true), _as_1d(y_pred)
    ss_res = np.sum((yt - yp) ** 2)
    ss_tot = np.sum((yt - yt.mean()) ** 2)
    if ss_tot == 0:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def auroc(y_true_bin, y_score) -> float:
    """AUROC（秩和公式，不依赖 sklearn）：y_true_bin 取 0/1，y_score 为连续分。

    跨库比较主指标：把两库分数各自二值化后（如 poor=1 / 其余=0），只看模型能否把
    正类排在负类前面。并列值取平均秩。只有一个类别时返回 nan。
    """
    yt = _as_1d(y_true_bin)
    sc = _as_1d(y_score)
    pos = yt == 1
    neg = yt == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if pos.sum() + neg.sum() != len(yt):
        raise ValueError("y_true_bin must contain only 0/1")
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(sc)
    return float((r[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def macro_f1(y_true, y_pred, labels=None) -> float:
    """多分类 macro-F1（不依赖 sklearn）。"""
    yt, yp = np.asarray(y_true).ravel().astype(int), np.asarray(y_pred).ravel().astype(int)
    if labels is None:
        labels = np.unique(yt)
    f1s = []
    for c in labels:
        tp = np.sum((yt == c) & (yp == c))
        fp = np.sum((yt != c) & (yp == c))
        fn = np.sum((yt == c) & (yp != c))
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(f1s))


def qwk(y_true, y_pred, n_classes: int) -> float:
    """二次加权 kappa（有序分档）。"""
    yt = np.asarray(y_true).ravel().astype(int)
    yp = np.asarray(y_pred).ravel().astype(int)
    O = np.zeros((n_classes, n_classes))
    for a, b in zip(yt, yp):
        O[a, b] += 1
    O /= O.sum()
    hist_t = O.sum(axis=1)
    hist_p = O.sum(axis=0)
    E = np.outer(hist_t, hist_p)
    idx = np.arange(n_classes)
    W = (idx[:, None] - idx[None, :]) ** 2 / (n_classes - 1) ** 2
    denom = np.sum(W * E)
    if denom == 0:
        return float("nan")
    return float(1.0 - np.sum(W * O) / denom)


def bootstrap_ci(y_true, y_pred, metric_fn, n_boot: int = 2000,
                 alpha: float = 0.05, seed: int = 0):
    """对（y_true, y_pred）成对重采样，返回 (点估计, 下界, 上界)。"""
    yt, yp = _as_1d(y_true), _as_1d(y_pred)
    rng = np.random.default_rng(seed)
    n = len(yt)
    point = float(metric_fn(yt, yp))
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[i] = metric_fn(yt[idx], yp[idx])
    lo, hi = np.nanpercentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    a = rng.normal(size=200)
    b = a + rng.normal(scale=0.5, size=200)
    print("spearman", round(spearman(a, b), 4))
    print("mae", round(mae(a, b), 4), "rmse", round(rmse(a, b), 4), "r2", round(r2(a, b), 4))
    print("bootstrap CI of spearman:", bootstrap_ci(a, b, spearman, seed=1))
    yb = (a > 0).astype(int)
    print("auroc(a>0 vs b):", round(auroc(yb, b), 4))
