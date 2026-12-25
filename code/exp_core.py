"""正式实验公共模块：数据集加载、指标、嵌套调参、OOF 工具。

数据集字典（load_dataset(key)）字段：
  name, X (n,d float32), y (native scale), y01 (0–1), poor/high (0/1), g (subject),
  meta: dict of per-sample arrays (view/move/family/exercise/cohort/subgroup/sex/age), scale, item

约定：
  * 所有模型在 [0,1] 归一分上训练（FMS label/3；KIMORE TS/50），指标换回原尺度计算；
  * FMS 的 item = move (m01–m15)；KIMORE 的 item = exercise (Es1–Es5)；
  * QWK 在“四舍五入到整数”的类别上算（FMS 0–3 → 4 类；KIMORE 0–50 → 51 类）；
  * AUROC 的正类为 poor（分数越低越 poor，因此 AUROC(poor) 用 -pred）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"


# --------------------------------------------------------------------------- #
# 数据加载
# --------------------------------------------------------------------------- #
def _fms_meta():
    return np.load(CACHE / "fms_seq_meta.npz", allow_pickle=True)


def load_dataset(key: str) -> dict:
    from metrics import auroc, mae, r2, rmse, spearman

    if key.startswith("fms"):
        feat = np.load(CACHE / "fms_features_v1.npz", allow_pickle=True)
        meta_seq = _fms_meta()
        view = "front" if "front" in key else "side"
        mask = feat["ok"] & (feat["view"] == view)
        if key.endswith("12"):
            d12 = np.load(CACHE / "fms_features_limb12_v1.npz", allow_pickle=True)
            X = d12["X"][mask]
        else:
            X = feat["X"][mask]
        y = feat["label"][mask].astype(float)
        scale, item = 3.0, feat["move"][mask]
        meta = {
            "view": feat["view"][mask], "move": feat["move"][mask],
            "family": feat["family"][mask], "episode": feat["episode"][mask],
            "sex": meta_seq["sex"][mask], "age": meta_seq["age"][mask],
            "cohort": np.array(["FMS"] * int(mask.sum())),
            "subgroup": np.array(["Healthy"] * int(mask.sum())),
        }
        name = f"FMS-{view}" + ("-12j" if key.endswith("12") else "")
        return dict(name=name, key=key, X=X.astype(np.float32), y=y, y01=y / scale,
                    poor=feat["poor"][mask].astype(int), high=feat["high"][mask].astype(int),
                    g=feat["subject"][mask], item=item, scale=scale, meta=meta)

    if key.startswith("kimore"):
        feat = np.load(CACHE / "kimore_features_v1.npz", allow_pickle=True)
        meta_seq = np.load(CACHE / "kimore_seq_meta.npz", allow_pickle=True)
        mask = feat["ok"]
        if key.endswith("12"):
            d12 = np.load(CACHE / "kimore_features_limb12_v1.npz", allow_pickle=True)
            X = d12["X"][mask]
        else:
            X = feat["X"][mask]
        y = feat["label"][mask].astype(float)
        scale = 50.0
        meta = {
            "cohort": feat["cohort"][mask], "subgroup": feat["subgroup"][mask],
            "exercise": feat["exercise"][mask], "episode": feat["episode"][mask],
            "sex": meta_seq["sex"][mask], "age": meta_seq["age"][mask],
            "view": np.array(["single"] * int(mask.sum())),
            "family": feat["exercise"][mask], "move": feat["exercise"][mask],
        }
        name = "KIMORE" + ("-12j" if key.endswith("12") else "")
        return dict(name=name, key=key, X=X.astype(np.float32), y=y, y01=y / scale,
                    poor=feat["poor"][mask].astype(int), high=feat["high"][mask].astype(int),
                    g=feat["subject"][mask], item=feat["exercise"][mask], scale=scale, meta=meta)
    raise KeyError(key)


# --------------------------------------------------------------------------- #
# 指标
# --------------------------------------------------------------------------- #
def qwk_round(y_native, pred_native, lo: int, hi: int, n_classes: int) -> float:
    """四舍五入到整数档位后的二次加权 kappa。"""
    from metrics import qwk
    yt = np.clip(np.rint(np.asarray(y_native, float)), lo, hi).astype(int) - lo
    yp = np.clip(np.rint(np.asarray(pred_native, float)), lo, hi).astype(int) - lo
    return qwk(yt, yp, n_classes)


def metric_bundle(ds: dict, pred01: np.ndarray) -> dict:
    """pred01 为 [0,1] 归一尺度预测；返回原尺度指标。"""
    from metrics import auroc, mae, r2, rmse, spearman

    pred = np.asarray(pred01, float) * ds["scale"]
    y = ds["y"]
    out = {
        "rho": spearman(y, pred),
        "mae": mae(y, pred),
        "rmse": rmse(y, pred),
        "r2": r2(y, pred),
        "auc_poor": auroc(ds["poor"], -pred),
        "auc_high": auroc(ds["high"], pred),   # 高质量尾部：分数越高越可能 high
    }
    if ds["name"].startswith("FMS"):
        out["qwk"] = qwk_round(y, pred, 0, 3, 4)
    else:
        out["qwk"] = qwk_round(y, pred, 0, 50, 51)
    return out


# --------------------------------------------------------------------------- #
# 划分与嵌套调参
# --------------------------------------------------------------------------- #
def inner_splits(g_tr, n_splits: int = 3, seed: int = 0):
    """对训练子集做受试者分组的内层 K 折；返回相对训练子集位置索引的 (tr, va) 列表。"""
    from splits import assert_disjoint, group_kfold

    g_tr = np.asarray(g_tr)
    idx = np.arange(len(g_tr))
    out = []
    for itr, iva in group_kfold(g_tr, n_splits, seed=seed):
        assert_disjoint(g_tr, itr, iva)
        out.append((idx[itr], idx[iva]))
    return out


RIDGE_GRID = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]


def _inner_rho(y_va, pred_va) -> float:
    from metrics import spearman
    r = spearman(y_va, pred_va)
    return -1.0 if not np.isfinite(r) else float(r)


def fit_ridge_tuned(Xtr, ytr, gtr, seed: int = 0, grid=RIDGE_GRID, n_splits: int = 3):
    """嵌套调参 Ridge：内层分组 CV 按 Spearman ρ 选 α，返回 (α, model, 内层记录)。"""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    splits = inner_splits(gtr, n_splits, seed=seed)
    scores = {}
    for a in grid:
        rs = []
        for itr, iva in splits:
            m = make_pipeline(StandardScaler(), Ridge(alpha=a))
            m.fit(Xtr[itr], ytr[itr])
            rs.append(_inner_rho(ytr[iva], m.predict(Xtr[iva])))
        scores[a] = float(np.mean(rs))
    best = max(grid, key=lambda a: (scores[a], -a))
    model = make_pipeline(StandardScaler(), Ridge(alpha=best)).fit(Xtr, ytr)
    return best, model, scores


HGB_GRID = {
    "learning_rate": [0.03, 0.06, 0.1],
    "max_iter": [100, 200, 400],
    "max_leaf_nodes": [15, 31],
    "min_samples_leaf": [10, 20],
    "l2_regularization": [0.0, 1.0],
}


def fit_histgb_tuned(Xtr, ytr, gtr, seed: int = 0, n_trials: int = 12, n_splits: int = 3):
    """嵌套调参 HistGBR：每次外层折固定 n_trials 组随机配置，内层分组 CV 选 ρ 最高者。"""
    from sklearn.ensemble import HistGradientBoostingRegressor

    rng = np.random.default_rng(seed)
    trials = []
    for _ in range(n_trials):
        trials.append({k: v[int(rng.integers(len(v)))] for k, v in HGB_GRID.items()})
    splits = inner_splits(gtr, n_splits, seed=seed)
    best_cfg, best_s = None, -np.inf
    recs = []
    for cfg in trials:
        rs = []
        for itr, iva in splits:
            m = HistGradientBoostingRegressor(random_state=seed, **cfg)
            m.fit(Xtr[itr], ytr[itr])
            rs.append(_inner_rho(ytr[iva], m.predict(Xtr[iva])))
        s = float(np.mean(rs))
        recs.append({"cfg": cfg, "inner_rho": s})
        if s > best_s:
            best_s, best_cfg = s, cfg
    model = HistGradientBoostingRegressor(random_state=seed, **best_cfg).fit(Xtr, ytr)
    return best_cfg, model, recs


def predict_trivial(ds: dict, tr, te, kind: str) -> np.ndarray:
    """mean / item-only：训练折均值或按 item 的训练折均值（未见 item 回退全局均值）。"""
    y = ds["y01"]
    if kind == "mean":
        return np.full(len(te), float(y[tr].mean()))
    assert kind == "item"
    gmean = float(y[tr].mean())
    item = ds["item"]
    pool = {}
    for it in np.unique(item[tr]):
        pool[it] = float(y[tr][item[tr] == it].mean())
    return np.array([pool.get(it, gmean) for it in item[te]], dtype=float)


# --------------------------------------------------------------------------- #
# 结果汇总
# --------------------------------------------------------------------------- #
def save_json(path: Path, obj) -> None:
    import json
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def mean_sd(vals) -> tuple[float, float]:
    a = np.asarray(vals, float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def rankavg_score(preds: np.ndarray) -> np.ndarray:
    """(S, n) 预测 → 跨 seed 秩平均分数（[0,1]，越高=质量越好）。"""
    from scipy.stats import rankdata
    preds = np.asarray(preds, float)
    return np.mean([rankdata(p) for p in preds], axis=0) / preds.shape[1]


def bootstrap_ci_subject(y_true, score, g, metric_fn, n_boot: int = 2000, seed: int = 0):
    """受试者级（cluster）bootstrap：有放回抽受试者，带走其全部录制文件。

    metric_fn(子集索引) -> float；返回 (点估计, lo, hi)。
    """
    y_true = np.asarray(y_true)
    score = np.asarray(score)
    g = np.asarray(g)
    subs = np.unique(g)
    idx_of = {s: np.where(g == s)[0] for s in subs}
    point = float(metric_fn(np.arange(len(y_true))))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(subs, size=len(subs), replace=True)
        idx = np.concatenate([idx_of[s] for s in pick])
        v = float(metric_fn(idx))
        if np.isfinite(v):
            boots.append(v)
    boots = np.asarray(boots)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)

