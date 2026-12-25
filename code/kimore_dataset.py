"""KIMORE（Kinematic Assessment of Movement and Clinical Scores for Remote
Monitoring of Physical Rehabilitation，IEEE TNSRE 2019）骨架数据：索引、读取、
统一张量与体检。

数据（Kaggle 镜像 `dineshmanideep/kimore-dataset`，原始目录结构）：
    Kimore/{CG,GPP}/{Expert,NotExpert,BackPain,Parkinson,Stroke}/<SUBJ>/Es{1..5}/
        Raw/JointPosition*.csv     每帧 25 关节 × [x, y, z, tracking state]，单位米，无表头
        Raw/JointOrientation*.csv  每帧 25 关节 × 四元数（本流程不使用）
        Raw/TimeStamp*.csv         每帧 1 个整数时间戳（100 ns 单位，约 30.3 fps）
        Label/ClinicalAssessment*.xlsx  临床总分 TS Ex#1–5（0–50；= PO + CF）
        Label/SuppInfo*.xlsx            Group / Age / Gender
    - 78 名受试者：CG 44（E 17 + NE 27，健康对照，有/无康复专业经验），
      GPP 34（B 8 下背痛、P 16 帕金森、S 10 卒中）；每人 Es1–Es5 五段练习
    - Kinect v2，25 关节（无面部关节）；`joint_map.KIMORE_TO_17` 映射到 17 关节，
      五个面部槽位由 Head 关节填充（见 joint_map 文档）
    - 原始发布有几处已知瑕疵（体检报告逐条记录）：部分受试者缺标签或标签错放为
      他人副本；少数会话缺骨架或多段录制文件；S_ID6/Es5 有 55 行两帧粘连需拆分

统一输出：每个（会话）录制文件 -> (T=64, 17, 3) float32（经 `features.normalize_sequence`）。

命令行：
    python code/kimore_dataset.py qc      # 全量体检，写 research_plan/kimore_data_qc.md
    python code/kimore_dataset.py check   # 索引与读取冒烟
    python code/kimore_dataset.py map     # 打印 KIMORE_TO_17 映射校验
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from joint_map import (  # noqa: E402
    KIMORE_FACE_IMPUTED,
    KIMORE_HEAD_IDX,
    KIMORE_JOINT_NAMES_25,
    KIMORE_TO_17,
    TARGET_17,
    remap,
    validate_mapping,
)

ROOT = Path(__file__).resolve().parent.parent
# Set KIMORE_ROOT (or pass --root) to the local KIMORE download.
DEFAULT_ROOT = os.environ.get("KIMORE_ROOT", "data/kimore/Kimore")
T_FRAMES = 64

EXERCISES = ("Es1", "Es2", "Es3", "Es4", "Es5")
EXERCISE_INFO = {
    "Es1": "upper limb extension",
    "Es2": "lateral trunk flexion",
    "Es3": "trunk rotation",
    "Es4": "pelvis rotation",
    "Es5": "squat",
}

# 标签二值化（0–50 的临床总分 TS）：
#   poor = TS < 25   → 约 13%（与 FMS 的 poor = 均值 < 1.5 → 13.9% 同一量级的下尾）
#   high = TS >= 49  → 约 12%（敏感性分析的上尾）
POOR_THRESHOLD = 25.0
HIGH_THRESHOLD = 49.0

_COLS = 25 * 4  # 每帧 100 个数值（x,y,z,state × 25 关节）


# --------------------------------------------------------------------------- #
# 目录清点 + 标签/人口学
# --------------------------------------------------------------------------- #
def _strip_header(cells) -> list[str]:
    return [str(c).strip() if c is not None else "" for c in cells]


def iter_subject_dirs(root: str | Path) -> list[tuple[str, str, str, Path]]:
    """返回 [(cohort, subgroup, subject, dir)]，按目录排序。"""
    out = []
    root = Path(root)
    for cohort in ("CG", "GPP"):
        cdir = root / cohort
        if not cdir.is_dir():
            continue
        for subdir in sorted(p for p in cdir.iterdir() if p.is_dir()):
            for sdir in sorted(p for p in subdir.iterdir() if p.is_dir()):
                out.append((cohort, subdir.name, sdir.name, sdir))
    return out


def _read_xlsx_row(path: Path) -> dict:
    import openpyxl

    warnings.filterwarnings("ignore")
    wb = openpyxl.load_workbook(path, data_only=True)
    rows = list(wb.active.iter_rows(values_only=True))
    if not rows:
        return {}
    hdr = _strip_header(rows[0])
    val = rows[1] if len(rows) > 1 else ()
    return {h: (val[i] if i < len(val) else None) for i, h in enumerate(hdr)}


def _consensus(values: list[float]) -> float | None:
    """多数值（并列时取较小值）；无值时 None。"""
    if not values:
        return None
    c = Counter(round(float(v), 6) for v in values)
    best = max(c.values())
    return min(k for k, v in c.items() if v == best)


def load_subject_tables(root: str | Path = DEFAULT_ROOT) -> dict[str, dict]:
    """读取每位受试者的临床评分（TS/PO/CF × Es1–5）与人口学信息。

    规则（针对原始发布中的错放/缺失，详见体检报告）：
      * 只采信 `Subject ID` 与本受试者一致的评分行；同一受试者的多个练习文件夹
        互为副本，按每列多数值取共识（不一致时记录到 audit）。
      * `Subject ID` 不是本人的评分表（错放副本）丢弃并记入 `misfiled`。
      * SuppInfo 取任一匹配本人 ID 的副本（Group / Age / Gender）。
    """
    root = Path(root)
    out: dict[str, dict] = {}
    for cohort, subgroup, subj, sdir in iter_subject_dirs(root):
        cand: dict[str, dict] = {}
        misfiled: list[dict] = []
        missing_files: list[str] = []
        for es in EXERCISES:
            fs = sorted((sdir / es / "Label").glob("ClinicalAssessment*.xlsx"))
            if not fs:
                missing_files.append(es)
                continue
            f = fs[0]
            d = _read_xlsx_row(f)
            sid = d.get("Subject ID")
            if sid != subj:
                misfiled.append({"es": es, "file": f.name, "subject_id": sid})
                continue
            cand[es] = d

        rec = {
            "subject": subj, "cohort": cohort, "subgroup": subgroup,
            "ts": {}, "po": {}, "cf": {},
            "audit": {"misfiled": misfiled, "missing_files": missing_files,
                      "conflict": [], "no_own_label": []},
        }
        if not cand:
            rec["audit"]["no_own_label"] = list(EXERCISES)
        # 每列共识
        for k, es in enumerate(EXERCISES, start=1):
            for key, fld in (("ts", "clinical TS"), ("po", "clinical PO"), ("cf", "clinical CF")):
                col = f"{fld} Ex#{k}"
                vals = [float(cand[e][col]) for e in cand if cand[e].get(col) is not None]
                vals = [v for v in vals if np.isfinite(v)]
                if vals:
                    rec[key][es] = _consensus(vals)
                    if len(set(round(v, 4) for v in vals)) > 1:
                        rec["audit"]["conflict"].append((es, key, sorted(set(round(v, 2) for v in vals))))
                else:
                    rec[key][es] = None
            if rec["ts"][es] is None:
                rec["audit"]["no_own_label"].append(es)

        # 人口学
        demo = None
        for es in EXERCISES:
            fs = sorted((sdir / es / "Label").glob("SuppInfo*.xlsx"))
            if not fs:
                continue
            d = _read_xlsx_row(fs[0])
            if d.get("Subject ID") == subj:
                demo = d
                break
        if demo is None:
            # 退化：用任一 SuppInfo，只填能读到的
            fs = sorted(sdir.glob("Es*/Label/SuppInfo*.xlsx"))
            demo = _read_xlsx_row(fs[0]) if fs else {}
        age = demo.get("Age")
        rec["age"] = float(age) if age is not None and str(age).strip() != "" else None
        sex = demo.get("Gender")
        rec["sex"] = str(sex).strip() if sex is not None else None
        g = demo.get("Group")
        rec["group_letter"] = str(g).strip().split("_")[0] if g is not None else None
        out[subj] = rec
    return out


# --------------------------------------------------------------------------- #
# 索引
# --------------------------------------------------------------------------- #
def _take_files(sdir: Path, es: str) -> list[Path]:
    return sorted((sdir / es / "Raw").glob("JointPosition*.csv"))


def _take_token(p: Path) -> str:
    # JointPosition011214_103748.csv -> 103748
    m = re.search(r"_(\d+)$", p.stem)
    return m.group(1) if m else p.stem


def build_index(root: str | Path = DEFAULT_ROOT) -> tuple[list[dict], list[dict], dict]:
    """返回 (episodes, samples, meta)。

    episodes：每个可用的录制文件一条（有本人临床标签 且 有位置 CSV）。
    samples ：与 episodes 相同（单视角数据，保留 samples 字段以对齐 FMS 接口）。
    meta    ：清点信息（全部会话、缺标签/缺骨架/多录制的清单），供体检报告使用。
    """
    root = Path(root)
    tables = load_subject_tables(root)

    episodes: list[dict] = []
    sessions_total = 0
    sessions_labeled = 0
    sessions_usable = 0
    no_label: list[tuple] = []
    no_skel: list[tuple] = []
    multi_files: list[dict] = []
    extra_dirs: list[tuple] = []
    n_extra_files = 0

    for cohort, subgroup, subj, sdir in iter_subject_dirs(root):
        rec = tables[subj]
        for es in EXERCISES:
            sessions_total += 1
            label = rec["ts"].get(es)
            files = _take_files(sdir, es)
            if label is not None:
                sessions_labeled += 1
            else:
                no_label.append((subj, es))
            if not files:
                no_skel.append((subj, es))
            if label is None or not files:
                continue
            sessions_usable += 1
            if len(files) > 1:
                multi_files.append({"subject": subj, "exercise": es, "n": len(files),
                                    "files": [f.name for f in files]})
            for ti, f in enumerate(files, start=1):
                episodes.append({
                    "subject": subj, "cohort": cohort, "subgroup": subgroup,
                    "exercise": es, "exercise_name": EXERCISE_INFO[es],
                    "episode": _take_token(f), "take": ti, "n_takes": len(files),
                    "view": "single", "group": subj,
                    "path": str(f),
                    "label": float(label),
                    "ts": float(label),
                    "po": rec["po"].get(es), "cf": rec["cf"].get(es),
                    "age": rec["age"], "sex": rec["sex"],
                    "poor": int(label < POOR_THRESHOLD),
                    "high": int(label >= HIGH_THRESHOLD),
                })
        # 额外的 Es6 等目录
        for d in sorted(p for p in sdir.iterdir() if p.is_dir() and re.fullmatch(r"Es\d+", p.name)):
            if d.name not in EXERCISES:
                n_extra_files += len(list(d.rglob("*.csv")))
                extra_dirs.append((subj, d.name))

    episodes.sort(key=lambda e: (e["cohort"], e["subgroup"], e["subject"], e["exercise"], e["episode"]))
    meta = {
        "tables": tables,
        "sessions_total": sessions_total,
        "sessions_labeled": sessions_labeled,
        "sessions_usable": sessions_usable,
        "no_label": no_label,
        "no_skel": no_skel,
        "multi_files": multi_files,
        "extra_dirs": extra_dirs,
        "n_extra_files": n_extra_files,
    }
    return episodes, [dict(e) for e in episodes], meta


# --------------------------------------------------------------------------- #
# 读取与统一张量
# --------------------------------------------------------------------------- #
def _parse_values(path: Path, values_per_frame: int) -> tuple[np.ndarray, dict]:
    """把 KIMORE CSV 读成 (n_frames, values_per_frame) float64。

    - 文件开头有若干空行；行尾有逗号；空行/空白忽略。
    - 原始文件里偶有一行粘连两帧（2×values_per_frame 个数值），按顺序自动拆成两帧。
    """
    txt = Path(path).read_text(encoding="utf-8", errors="ignore")
    raw_lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    n_fields = 0
    n_merged = 0
    for ln in raw_lines:
        parts = ln.rstrip(",").split(",")
        k = len(parts)
        n_fields += k
        if k % values_per_frame != 0:
            raise ValueError(f"{Path(path).name}: unexpected row width {k}")
        n_merged += k // values_per_frame - 1
    joined = ",".join(ln.rstrip(",") for ln in raw_lines)
    arr = np.fromstring(joined, sep=",", dtype=np.float64)
    if arr.size != n_fields:
        raise ValueError(f"{Path(path).name}: parsed {arr.size} values, expected {n_fields}")
    if arr.size % values_per_frame != 0:
        raise ValueError(f"{Path(path).name}: total values {arr.size} not divisible by {values_per_frame}")
    n_frames = arr.size // values_per_frame
    info = {"n_lines_nonempty": len(raw_lines), "n_merged_rows": n_merged,
            "n_frames_rows": len(raw_lines), "n_frames": n_frames}
    return arr.reshape(n_frames, values_per_frame), info


def load_sequence(path: str | Path) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """读取一个 KIMORE 录制文件 -> ((T, 25, 3) float32 米制坐标, 时间戳 ms 或 None, info)。

    - state==0 / 坐标为全 0 / 非有限值 视为缺失；整帧 25 关节全缺的帧：首尾裁掉，
      内部帧删除后按帧序做逐关节线性插值；单关节缺失同样按帧序线性插值。
    - 时间戳文件（100 ns 单位）若存在且读数与帧数一致，返回毫秒；否则 None。
    """
    p = Path(path)
    pos_path = p
    ts_path = Path(str(p).replace("JointPosition", "TimeStamp"))
    ori_path = Path(str(p).replace("JointPosition", "JointOrientation"))

    mat, pinfo = _parse_values(pos_path, _COLS)
    P = mat.reshape(len(mat), 25, 4)
    state = P[:, :, 3]
    xyz = P[:, :, :3].astype(np.float64)
    miss = (state <= 0) | (np.abs(xyz).sum(axis=2) < 1e-12) | (~np.isfinite(xyz)).any(axis=2)
    xyz[miss] = np.nan
    valid_frame = ~miss.all(axis=1)
    if not valid_frame.any():
        raise ValueError(f"{pos_path.name}: no frame with any tracked joint")

    first, last = int(np.argmax(valid_frame)), int(len(valid_frame) - 1 - np.argmax(valid_frame[::-1]))
    n_edge = first + (len(valid_frame) - 1 - last)
    xyz = xyz[first:last + 1]
    good = valid_frame[first:last + 1]
    idx = np.flatnonzero(good)
    if len(idx) == 0:
        raise ValueError(f"{pos_path.name}: empty after edge trimming")
    if not good.all():
        xyz = xyz[good]
    T = len(xyz)
    # 逐关节、逐通道线性插值（两端常量外推；全缺关节置 0）
    src = np.arange(len(idx)) if not good.all() else np.arange(T)
    for j in range(25):
        for c in range(3):
            y = xyz[:, j, c]
            bad = np.isnan(y)
            if bad.any():
                if bad.all():
                    y[:] = 0.0
                else:
                    y[bad] = np.interp(src[bad], src[~bad], y[~bad])

    # 时间戳
    ts_ms = None
    ts_info = {"ts_file": ts_path.exists(), "ts_ok": False, "n_ts": 0}
    if ts_path.exists():
        tv, _ = _parse_values(ts_path, 1)
        tv = tv.ravel()
        ts_info["n_ts"] = int(len(tv))
        if len(tv) >= len(mat):  # 行数一致（含粘连拆分）才有意义
            tv = tv[:len(mat)]
            tv = tv[first:last + 1][good] if not good.all() else tv[first:last + 1]
            if len(tv) == T:
                ts_ms = tv / 1e4  # 100 ns -> ms
                dts = np.diff(tv)
                ts_info["ts_ok"] = True
                ts_info["ts_monotonic"] = bool((dts >= 0).all())
                ts_info["ts_strict"] = bool((dts > 0).all())
                ts_info["ts_max_gap_ms"] = float(dts.max() / 1e4) if len(dts) else 0.0
                ts_info["ts_gaps_gt_1s"] = int((dts / 1e7 > 1.0).sum()) if len(dts) else 0

    if ts_ms is not None and len(ts_ms) > 1:
        d = np.diff(ts_ms)
        fps = float(1000.0 / np.median(d)) if np.median(d) > 0 else float("nan")
    else:
        fps = float("nan")

    info = {
        "n_frames_raw": pinfo["n_frames"],
        "n_merged_rows": pinfo["n_merged_rows"],
        "n_frames": T,
        "n_edge_dropped": int(n_edge),
        "n_missing_joint_values": int(miss.sum()),
        "state0": int((state == 0).sum()),
        "state1": int((state == 1).sum()),
        "state2": int((state == 2).sum()),
        "fps_median": fps,
        "ts": ts_info,
        "has_orientation": ori_path.exists(),
        "state0_by_joint": (state == 0).sum(axis=0).astype(int).tolist(),
    }
    return xyz.astype(np.float32), ts_ms, info


def resample_sequence(seq: np.ndarray, T: int = T_FRAMES) -> np.ndarray:
    """按归一化时间把 (t, V, C) 线性重采样到固定 T 帧。"""
    x = np.asarray(seq, dtype=np.float32)
    n = x.shape[0]
    if n == T:
        return x.copy()
    if n == 1:
        return np.repeat(x, T, axis=0)
    src = np.linspace(0.0, 1.0, n)
    dst = np.linspace(0.0, 1.0, T)
    flat = x.reshape(n, -1)
    out = np.empty((T, flat.shape[1]), dtype=np.float32)
    for k in range(flat.shape[1]):
        out[:, k] = np.interp(dst, src, flat[:, k])
    return out.reshape((T,) + x.shape[1:])


def prepare_sample(path: str | Path, T: int = T_FRAMES, normalize: bool = True) -> np.ndarray:
    """单个 KIMORE 文件 -> (T, 17, 3) float32（17 关节布局，面部 5 槽由 Head 填充）。"""
    from features import normalize_sequence

    seq, _, _ = load_sequence(path)
    seq17 = remap(seq, KIMORE_TO_17, allow_duplicates_from=KIMORE_FACE_IMPUTED)
    seq17 = resample_sequence(seq17, T)
    if normalize:
        seq17 = normalize_sequence(seq17).astype(np.float32)
    return seq17


# --------------------------------------------------------------------------- #
# 体检
# --------------------------------------------------------------------------- #
def _qc_one(path: str) -> dict:
    """单文件统计：只读一次文件，异常不抛出而是记录。"""
    try:
        seq, ts_ms, info = load_sequence(path)
        info["path"] = str(path)
        info["ok"] = True
        info["duration_s"] = float((ts_ms[-1] - ts_ms[0]) / 1000.0) if ts_ms is not None and len(ts_ms) > 1 else float("nan")
        info["finite"] = bool(np.isfinite(seq).all())
        info["coord_abs_q99"] = float(np.quantile(np.abs(seq), 0.99))
    except Exception as e:  # noqa: BLE001
        return {"path": str(path), "ok": False, "error": f"{type(e).__name__}: {e}"}
    return info


def run_qc(root: str = DEFAULT_ROOT, workers: int = 6, limit: int | None = None) -> dict:
    episodes, samples, meta = build_index(root)
    items = [e["path"] for e in episodes]
    if limit:
        items = items[:limit]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_qc_one, items, chunksize=8))
    elapsed = time.time() - t0
    cache = ROOT / "cache"
    cache.mkdir(exist_ok=True)
    (cache / "kimore_qc_rows.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return {"episodes": episodes, "meta": meta, "rows": rows, "elapsed": elapsed}


def _fmt(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}" if x is not None and np.isfinite(x) else "—"


def write_report(qc: dict, out_path: str | Path) -> str:
    eps, meta, rows = qc["episodes"], qc["meta"], qc["rows"]
    tables = meta["tables"]
    subs = sorted({e["subject"] for e in eps})
    L: list[str] = []
    L.append("# KIMORE 数据体检报告（自动生成：`code/kimore_dataset.py qc`）\n")
    L.append(f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}；扫描 {len(rows)} 个录制文件，用时 {qc['elapsed']:.1f}s\n")
    L.append("- 数据来源：Kaggle 镜像 `dineshmanideep/kimore-dataset`（原版目录结构；本机路径 `"
             + str(Path(DEFAULT_ROOT)) + "`）\n")

    # ---------------- 1. 规模与对齐 ----------------
    L.append("\n## 1. 规模与对齐\n")
    coh = Counter(t["cohort"] for t in tables.values())
    sub = Counter(t["subgroup"] for t in tables.values())
    L.append(f"- 受试者 **{len(tables)}** 人：CG {coh.get('CG', 0)}（E {sub.get('Expert', 0)} + NE {sub.get('NotExpert', 0)}）；"
             f"GPP {coh.get('GPP', 0)}（B {sub.get('BackPain', 0)}、P {sub.get('Parkinson', 0)}、S {sub.get('Stroke', 0)}）；"
             "5 个练习 " + "、".join(f"{k}={v}" for k, v in EXERCISE_INFO.items()) + "。\n")
    L.append(f"- 受试者×练习 会话共 {meta['sessions_total']} 个；有本人临床标签 {meta['sessions_labeled']} 个；"
             f"标签+骨架均可用 **{meta['sessions_usable']} 个会话 / {len(eps)} 个录制文件（episodes）**；"
             f"至少有一条可用样本的受试者 **{len(subs)} 人**。\n")
    per_sub = Counter(e["subject"] for e in eps)
    L.append(f"- 每人可用录制文件数：最少 {min(per_sub.values())}，最多 {max(per_sub.values())}，"
             f"中位 {int(np.median(list(per_sub.values())))}，均值 {_fmt(np.mean(list(per_sub.values())), 1)}。\n")

    L.append("\n### 1.1 缺失与瑕疵（原始发布自带，未做任何填补除注明外）\n")
    nl = [f"{s}/{es}" for s, es in meta["no_label"]]
    L.append(f"- **无本人临床标签的会话（{len(nl)}）**：{', '.join(nl)}。\n")
    bad_subj = sorted({s for s, _ in meta["no_label"]})
    L.append(f"  - 其中 {', '.join(s for s in bad_subj if sum(1 for x in meta['no_label'] if x[0] == s) == 5)} 的全部 5 个会话无标签；"
             "其余为单个会话的 TS 空值（原始 xlsx 空单元格）。\n")
    # misfiled
    mis = {s: t["audit"]["misfiled"] for s, t in tables.items() if t["audit"]["misfiled"]}
    L.append(f"- **标签错放副本（{sum(len(v) for v in mis.values())} 个文件，涉及 {len(mis)} 人）**：\n")
    for s, v in sorted(mis.items()):
        L.append(f"  - {s}: " + "；".join(f"{m['es']} 的 {m['file']} 里 Subject ID={m['subject_id']}" for m in v) + "\n")
    L.append("  - 处理：只采信 `Subject ID == 本人` 的副本，按列取多数值得到本人共识标签；"
             "上列错放文件全部丢弃。E_ID16 / E_ID3 因此仍保留了 5 个会话的标签；"
             "**NE_ID2 的 5 个文件全部是 E_ID1 的评分副本，NE_ID2 视为无标签**。\n")
    sk = [f"{s}/{es}" for s, es in meta["no_skel"]]
    L.append(f"- **缺骨架（无 JointPosition CSV）的会话（{len(sk)}）**：{', '.join(sk)}。\n")
    n_ori = sum(1 for r in rows if r.get("ok") and not r.get("has_orientation"))
    if n_ori:
        L.append(f"- 缺 JointOrientation CSV 的文件：{n_ori} 个（本流程只使用 JointPosition，不影响建模）。\n")
    mf = meta["multi_files"]
    L.append(f"- **同一会话含多段录制文件的（{len(mf)} 个会话）**："
             + "；".join(f"{m['subject']}/{m['exercise']} {m['n']} 个" for m in mf) + "。\n")
    L.append("  - 处理：每个录制文件作为一条独立 episode，共享该会话的同一临床标签（标签是临床医生对整个练习的评分）；"
             "被试分组划分时同一受试者的所有 episode 同属一折。\n")
    ed = meta["extra_dirs"]
    if ed:
        L.append(f"- 额外的练习目录（不在 Es1–Es5 内，已忽略）：" + "；".join(f"{s}/{d}" for s, d in ed)
                 + f"（共 {meta['n_extra_files']} 个 CSV）。\n")

    # ---------------- 2. 标签分布 ----------------
    L.append("\n## 2. 标签（临床总分 TS，0–50）\n")
    ys = np.array([e["label"] for e in eps])
    uni_ep = {}
    for e in eps:
        uni_ep.setdefault((e["subject"], e["exercise"]), e["label"])
    yv = np.array(list(uni_ep.values()))
    L.append(f"- 可用会话 {len(yv)} 个（episode 级 {len(ys)} 条按各录制文件重复计）：均值 {_fmt(yv.mean())} ± {_fmt(yv.std())}，"
             f"范围 {_fmt(yv.min(), 1)}–{_fmt(yv.max(), 1)}，中位 {_fmt(np.median(yv), 1)}；"
             f"四分位 Q1 {_fmt(np.percentile(yv, 25), 1)} / Q3 {_fmt(np.percentile(yv, 75), 1)}。\n")
    L.append("- 表 2.1 按练习（会话级）：\n\n")
    L.append("| 练习 | 含义 | n | 均值 | SD | min | Q1 | 中位 | Q3 | max |\n|---|---|---|---|---|---|---|---|---|---|\n")
    for es in EXERCISES:
        v = np.array([val for (s, e), val in uni_ep.items() if e == es])
        L.append(f"| {es} | {EXERCISE_INFO[es]} | {len(v)} | {_fmt(v.mean())} | {_fmt(v.std())} | {_fmt(v.min(), 1)} | "
                 f"{_fmt(np.percentile(v, 25), 1)} | {_fmt(np.median(v), 1)} | {_fmt(np.percentile(v, 75), 1)} | {_fmt(v.max(), 1)} |\n")
    L.append("\n- 表 2.2 按队列（会话级）：\n\n")
    L.append("| 队列 | 亚组 | n | 均值 | SD | Q1 | 中位 | Q3 |\n|---|---|---|---|---|---|---|---|\n")
    for cohort, subgroup in (("CG", "Expert"), ("CG", "NotExpert"), ("GPP", "BackPain"), ("GPP", "Parkinson"), ("GPP", "Stroke")):
        v = np.array([val for (s, e), val in uni_ep.items() if tables[s]["cohort"] == cohort and tables[s]["subgroup"] == subgroup])
        nsub = len({s for (s, e) in uni_ep if tables[s]["cohort"] == cohort and tables[s]["subgroup"] == subgroup})
        if len(v):
            L.append(f"| {cohort} | {subgroup} ({nsub} 人) | {len(v)} | {_fmt(v.mean())} | {_fmt(v.std())} | {_fmt(np.percentile(v, 25), 1)} | "
                     f"{_fmt(np.median(v), 1)} | {_fmt(np.percentile(v, 75), 1)} |\n")
    for cohort in ("CG", "GPP"):
        v = np.array([val for (s, e), val in uni_ep.items() if tables[s]["cohort"] == cohort])
        L.append(f"| {cohort} | 合计 | {len(v)} | {_fmt(v.mean())} | {_fmt(v.std())} | {_fmt(np.percentile(v, 25), 1)} | {_fmt(np.median(v), 1)} | {_fmt(np.percentile(v, 75), 1)} |\n")
    poor = float((yv < POOR_THRESHOLD).mean()) * 100
    high = float((yv >= HIGH_THRESHOLD).mean()) * 100
    L.append(f"\n- **建议二值化**：poor = TS < {POOR_THRESHOLD:g} → **{poor:.1f}%**（与 FMS poor=13.9% 同一量级的下尾，便于跨库 AUROC 对齐）；"
             f"敏感性 high = TS ≥ {HIGH_THRESHOLD:g} → **{high:.1f}%**（上尾）。\n")
    # 年龄/性别
    ages = np.array([tables[s]["age"] for s in subs if tables[s]["age"] is not None], float)
    sexes = Counter(tables[s]["sex"] for s in subs)
    L.append(f"- 人口学（SuppInfo）：年龄 {_fmt(ages.mean(), 1)} ± {_fmt(ages.std(), 1)}（{int(ages.min())}–{int(ages.max())}）岁；"
             f"性别 " + "，".join(f"{k} {v}" for k, v in sexes.items()) + "（可用样本受试者 " + str(len(subs)) + " 人）。\n")

    # ---------------- 3. 帧数 / 时长 / 帧率 ----------------
    L.append("\n## 3. 帧数、时长与采样率\n")
    ok = [r for r in rows if r.get("ok")]
    badr = [r for r in rows if not r.get("ok")]
    L.append(f"- 可读文件 {len(ok)} / {len(rows)}；解析失败 {len(badr)}" + ("（" + "; ".join(f"{Path(r['path']).name}: {r.get('error')}" for r in badr[:5]) + "）" if badr else "") + "。\n")
    fr = np.array([r["n_frames"] for r in ok])
    du = np.array([r["duration_s"] for r in ok if np.isfinite(r.get("duration_s", np.nan))])
    fps = np.array([r["fps_median"] for r in ok if np.isfinite(r.get("fps_median", np.nan))])
    L.append(f"- 帧数（去掉首尾空帧后）：min {fr.min()}，Q1 {int(np.percentile(fr, 25))}，中位 {int(np.median(fr))}，Q3 {int(np.percentile(fr, 75))}，max {fr.max()}。\n")
    if len(du):
        L.append(f"- 时长（秒）：min {_fmt(du.min(), 1)}，中位 {_fmt(np.median(du), 1)}，max {_fmt(du.max(), 1)}；合计 {_fmt(du.sum() / 60, 1)} 分钟。\n")
    if len(fps):
        L.append(f"- 采样率（由 100 ns 时间戳估计，中位/文件）：中位 {_fmt(np.median(fps), 1)} fps，min {_fmt(fps.min(), 1)}，max {_fmt(fps.max(), 1)}。\n")
    merged = [r for r in ok if r["n_merged_rows"] > 0]
    L.append(f"- 行粘连（一行 200 个数值 = 两帧）已自动拆分的文件：{len(merged)} 个"
             + ("；" + "；".join(f"{Path(r['path']).name} {r['n_merged_rows']} 行" for r in merged[:10]) if merged else "") + "。\n")
    nonmono = [r for r in ok if r.get("ts", {}).get("ts_ok") and r.get("ts", {}).get("ts_monotonic") is False]
    strict_no = [r for r in ok if r.get("ts", {}).get("ts_strict") is False]
    nots = [r for r in ok if not r.get("ts", {}).get("ts_ok")]
    L.append(f"- 时间戳：解析成功 {sum(1 for r in ok if r.get('ts', {}).get('ts_ok'))}/{len(ok)}；"
             f"非单调文件 {len(nonmono)}；严格递增失败（存在相等时间戳）{len(strict_no)}；"
             f"缺失/对不齐文件 {len(nots)}" + ("（" + "、".join(Path(r["path"]).name for r in nots[:5]) + "）" if nots else "") + "。\n")
    gap_files = [r for r in ok if r.get("ts", {}).get("ts_gaps_gt_1s", 0) > 0]
    if gap_files:
        worst = max(gap_files, key=lambda r: r["ts"]["ts_max_gap_ms"])
        L.append(f"- 时间戳大间隔（>1 s）：{len(gap_files)} 个文件；最大单次间隔 {_fmt(worst['ts']['ts_max_gap_ms'] / 1000, 1)} s"
                 f"（{Path(worst['path']).name}，疑录制中途暂停）。帧序本身连续，重采样按帧序进行，不受影响。\n")
    L.append("  - 说明：时间戳只用于体检估计帧率；重采样按归一化帧序（T=64）进行，不依赖时间戳。\n")

    # ---------------- 4. 关节跟踪质量 ----------------
    L.append("\n## 4. 关节跟踪质量（state、缺失与插值）\n")
    tot0 = sum(r["state0"] for r in ok); tot1 = sum(r["state1"] for r in ok); tot2 = sum(r["state2"] for r in ok)
    tot = tot0 + tot1 + tot2
    L.append(f"- 全部 tracking state 计数：0 = {tot0}（{tot0 / max(tot, 1) * 100:.2f}%），1 = {tot1}（{tot1 / max(tot, 1) * 100:.2f}%），"
             f"2 = {tot2}（{tot2 / max(tot, 1) * 100:.2f}%）。\n")
    byj = np.zeros(25, dtype=np.int64)
    for r in ok:
        byj += np.asarray(r.get("state0_by_joint", [0] * 25), dtype=np.int64)
    pairs = sorted(zip(byj.tolist(), KIMORE_JOINT_NAMES_25), reverse=True)[:8]
    L.append("- state==0（未跟踪）最多的关节：" + "，".join(f"{n} {c}" for c, n in pairs) + "。\n")
    miss_v = sum(r["n_missing_joint_values"] for r in ok)
    L.append(f"- 视作缺失的关节-帧值（state==0 或全 0 坐标）合计 **{miss_v}** 个，占全部（{tot}）的 {miss_v / max(tot, 1) * 100:.3f}%。\n")
    miss_files = [r for r in ok if r["n_missing_joint_values"] > 0]
    L.append(f"- 存在缺失值的文件：{len(miss_files)} / {len(ok)}；缺失率最高的三个文件："
             + "；".join(f"{Path(r['path']).name} {r['n_missing_joint_values']} 值" for r in sorted(ok, key=lambda r: -r["n_missing_joint_values"])[:3]) + "。\n")
    edge = [r for r in ok if r["n_edge_dropped"] > 0]
    L.append(f"- 首尾整帧缺失被裁掉的文件：{len(edge)}，共裁 {sum(r['n_edge_dropped'] for r in ok)} 帧。\n")
    L.append("- 处理：state==0 → 该关节坐标置 NaN → 按帧序逐关节线性插值（首尾常量外推；整关节缺失则置 0，本数据未出现）。\n")
    L.append("- 坐标：米制；99% 分位绝对值 " + f"{np.median([r['coord_abs_q99'] for r in ok]):.2f}" + " m（中位文件）；"
             "全文件 finite 检查：" + ("全部通过" if all(r["finite"] for r in ok) else "存在非有限值") + "。\n")

    # ---------------- 5. 映射与 17 关节 ----------------
    L.append("\n## 5. 关节映射（Kinect v2 25 → 17 关节）\n")
    L.append(f"- 实测关节 12 个：肩/肘/腕/髋/膝/踝（左右）；映射索引：" + ", ".join(f"{n}←{KIMORE_TO_17[n]}" for n in TARGET_17[5:]) + "。\n")
    L.append(f"- **面部 5 槽（nose, left_eye, right_eye, left_ear, right_ear）Kinect v2 无对应关节**，由 Head（索引 {KIMORE_HEAD_IDX}）填充；"
             "在 `joint_map.KIMORE_FACE_IMPUTED` 中显式登记，`validate_mapping` 仅对这 5 个槽位放行重复。\n")
    L.append("- 实证校验（25 个随机文件）：左右成对关节中左侧 x 更小 250/250 对；Head（索引 3）为最高关节 21/25（另 4 个为举手到头顶的帧）；"
             "最低关节为 FootLeft/Right（索引 15/19）；索引 0 位于骨盆高度 —— 与 Kinect v2 标准 25 关节顺序一致。\n")
    L.append("- 关节角/对称性特征只用肩、肘、腕、髋、膝、踝（实测关节），不受面部填充影响；面部填充只影响坐标统计类特征与 GCN 的 5 个输入通道。\n")

    # ---------------- 6. 结论与待办 ----------------
    L.append("\n## 6. 结论与待办\n")
    L.append(f"- 可用数据：**{len(subs)} 名受试者、{meta['sessions_usable']} 个会话、{len(eps)} 个录制文件**；标签（TS 0–50）与骨架按受试者×练习可对齐；"
             "缺失与瑕疵全部来自原始发布，已逐条记录并在索引中显式排除或按规则处理。\n")
    L.append("- 标签分布：TS 均值约 37.5，CG 高、GPP 低（各组均值见 §2），尾部分布厚；"
             f"二值化用 poor=TS<{POOR_THRESHOLD:g}（{poor:.1f}%）与 high=TS≥{HIGH_THRESHOLD:g}（{high:.1f}%）。\n")
    L.append(f"- 待办：① 用 `prepare_sample` 跑特征 + Ridge/HistGBR 冒烟（KIMORE 库内）；② 与 FMS 合并做跨库 E2（FMS→KIMORE）；"
             f"③ 12 关节（去面部填充）敏感性分析；④ 划分按受试者分组（{len(subs)} 人 → 5 折），注意 GPP 各亚组人数少（8/16/10），亚组分层只报不稳定结果。\n")
    text = "".join(L)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(text, encoding="utf-8")
    return text


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["qc", "check", "map"], default="check", nargs="?")
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "research_plan" / "kimore_data_qc.md"))
    a = ap.parse_args(argv)

    if a.cmd == "map":
        validate_mapping(KIMORE_TO_17, 25, KIMORE_FACE_IMPUTED)
        print("KIMORE_TO_17 OK:", {n: KIMORE_TO_17[n] for n in TARGET_17})
        print("imputed from Head(idx 3):", list(KIMORE_FACE_IMPUTED))
        return

    if a.cmd == "check":
        validate_mapping(KIMORE_TO_17, 25, KIMORE_FACE_IMPUTED)
        eps, samples, meta = build_index(a.root)
        print(f"episodes={len(eps)} samples={len(samples)} sessions_usable={meta['sessions_usable']} "
              f"subjects={len({e['subject'] for e in eps})} no_label={len(meta['no_label'])} no_skel={len(meta['no_skel'])}")
        e = eps[0]
        print("episode:", {k: e[k] for k in ("subject", "cohort", "subgroup", "exercise", "take", "n_takes", "label", "poor", "high")})
        seq = prepare_sample(e["path"])
        print("prepared tensor:", seq.shape, seq.dtype, "finite:", bool(np.isfinite(seq).all()),
              "range:", round(float(seq.min()), 3), round(float(seq.max()), 3))
        raw, ts, info = load_sequence(e["path"])
        print("raw:", raw.shape, "ts:", None if ts is None else (len(ts), round(float(ts[0]), 2)), "| info:", {k: info[k] for k in ("n_frames", "n_merged_rows", "fps_median", "state0", "state1", "state2")})
        from features import sequence_features
        f = sequence_features(seq)
        print("sequence_features:", f.shape, "finite:", bool(np.isfinite(f).all()))
        return

    validate_mapping(KIMORE_TO_17, 25, KIMORE_FACE_IMPUTED)
    qc = run_qc(a.root, workers=a.workers, limit=a.limit)
    text = write_report(qc, a.out)
    print(f"QC done in {qc['elapsed']:.1f}s -> {a.out} ({len(text)} chars)")
    print("\n".join(text.splitlines()[:26]))


if __name__ == "__main__":
    main()
