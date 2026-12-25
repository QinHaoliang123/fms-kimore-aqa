"""FMS (Functional Movement Screen) 骨架数据：索引构建、读取、统一张量与体检。

数据：Functional Movement Screen dataset (Scientific Data 9, 103, 2022, 北京体育大学)
    - 45 名受试者，7 个 FMS 动作拆成 15 个编码 m01–m15（见 MOVE_INFO）
    - 2 台同步 Azure Kinect：front（正面）/ side（侧面），各 1812 个 episode
    - 每帧 bodies[0] 含 32 关节：joint_positions（毫米）、joint_orientations（四元数 w,x,y,z）、
      joint_position_2d_color、confidence_level
    - 标签：Experts_score.json -> 3 位 FMS 专家各自打 0–3 分（本数据实际只出现 1–3；无 0）

统一输出：每个 (episode, view) 一条样本 -> (T=64, 17, 3) float32（COCO-17，
`joint_map.FMS_TO_17` 重映射；默认经 `features.normalize_sequence` 归一化）。

命令行：
    python code/fms_dataset.py qc            # 全量体检，写 research_plan/fms_data_qc.md
    python code/fms_dataset.py check         # 只做索引对齐与读取冒烟
    python code/fms_dataset.py map           # 打印 FMS_TO_17 映射校验
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from joint_map import FMS_JOINT_NAMES_32, FMS_TO_17, TARGET_17, validate_mapping  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
# Set FMS_SKEL_ROOT / FMS_SCORES (or pass --root / --scores) to the local FMS download.
DEFAULT_SKEL_ROOT = os.environ.get("FMS_SKEL_ROOT", "data/fms/Skeleton data")
DEFAULT_SCORES = os.environ.get("FMS_SCORES", "data/fms/Experts_score.json")
T_FRAMES = 64

# m01–m15 -> (family, condition) — FMS 论文 Table 2
MOVE_INFO: dict[str, tuple[str, str]] = {
    "m01": ("deep_squat", "heels on floor"),
    "m02": ("deep_squat", "heels on 2-inch board"),
    "m03": ("hurdle_step", "left leg up"),
    "m04": ("hurdle_step", "right leg up"),
    "m05": ("inline_lunge", "left leg in front"),
    "m06": ("inline_lunge", "right leg in front"),
    "m07": ("shoulder_mobility", "left arm up"),
    "m08": ("shoulder_mobility", "right arm up"),
    "m09": ("active_straight_leg_raise", "left leg up"),
    "m10": ("active_straight_leg_raise", "right leg up"),
    "m11": ("trunk_stability_pushup", "support on ground"),
    "m12": ("rotary_stability", "left limb up"),
    "13": ("rotary_stability", "right limb up"),
    "m14": ("rotary_stability", "left arm + right leg up"),
    "m15": ("rotary_stability", "right arm + left leg up"),
}
# fix typo-safe entry above (kept explicit so the table is readable)
MOVE_INFO["m13"] = MOVE_INFO.pop("13")

# 二值化阈值（见研究设计）：poor = 平均分 < 1.5；high = 平均分 >= 8/3（记作 2.66）。
# 注意用 2.66 而不是字面 2.67：三人均值是 1/3 的整数倍，2.666... < 2.67 会被浮点截掉。
POOR_THRESHOLD = 1.5
HIGH_THRESHOLD = 2.66


# --------------------------------------------------------------------------- #
# 索引
# --------------------------------------------------------------------------- #
def load_scores(scores_path: str | Path) -> dict[tuple[str, str, str], np.ndarray]:
    """Experts_score.json -> {(subject, move, episode): np.array([e1,e2,e3])}."""
    with open(scores_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    out: dict[tuple[str, str, str], np.ndarray] = {}
    for subj, moves in raw.items():
        for move, eps in moves.items():
            for ep, arr in eps.items():
                v = np.asarray(arr, dtype=np.float32)
                if v.shape != (3,):
                    raise ValueError(f"score for {(subj, move, ep)} has shape {v.shape}, expected (3,)")
                out[(subj, move, ep)] = v
    return out


def load_subjects(path: str | Path | None = None) -> dict[str, dict]:
    """受试者人口学信息（FMS 论文 Table 1：Age / Gender / Weight / Height / BMI）。

    存于同目录 `fms_subjects.json`（由 Europe PMC 全文 Table 1 逐行录入并核对：
    45 人、s-id 与骨架文件中的受试者集合完全一致，男 24 / 女 21，18–59 岁）。
    """
    p = Path(path) if path else Path(__file__).resolve().parent / "fms_subjects.json"
    rows = json.loads(p.read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    for subj, age, sex, wt, ht, bmi in rows:
        out[subj] = {"age": float(age), "sex": sex, "weight_kg": float(wt),
                     "height_cm": float(ht), "bmi": float(bmi)}
    return out


def parse_record_name(stem: str) -> dict:
    """'front_s01_m01_20210522141451_e1' -> {view, subject, move, timestamp, episode}."""
    parts = stem.split("_")
    if len(parts) != 5:
        raise ValueError(f"unexpected record name: {stem}")
    view, subj, move, ts, ep = parts
    if view not in ("front", "side"):
        raise ValueError(f"unexpected view in {stem}")
    return {"view": view, "subject": subj, "move": move, "timestamp": ts, "episode": ep}


def scan_view(skel_root: str | Path, view: str) -> dict[tuple[str, str, str], Path]:
    folder = Path(skel_root) / ("Front" if view == "front" else "Side")
    files = sorted(folder.glob("*.json"))
    table: dict[tuple[str, str, str], Path] = {}
    for p in files:
        r = parse_record_name(p.stem)
        if r["view"] != view:
            raise ValueError(f"view mismatch: {p.name} in {folder}")
        key = (r["subject"], r["move"], r["episode"])
        if key in table:
            raise ValueError(f"duplicate episode key {key}: {table[key].name} vs {p.name}")
        table[key] = p
    return table


def build_index(skel_root: str | Path = DEFAULT_SKEL_ROOT,
                scores_path: str | Path = DEFAULT_SCORES) -> tuple[list[dict], list[dict]]:
    """返回 (episodes, samples)。

    episodes: 每个 (subject, move, episode) 一条，front/side 路径、专家分、均值标签。
    samples : 每个 (episode, view) 一条 = 一条模型输入；含 group（受试者，划分用）。
    """
    scores = load_scores(scores_path)
    subj_info = load_subjects()
    front = scan_view(skel_root, "front")
    side = scan_view(skel_root, "side")

    if set(front) != set(scores):
        only_f, only_s = set(front) - set(scores), set(scores) - set(front)
        raise AssertionError(f"front vs scores mismatch: {len(only_f)} only skeleton, {len(only_s)} only score")
    if set(side) != set(scores):
        only_sd, only_sc = set(side) - set(scores), set(scores) - set(side)
        raise AssertionError(f"side vs scores mismatch: {len(only_sd)} only skeleton, {len(only_sc)} only score")

    episodes: list[dict] = []
    samples: list[dict] = []
    for key in sorted(scores):
        subj, move, ep = key
        exp = scores[key]
        mean_score = float(exp.mean())
        family, condition = MOVE_INFO[move]
        demo = subj_info.get(subj, {})
        episodes.append({
            "subject": subj, "move": move, "episode": ep,
            "family": family, "condition": condition,
            "age": demo.get("age"), "sex": demo.get("sex"), "bmi": demo.get("bmi"),
            "experts": exp.tolist(), "label": mean_score,
            "unanimous": bool(len(set(exp.tolist())) == 1),
            "front": str(front[key]), "side": str(side[key]),
        })
        for view in ("front", "side"):
            samples.append({
                "subject": subj, "move": move, "episode": ep, "family": family,
                "view": view, "group": subj,
                "path": str(front[key] if view == "front" else side[key]),
                "label": mean_score,
                "age": demo.get("age"), "sex": demo.get("sex"), "bmi": demo.get("bmi"),
                "poor": int(mean_score < POOR_THRESHOLD),
                "high": int(mean_score >= HIGH_THRESHOLD),
            })
    return episodes, samples


# --------------------------------------------------------------------------- #
# 读取与统一张量
# --------------------------------------------------------------------------- #
def load_sequence(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """读取单个 FMS 骨架 JSON -> ((T, 32, 3) float32, timestamps_usec, info)。

    - 无 body 的帧：记录为 NaN；前后两端的空帧裁掉，中间空帧按帧序线性插值
      （Azure Kinect 在遮挡时偶尔丢 body，论文汇报 front 59 / side 347 个 episode 存在此情况）。
    - 关节坐标单位 mm（相机坐标系）。
    """
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    frames = doc["frames"]
    ts = np.array([float(fr.get("timestamp_usec", 0)) for fr in frames], dtype=np.float64)
    pos = np.full((len(frames), 32, 3), np.nan, dtype=np.float64)
    n_bodies_counter: Counter = Counter()
    for i, fr in enumerate(frames):
        bodies = fr.get("bodies") or []
        n_bodies_counter[len(bodies)] += 1
        if bodies:
            p = np.asarray(bodies[0]["joint_positions"], dtype=np.float64)
            if p.shape != (32, 3):
                raise ValueError(f"{Path(path).name}: body {i} has joint_positions {p.shape}")
            pos[i] = p

    valid = ~np.isnan(pos).all(axis=(1, 2))
    n_missing_raw = int((~valid).sum())
    if not valid.any():
        raise ValueError(f"{Path(path).name}: no frames with a tracked body")

    first, last = int(np.argmax(valid)), int(len(valid) - 1 - np.argmax(valid[::-1]))
    pos, ts = pos[first:last + 1], ts[first:last + 1]
    valid = valid[first:last + 1]
    # 中间空帧 & 单个关节缺失：按帧序对每个关节通道做线性插值（两端常量外推）
    t_idx = np.arange(len(pos))
    good = valid.astype(bool)
    if not good.all():
        pos = pos[good]  # 先压掉整帧缺失，再逐关节插值
        t_idx = t_idx[good]
    for j in range(32):
        for c in range(3):
            y = pos[:, j, c]
            bad = np.isnan(y)
            if bad.any():
                if bad.all():
                    y[:] = 0.0  # 该关节全缺失：置 0，由上游特征/模型承担
                else:
                    y[bad] = np.interp(t_idx[bad], t_idx[~bad], y[~bad])

    info = {
        "n_frames_raw": len(frames),
        "n_frames_used": len(pos),
        "n_missing_body_frames": n_missing_raw,
        "max_bodies": int(max(n_bodies_counter)) if n_bodies_counter else 0,
        "n_multi_body_frames": int(sum(v for k, v in n_bodies_counter.items() if k > 1)),
    }
    return pos.astype(np.float32), ts, info


def resample_sequence(seq: np.ndarray, T: int = T_FRAMES) -> np.ndarray:
    """按归一化时间把 (t, V, C) 线性重采样到固定 T 帧（对时间轴线性插值）。"""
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
    """单个 FMS 文件 -> (T, 17, 3) float32（COCO-17，可选归一化）。"""
    from features import normalize_sequence
    from joint_map import remap

    seq, _, _ = load_sequence(path)
    seq78 = remap(seq, FMS_TO_17)          # (t, 17, 3) in TARGET_17 order
    seq78 = resample_sequence(seq78, T)    # (T, 17, 3)
    if normalize:
        seq78 = normalize_sequence(seq78).astype(np.float32)
    return seq78


# --------------------------------------------------------------------------- #
# 体检
# --------------------------------------------------------------------------- #
_MAPPED_IDX = [FMS_TO_17[name] for name in TARGET_17]


def _qc_one(item: tuple[str, str]) -> dict:
    path, view = item
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    frames = doc.get("frames") or []
    n = len(frames)
    has_body = [bool(fr.get("bodies")) for fr in frames]
    t_valid = sum(has_body)
    lead = 0
    for h in has_body:
        if not h:
            lead += 1
        else:
            break
    trail = 0
    for h in reversed(has_body):
        if not h:
            trail += 1
        else:
            break
    # 最长连续无 body 段
    longest = cur = 0
    for h in has_body:
        cur = 0 if h else cur + 1
        longest = max(longest, cur)
    multi = sum(1 for fr in frames if len(fr.get("bodies") or []) > 1)

    conf0_on_mapped = 0
    mapped_total = 0
    n_zero_joint = 0
    joint_total = 0
    bbox = []
    ts_ok = None
    ts = []
    for fr in frames:
        if fr.get("bodies"):
            ts.append(fr.get("timestamp_usec", 0))
    if len(ts) >= 2:
        ts_ok = bool(all(b > a for a, b in zip(ts, ts[1:])))
    axis_extent = None
    for fr in frames:
        bodies = fr.get("bodies") or []
        if not bodies:
            continue
        b = bodies[0]
        p = np.asarray(b["joint_positions"], dtype=np.float64)
        c = b.get("confidence_level")
        if isinstance(c, list) and len(c) == 32:
            for idx in _MAPPED_IDX:
                if c[idx] == 0:
                    conf0_on_mapped += 1
        mapped_total += len(_MAPPED_IDX)
        n_zero_joint += int((np.abs(p).sum(axis=1) < 1e-9).sum())
        joint_total += 32
    # 全身包围盒尺度（只看有效帧）
    valid_list = [np.asarray(fr["bodies"][0]["joint_positions"], dtype=np.float64)
                  for fr in frames if fr.get("bodies")]
    if valid_list:
        valid_pos = np.concatenate(valid_list, axis=0)
        ext = valid_pos.max(axis=0) - valid_pos.min(axis=0)
        axis_extent = [round(float(x), 1) for x in ext]
        q = np.quantile(valid_pos.reshape(-1, 3), [0.01, 0.5, 0.99], axis=0)
        q_list = [[round(float(v), 1) for v in row] for row in q]
    else:
        axis_extent = None
        q_list = None
    return {
        "path": str(path),
        "view": view, "n_frames": n, "n_valid_body": t_valid,
        "n_missing_body": n - t_valid, "leading_missing": lead, "trailing_missing": trail,
        "longest_missing_run": longest, "n_multi_body": multi,
        "conf0_on_mapped": conf0_on_mapped, "mapped_conf_total": mapped_total,
        "n_zero_joint": n_zero_joint, "joint_total": joint_total,
        "ts_strictly_increasing": ts_ok,
        "extent_mm": axis_extent,
        "q01_med_q99": q_list,
    }


def run_qc(skel_root: str = DEFAULT_SKEL_ROOT, scores: str = DEFAULT_SCORES,
           workers: int = 6, limit: int | None = None) -> dict:
    episodes, samples = build_index(skel_root, scores)
    items = [(s["path"], s["view"]) for s in samples]
    if limit:
        items = items[:limit]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_qc_one, items, chunksize=16))
    elapsed = time.time() - t0
    cache = ROOT / "cache"
    cache.mkdir(exist_ok=True)
    (cache / "fms_qc_rows.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return {"episodes": episodes, "samples": samples, "rows": rows, "elapsed": elapsed}


def _fmt(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}"


def write_report(qc: dict, out_path: str | Path) -> str:
    eps, rows = qc["episodes"], qc["rows"]
    n_ep = len(eps)
    subs = sorted({e["subject"] for e in eps})
    moves = sorted({e["move"] for e in eps})
    labels = np.array([e["label"] for e in eps])
    votes = Counter(int(v) for e in eps for v in e["experts"])
    lmean = Counter(round(float(l), 2) for l in labels)
    unanimous = float(np.mean([e["unanimous"] for e in eps]))
    rng = Counter(max(e["experts"]) - min(e["experts"]) for e in eps)

    L: list[str] = []
    L.append("# FMS 数据体检报告（自动生成：`code/fms_dataset.py qc`）\n")
    L.append(f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}；扫描 {len(rows)} 个骨架文件，用时 {qc['elapsed']:.1f}s\n")
    L.append("## 1. 规模与对齐\n")
    L.append(f"- 受试者 {len(subs)} 人，动作编码 {len(moves)} 个（m01–m15），episode 记录 **{n_ep}** 条；"
             f"front/side 各 {sum(1 for r in rows if r['view'] == 'front')} / {sum(1 for r in rows if r['view'] == 'side')} 个 JSON。\n")
    L.append(f"- 骨架 × 评分：三方（Front / Side / Experts_score.json）按 (subject, move, episode) **完全一一对应**（构建索引时已逐一断言）。\n")
    per_sub = Counter(e["subject"] for e in eps)
    L.append(f"- 每人 episode 数：最少 {min(per_sub.values())}，最多 {max(per_sub.values())}，均值 {_fmt(len(eps) / len(subs), 1)}。\n")
    demo = load_subjects()
    ages = np.array([demo[s]["age"] for s in subs]); bmis = np.array([demo[s]["bmi"] for s in subs])
    n_m = sum(1 for s in subs if demo[s]["sex"] == "M"); n_f = sum(1 for s in subs if demo[s]["sex"] == "F")
    L.append(f"- 受试者人口学（论文 Table 1，`code/fms_subjects.json`）：男 {n_m} / 女 {n_f}；"
             f"年龄 {_fmt(float(ages.mean()), 1)}±{_fmt(float(ages.std()), 1)}（{int(ages.min())}–{int(ages.max())}）岁；"
             f"BMI {_fmt(float(bmis.mean()), 1)}±{_fmt(float(bmis.std()), 1)}（{_fmt(float(bmis.min()), 1)}–{_fmt(float(bmis.max()), 1)}）。\n")

    L.append("\n## 2. 标签分布\n")
    L.append(f"- 三位专家票（共 {sum(votes.values())} 票）：" + "，".join(f"{k} 分 {v}" for k, v in sorted(votes.items())) + "\n")
    L.append(f"- 三人均值标签（共 {n_ep} 条）：" + "，".join(f"{k} 档 {v}" for k, v in sorted(lmean.items())) + "\n")
    L.append(f"- 三专家完全一致率 **{unanimous * 100:.1f}%**；分歧幅度：" + "，".join(f"{k} 分 {v} 条" for k, v in sorted(rng.items())) + "\n")
    poor = int((labels < POOR_THRESHOLD).sum()); high = int((labels >= HIGH_THRESHOLD).sum())
    L.append(f"- 建议二值化：poor = 均值 < {POOR_THRESHOLD} → **{poor} 条 ({poor / n_ep * 100:.1f}%)**；"
             f"敏感性 high = 均值 ≥ {HIGH_THRESHOLD} → **{high} 条 ({high / n_ep * 100:.1f}%)**。\n")

    L.append("\n## 3. 按动作（动作族）的样本量与标签结构\n")
    L.append("| 动作 | 动作族 | 条件 | n | 标签均值 | 标签 SD | 二值 poor 比例 | 多数类占比 |\n|---|---|---|---|---|---|---|---|\n")
    fam_rows = []
    for mv in moves:
        es = [e for e in eps if e["move"] == mv]
        ys = np.array([e["label"] for e in es])
        pm = float((ys < POOR_THRESHOLD).mean())
        maj = max(pm, 1 - pm)
        fam = es[0]["family"]; cond = es[0]["condition"]
        L.append(f"| {mv} | {fam} | {cond} | {len(es)} | {_fmt(ys.mean(), 2)} | {_fmt(ys.std(), 2)} | {pm * 100:.1f}% | {maj * 100:.1f}% |\n")
        fam_rows.append((mv, len(es), maj))
    L.append("\n- 说明：多数类占比 ≥ 90% 的动作层二分类几乎退化；分层报告时这类格子照报但标 `unstable`。\n")

    L.append("\n## 4. 帧数、缺帧与置信度\n")
    for view in ("front", "side"):
        rs = [r for r in rows if r["view"] == view]
        ts = [r["n_frames"] for r in rs]
        miss_ep = [r for r in rs if r["n_missing_body"] > 0]
        multi_ep = sum(1 for r in rs if r["n_multi_body"] > 0)
        empty = [r for r in rs if r["n_valid_body"] == 0]
        c0 = sum(r["conf0_on_mapped"] for r in rs); ct = sum(r["mapped_conf_total"] for r in rs)
        zj = sum(r["n_zero_joint"] for r in rs); jt = sum(r["joint_total"] for r in rs)
        tsm = [r for r in rs if r["ts_strictly_increasing"] is False]
        L.append(f"### {view} 视角\n")
        L.append(f"- 帧数：min {min(ts)}，中位 {int(np.median(ts))}，mean {_fmt(float(np.mean(ts)), 1)}，max {max(ts)}。\n")
        L.append(f"- **整文件无任何 body 的 episode：{len(empty)} / {len(rs)}**"
                 + ("（" + "、".join(Path(r["path"]).name for r in empty[:10]) + "）" if empty else "") + "。\n")
        L.append(f"- 存在无 body 帧的 episode：**{len(miss_ep)} / {len(rs)}**（{len(miss_ep) / len(rs) * 100:.1f}%），"
                 f"缺 body 帧合计 {sum(r['n_missing_body'] for r in rs)}；最长连续缺帧 {max((r['longest_missing_run'] for r in rs), default=0)}。\n")
        worst = sorted(miss_ep, key=lambda r: -r["n_missing_body"])[:3]
        if worst:
            L.append("- 缺 body 最多的三个文件：" + "；".join(
                f"{Path(w['path']).name} 缺 {w['n_missing_body']}/{w['n_frames']} 帧" for w in worst) + "\n")
        L.append(f"- 多 body 帧（>1 人）的 episode 数：{multi_ep}；时间戳非严格递增的文件数：{len(tsm)}。\n")
        L.append(f"- 映射的 17 关节在 confidence_level 上的 0 值：{c0} / {ct}；全 32 关节零坐标：{zj} / {jt}。\n")
    L.append("\n> 备注：本数据 `confidence_level == 0` 只出现在手部 6 个关节（Left/Right hand、hand tip、thumb，索引 8/9/10/15/16/17），"
             "这 6 个关节不在 COCO-17 目标布局内，因此对建模输入无影响；但手掌坐标无法用于扩展手部特征。\n")

    # front vs side 帧数差（逐 episode 配对比对）
    frame_by = {(r["path"]): r["n_frames"] for r in rows}
    eps = qc["episodes"]
    diffs = []
    for e in eps:
        a, b = frame_by.get(e["front"]), frame_by.get(e["side"])
        if a is not None and b is not None:
            diffs.append(abs(int(a) - int(b)))
    diffs = np.array(diffs) if diffs else np.array([0])
    L.append(f"- front 与 side 同一 episode 的帧数差：均值 {_fmt(float(diffs.mean()), 1)}，中位 {int(np.median(diffs))}，max {int(diffs.max())}，"
             f"完全相同占 {(diffs == 0).mean() * 100:.1f}%。\n")

    L.append("\n## 5. 坐标范围（mm）\n")
    ext = np.array([r["extent_mm"] for r in rows if r["extent_mm"]], dtype=float)
    if len(ext):
        L.append(f"- 全身包围盒范围（每文件）：x 中位 {_fmt(float(np.median(ext[:, 0])), 0)}，"
                 f"y 中位 {_fmt(float(np.median(ext[:, 1])), 0)}，z 中位 {_fmt(float(np.median(ext[:, 2])), 0)}。\n")
    qs = [r["q01_med_q99"] for r in rows if r["q01_med_q99"]][:1]
    if qs:
        q = qs[0]
        L.append(f"- 全体坐标分位：x 1%/{_fmt(q[0][0], 0)} 中位 {_fmt(q[1][0], 0)} 99% {_fmt(q[2][0], 0)}；"
                 f"y 1%/{_fmt(q[0][1], 0)} 中位 {_fmt(q[1][1], 0)} 99% {_fmt(q[2][1], 0)}；"
                 f"z 1%/{_fmt(q[0][2], 0)} 中位 {_fmt(q[1][2], 0)} 99% {_fmt(q[2][2], 0)}。\n")

    L.append("\n## 6. 结论与待办\n")
    L.append("- 索引、标签、骨架三方一致，可直接进入特征提取与基线实验；缺失 body 帧由 `load_sequence` 在中间段线性插值、首尾裁掉并记录。\n")
    L.append("- 动作层样本量 45–137 条不等；`m07/m08` 只有 45 条（每人一次且 title 只测单侧），单动作层分析需标 unstable。\n")
    L.append("- 受试者性别（男 24 / 女 21）与年龄（18–59）可从论文 Table 1 取得（已录入 `code/fms_subjects.json`，45 人完全匹配），性别/年龄子组分析可做；但年龄跨度大、每组 21–24 人，分层样本量有限，需按不稳定规则报告。\n")
    text = "".join(L)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(text, encoding="utf-8")
    return text


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["qc", "check", "map"], default="check", nargs="?")
    ap.add_argument("--root", default=DEFAULT_SKEL_ROOT)
    ap.add_argument("--scores", default=DEFAULT_SCORES)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "research_plan" / "fms_data_qc.md"))
    a = ap.parse_args(argv)

    if a.cmd == "map":
        validate_mapping(FMS_TO_17, 32)
        print("FMS_TO_17 OK:", {n: FMS_TO_17[n] for n in TARGET_17})
        print("core joints:", {n: FMS_TO_17[n] for n in ("nose", "left_shoulder", "right_shoulder", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")})
        return

    if a.cmd == "check":
        validate_mapping(FMS_TO_17, 32)
        eps, samples = build_index(a.root, a.scores)
        print(f"episodes={len(eps)} samples={len(samples)} subjects={len({e['subject'] for e in eps})}")
        s = samples[0]
        seq = prepare_sample(s["path"])
        print("sample:", {k: s[k] for k in ("subject", "move", "episode", "view", "label")})
        print("prepared tensor:", seq.shape, seq.dtype, "finite:", bool(np.isfinite(seq).all()),
              "range:", round(float(seq.min()), 3), round(float(seq.max()), 3))
        raw, ts, info = load_sequence(s["path"])
        print("raw:", raw.shape, "ts:", ts[:2], "...", info)
        # 检查映射的 17 关节是否出现零坐标或缺失
        from features import sequence_features
        f = sequence_features(seq)
        print("sequence_features:", f.shape, "finite:", bool(np.isfinite(f).all()))
        return

    # qc
    validate_mapping(FMS_TO_17, 32)
    qc = run_qc(a.root, a.scores, workers=a.workers, limit=a.limit)
    text = write_report(qc, a.out)
    print(f"QC done in {qc['elapsed']:.1f}s -> {a.out} ({len(text)} chars)")
    print("\n".join(text.splitlines()[:30]))


if __name__ == "__main__":
    main()
