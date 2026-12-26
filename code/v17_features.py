"""v0.17 feature variants (review M2/M9).

Builds, from the cached 64-frame sequences, four feature variants plus two
sensor-signal diagnostics:

  orig184      the published 184-dim vector (per-frame scaling, 3 dynamic dims) - rebuilt to verify
  seg184       same layout, but a single segment-level scale replaces the per-frame scale
  noenergy181  orig184 with the three dynamic dims removed (153 + 16 + 12)
  shape28      angle statistics (16) + bilateral symmetry (12) only
  smooth184    orig184 computed on 3-point moving-average smoothed coordinates (sensor-noise control)

Diagnostics per recording: jitter index = mean||2nd diff|| / mean||1st diff|| of the
segment-normalised sequence, and mean CV over time of five tracked bone lengths.

Outputs:
  cache/fms_featvars_v17.npz, cache/kimore_featvars_v17.npz
  results/v17_sensor_diag.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache"
RES = ROOT / "results"


def normalize_segment(seq) -> np.ndarray:
    seq = np.asarray(seq, dtype=float)
    x = seq - seq.mean(axis=1, keepdims=True)
    d = np.linalg.norm(x, axis=-1)
    scale = float(np.median(d))
    return x / max(scale, 1e-6)


def _stats_and_dyn(x):
    t, v, _ = x.shape
    stats = np.concatenate([
        x.mean(axis=0).ravel(), x.std(axis=0).ravel(),
        (x.max(axis=0) - x.min(axis=0)).ravel(),
    ])
    if t > 1:
        speed = np.linalg.norm(np.diff(x, axis=0), axis=-1)
        energy = speed.mean(axis=1)
        dyn = np.array([energy.mean(), energy.std(), float(t)])
    else:
        dyn = np.array([0.0, 0.0, 1.0])
    return stats, dyn


def feats_seg184(seq) -> np.ndarray:
    x = normalize_segment(seq)
    stats, dyn = _stats_and_dyn(x)
    ang = F.joint_angles(seq)
    ang_stats = np.concatenate([ang.mean(axis=0), ang.std(axis=0)])
    sym = F.symmetry_features(seq)
    return np.concatenate([stats, dyn, ang_stats, sym])


def smooth_seq(seq, k: int = 3) -> np.ndarray:
    x = np.asarray(seq, dtype=float)
    pad = k // 2
    xp = np.pad(x, ((pad, pad), (0, 0), (0, 0)), mode="edge")
    out = np.zeros_like(x)
    for i in range(k):
        out += xp[i:i + x.shape[0]]
    return out / k


def diagnostics(seq) -> dict:
    x = normalize_segment(seq)
    d1 = np.linalg.norm(np.diff(x, axis=0), axis=-1).mean()
    d2 = np.linalg.norm(np.diff(x, n=2, axis=0), axis=-1).mean()
    jitter = float(d2 / max(d1, 1e-9))
    bones = [(5, 11), (6, 12), (5, 7), (6, 8), (11, 13), (12, 14), (13, 15), (14, 16)]
    cvs = []
    for a, b in bones:
        L = np.linalg.norm(seq[:, a, :] - seq[:, b, :], axis=-1)
        cvs.append(float(L.std() / max(L.mean(), 1e-9)))
    return {"jitter": jitter, "bone_cv": float(np.mean(cvs)),
            "energy": float(d1)}


def build(key: str, seq_path: Path):
    seqs = np.load(seq_path, mmap_mode="r")
    n = seqs.shape[0]
    out = {k: np.zeros((n, d), dtype=np.float32)
           for k, d in [("orig184", 184), ("seg184", 184), ("noenergy181", 181),
                        ("shape28", 28), ("smooth184", 184)]}
    diag = []
    for i in range(n):
        s = np.asarray(seqs[i], dtype=float)
        o = F.sequence_features(s)
        seg = feats_seg184(s)
        sm = F.sequence_features(smooth_seq(s))
        out["orig184"][i] = o
        out["seg184"][i] = seg
        out["noenergy181"][i] = np.concatenate([o[:153], o[156:]])
        out["shape28"][i] = o[156:]
        out["smooth184"][i] = sm
        diag.append(diagnostics(s))
        if (i + 1) % 400 == 0:
            print(key, i + 1, "/", n, flush=True)
    np.savez_compressed(CACHE / f"{key}_featvars_v17.npz", **out)
    with open(RES / f"v17_diag_{key}.json", "w", encoding="utf-8") as f:
        json.dump(diag, f)
    return diag


def main():
    # verify orig184 rebuild against published cache
    pub = np.load(CACHE / "kimore_features_v1.npz", allow_pickle=True)
    dm = build("kimore", CACHE / "kimore_seq_v1.npy")
    d = np.load(CACHE / "kimore_featvars_v17.npz")
    diff = np.abs(d["orig184"] - pub["X"].astype(np.float32)).max()
    print("kimore orig184 max abs diff vs published:", diff)
    df = build("fms", CACHE / "fms_seq_v1.npy")
    pubf = np.load(CACHE / "fms_features_v1.npz", allow_pickle=True)
    d = np.load(CACHE / "fms_featvars_v17.npz")
    ok = pubf["ok"]
    print("fms orig184 max abs diff vs published:",
          np.nanmax(np.abs(d["orig184"][ok] - pubf["X"][ok].astype(np.float32))))

    # summary of diagnostics
    summary = {}
    fm = np.load(CACHE / "fms_seq_meta.npz", allow_pickle=True)
    km = np.load(CACHE / "kimore_seq_meta.npz", allow_pickle=True)
    for tag, diag, mask in [
        ("fms_front", df, ok & (fm["view"] == "front")),
        ("fms_side", df, ok & (fm["view"] == "side")),
        ("kimore", dm, np.ones(len(dm), bool) & np.load(CACHE / "kimore_features_v1.npz", allow_pickle=True)["ok"]),
    ]:
        sel = [diag[i] for i in np.where(mask)[0]]
        row = {}
        for k in ("jitter", "bone_cv", "energy"):
            v = np.array([x[k] for x in sel])
            row[k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)),
                      "median": float(np.median(v)), "q10": float(np.percentile(v, 10)),
                      "q90": float(np.percentile(v, 90))}
        row["n"] = int(len(sel))
        summary[tag] = row
    (RES / "v17_sensor_diag.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
