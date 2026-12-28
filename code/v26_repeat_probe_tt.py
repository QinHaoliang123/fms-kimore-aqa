# -*- coding: utf-8 -*-
"""补充材料 Table S21 的重复级敏感性检查（长预算 Temporal Transformer 版）。

长预算 FMS-front 的 20 个 checkpoint（results/deep_long/long60），整条 64 帧 vs 相位切片
（每次重复重采样 64 帧）聚合 vs 等分 5 段聚合。输出 results/v26_repeat_probe_tt.json，
其中按 20 个 checkpoint 汇总；Table S21 使用的是其中 seeds 0-4（Table 5 的五个模型），
数值由 code/v26_s21_stats.py 从归档的逐条预测重算。
数据路径通过环境变量 KIMORE_ROOT 指定（默认 data/kimore/Kimore）。
"""
from __future__ import annotations
import os, json, sys, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import hilbert
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kimore_dataset as K
from features import normalize_sequence

KROOT = os.environ.get("KIMORE_ROOT", "data/kimore/Kimore")
CKPT = Path(__file__).resolve().parent.parent / "results" / "deep_long" / "long60"
CACHE = Path(__file__).resolve().parent.parent / "cache"
OUT = Path(__file__).resolve().parent.parent / "results" / "v26_repeat_probe_tt.json"
SEEDS = list(range(20))
T = 64


def phase_signal(seq17):
    Tn = len(seq17); X = seq17[:, 5:17, :].reshape(Tn, -1).astype(float)
    X = X - X.mean(0); X = gaussian_filter1d(X, 5, axis=0)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    best = None
    for k in range(min(3, Vt.shape[0])):
        sig = U[:, k] * S[k]; z = sig - sig.mean()
        ac = np.correlate(z, z, "full") / (np.sum(z ** 2) + 1e-12); ac = ac[Tn-1:]
        lo, hi = int(Tn*0.08), int(Tn*0.45)
        if hi <= lo + 2: continue
        seg = ac[lo:hi]
        idx = np.where((seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:]))[0] + lo + 1
        if len(idx) == 0: continue
        lag = int(idx[np.argmax(ac[idx])]); h = float(ac[lag])
        if best is None or h > best[2]: best = (sig, lag, h)
    return best


def segments(seq17):
    Tn = len(seq17); b = phase_signal(seq17)
    if b is None: return None
    sig, lag, h = b
    z = gaussian_filter1d(sig, 8.0)
    z = z - gaussian_filter1d(z, float(max(3, int(1.5*lag)))); z = z - z.mean()
    ph = np.unwrap(np.angle(hilbert(z)))
    first = np.ceil((ph[0] + 1e-9)/(2*np.pi))*2*np.pi
    levels = np.arange(first, ph[-1], 2*np.pi)
    if len(levels) < 2: return None
    cuts = sorted(set(int(np.argmin(np.abs(ph-l))) for l in levels))
    segs = [(cuts[i], cuts[i+1]) for i in range(len(cuts)-1)]
    segs = [(a, b_) for a, b_ in segs if 0.45*lag <= b_-a <= 1.6*lag]
    if not segs: return None
    return dict(lag=lag, h=h, segs=segs)


def prep(seq17):
    from kimore_dataset import resample_sequence
    return normalize_sequence(resample_sequence(seq17, T)).astype(np.float32)


def build():
    recs, _, _ = K.build_index(KROOT)
    feat = np.load(CACHE / "kimore_features_v1.npz", allow_pickle=True)
    assert [r["subject"] for r in recs] == list(feat["subject"])
    seg_list, seg_owner, rand_list, rnd_owner = [], [], [], []
    info = []
    for i, r in enumerate(recs):
        seq, _, _ = K.load_sequence(r["path"])
        s17 = K.remap(seq, K.KIMORE_TO_17, allow_duplicates_from=K.KIMORE_FACE_IMPUTED)
        out = segments(s17)
        if out is None:
            info.append(dict(ok=False, R=0)); continue
        ss = out["segs"]; lens = np.array([b-a for a, b in ss])
        for a, b in ss:
            seg_list.append(prep(s17[a:b])); seg_owner.append(i)
        edges = np.linspace(0, len(s17), 6).astype(int)
        for j in range(5):
            rand_list.append(prep(s17[edges[j]:edges[j+1]])); rnd_owner.append(i)
        info.append(dict(ok=True, R=len(ss), lag=out["lag"], h=out["h"],
                         cv=float(lens.std()/max(lens.mean(), 1e-9)),
                         cover=float(lens.sum()/len(s17))))
    segs = np.stack(seg_list).astype(np.float32); seg_owner = np.array(seg_owner)
    rnds = np.stack(rand_list).astype(np.float32); rnd_owner = np.array(rnd_owner)
    np.savez_compressed(CACHE / "v26_phase_segs.npz", segs=segs, seg_owner=seg_owner,
                        rnds=rnds, rnd_owner=rnd_owner)
    return recs, feat, info, segs, seg_owner, rnds, rnd_owner


def main():
    t0 = time.time()
    recs, feat, info, segs, seg_owner, rnds, rnd_owner = build()
    y = feat["label"].astype(float); n = len(recs)
    Rarr = np.array([d["R"] for d in info]); cv = np.array([d.get("cv", 9.9) for d in info])
    cov = np.array([d.get("cover", 0) for d in info])
    ok = (Rarr >= 3) & (Rarr <= 7) & (cv < 0.45) & (cov > 0.55)
    strict = (Rarr >= 4) & (Rarr <= 6) & (cv < 0.45) & (cov > 0.55)
    print("records", n, "ok", int(ok.sum()), "strict", int(strict.sum()), "seg arrays", segs.shape)

    import torch, run_deep
    Xw = np.load(CACHE / "kimore_seq_v1.npy").astype(np.float32)

    def agg(model, arr, owner):
        p = []
        with torch.no_grad():
            for i in range(0, len(arr), 512):
                p.append(model(torch.from_numpy(arr[i:i+512])).numpy())
        p = np.concatenate(p)
        out = np.full(n, np.nan)
        for i in np.unique(owner):
            out[i] = p[owner == i].mean()
        return out

    PW, PS, PR = [], [], []
    for s in SEEDS:
        m = run_deep.build_model("tt")
        sd = torch.load(CKPT / f"ckpt_tt_fms_front_s{s}.pt", map_location="cpu", weights_only=False)
        m.load_state_dict(sd["state_dict"]); m.eval()
        with torch.no_grad():
            pw = m(torch.from_numpy(Xw)).numpy()
        PW.append(pw); PS.append(agg(m, segs, seg_owner)); PR.append(agg(m, rnds, rnd_owner))
        if s == 0: print("first ckpt done %.0fs" % (time.time()-t0))
    PW = np.stack(PW); PS = np.stack(PS); PR = np.stack(PR)
    np.savez(CACHE / "v26_tt_preds.npz", PW=PW, PS=PS, PR=PR, ok=ok, strict=strict, y=y)
    np.savez(OUT.parent / "v26_repeat_probe_tt_preds.npz", PW=PW, PS=PS, PR=PR, ok=ok, strict=strict, y=y)

    def rho(P, sel, avg=True):
        if avg:
            p = np.nanmean(P[:, sel], axis=0); return float(spearmanr(p, y[sel]).statistic)
        return float(np.mean([spearmanr(P[s, sel], y[sel]).statistic for s in range(len(SEEDS))]))

    res = dict(seeds=len(SEEDS), n=int(n), n_ok=int(ok.sum()), n_strict=int(strict.sum()))
    for name, sel in [("all", np.ones(n, bool)), ("ok", ok), ("strict", strict)]:
        res[f"whole_{name}"] = rho(PW, sel, avg=False)
        res[f"whole_{name}_seedavg"] = rho(PW, sel, avg=True)
        res[f"phase_{name}"] = rho(PS, sel, avg=False)
        res[f"phase_{name}_seedavg"] = rho(PS, sel, avg=True)
        res[f"rand5_{name}"] = rho(PR, sel, avg=False)
        res[f"rand5_{name}_seedavg"] = rho(PR, sel, avg=True)

    # paired bootstrap on ok subset (seed-averaged predictions)
    rng = np.random.RandomState(0); sel = ok; idx = np.where(sel)[0]
    pw = np.nanmean(PW[:, sel], 0); ps = np.nanmean(PS[:, sel], 0); valid = np.isfinite(ps)
    ys, pw, ps = y[sel][valid], pw[valid], ps[valid]
    d = []
    for _ in range(5000):
        b = rng.randint(0, len(ys), len(ys))
        d.append(spearmanr(pw[b], ys[b]).statistic - spearmanr(ps[b], ys[b]).statistic)
    d = np.array(d)
    res["delta_whole_minus_phase_ok"] = float(spearmanr(pw, ys).statistic - spearmanr(ps, ys).statistic)
    res["delta_ci95"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]

    # per-exercise phase rho on ok
    ex = np.array([r["exercise"] for r in recs])
    res["by_exercise"] = {}
    for e in ["Es1", "Es2", "Es3", "Es4", "Es5"]:
        m = ok & (ex == e)
        if m.sum() < 10: continue
        res["by_exercise"][e] = dict(n=int(m.sum()),
                                     whole=float(spearmanr(np.nanmean(PW[:, m], 0), y[m]).statistic),
                                     phase=float(spearmanr(np.nanmean(PS[:, m], 0), y[m]).statistic))
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
