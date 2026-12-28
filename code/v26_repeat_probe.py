# -*- coding: utf-8 -*-
"""补充材料 Table S21 的重复级敏感性检查（Feature + HistGBR 版）。

每条 KIMORE 录像按检测到的运动相位切成单次重复，逐段重采样到 64 帧并用同一个模型打分，
再取段均值；对照为整条 64 帧与等分 5 段。输出 results/v26_repeat_probe.json。
Table S21 中报告的数值（含自助区间）由 code/v26_s21_stats.py 从归档的逐条预测重算；
长预算 Temporal Transformer 的版本见 code/v26_repeat_probe_tt.py。
数据路径通过环境变量 KIMORE_ROOT 指定（默认 data/kimore/Kimore）。
"""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import hilbert
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
import kimore_dataset as K
import features as F

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache"
RES = ROOT / "results"
KROOT = os.environ.get("KIMORE_ROOT", "data/kimore/Kimore")
SEEDS = list(range(5))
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


def feats(seq17):
    return F.sequence_features(K.resample_sequence(seq17, T))


def main():
    t0 = time.time()
    fms = np.load(CACHE / "fms_features_v1.npz", allow_pickle=True)
    m = fms["ok"] & (fms["view"] == "front")
    Xf = fms["X"][m].astype(np.float32); yf = fms["label"][m].astype(float)
    km = np.load(CACHE / "kimore_features_v1.npz", allow_pickle=True)
    Xk = km["X"]; yk = km["label"].astype(float)

    recs, _, _ = K.build_index(KROOT)
    assert [r["subject"] for r in recs] == list(km["subject"])

    # fit models
    models = []
    for s in SEEDS:
        mdl = HistGradientBoostingRegressor(random_state=s).fit(Xf, yf)
        models.append(mdl)

    def pred(X):
        X = np.atleast_2d(X).astype(np.float32)
        P = np.stack([mdl.predict(X) for mdl in models])  # (S, n)
        return P

    # 1) whole-record baseline
    Pk = pred(Xk)  # (S, 386)
    rho_whole = float(np.mean([spearmanr(Pk[i], yk).statistic for i in range(len(SEEDS))]))

    # 2) per-record segmentation & features
    seg_info = []
    feat_seg = []      # list over records: (R,184)
    feat_rand5 = []    # random/equal 5-way
    for r in recs:
        seq, _, _ = K.load_sequence(r["path"])
        s17 = K.remap(seq, K.KIMORE_TO_17, allow_duplicates_from=K.KIMORE_FACE_IMPUTED)
        out = segments(s17)
        if out is None or not out["segs"]:
            seg_info.append(dict(ok=False, R=0)); feat_seg.append(None); feat_rand5.append(None); continue
        segs = out["segs"]; lens = np.array([b-a for a, b in segs])
        fs = np.stack([feats(s17[a:b]) for a, b in segs])
        # equal 5-way
        edges = np.linspace(0, len(s17), 6).astype(int)
        fr = np.stack([feats(s17[edges[j]:edges[j+1]]) for j in range(5)])
        seg_info.append(dict(ok=True, R=len(segs), lag=out["lag"], h=out["h"],
                             cv=float(lens.std()/max(lens.mean(), 1e-9)),
                             cover=float(lens.sum()/len(s17)), lens=lens.tolist()))
        feat_seg.append(fs); feat_rand5.append(fr)
    print("segmented in %.1fs" % (time.time()-t0))

    def agg_rho(feat_list, sel):
        """sel: bool mask over records; aggregate segment predictions per record"""
        preds = []
        for i in range(len(recs)):
            if not sel[i]: continue
            fs = feat_list[i]
            if fs is None: preds.append(np.full(len(SEEDS), np.nan)); continue
            P = pred(fs)  # (S, R)
            preds.append(P.mean(axis=1))
        Pr = np.stack(preds)  # (n_sel, S)
        ys = yk[sel]
        return float(np.mean([spearmanr(Pr[:, j], ys).statistic for j in range(len(SEEDS))])), int(sel.sum())

    Rarr = np.array([d["R"] for d in seg_info])
    cvar = np.array([d.get("cv", 9.9) for d in seg_info])
    cov = np.array([d.get("cover", 0) for d in seg_info])
    ok = (Rarr >= 3) & (Rarr <= 7) & (cvar < 0.45) & (cov > 0.55)
    strict = (Rarr >= 4) & (Rarr <= 6) & (cvar < 0.45) & (cov > 0.55)

    res = {"rho_whole": rho_whole,
           "rho_phase_all": agg_rho(feat_seg, np.ones(len(recs), bool))[0],
           "rho_phase_ok": agg_rho(feat_seg, ok),
           "rho_phase_strict": agg_rho(feat_seg, strict),
           "rho_rand5_all": agg_rho(feat_rand5, np.ones(len(recs), bool))[0],
           "rho_rand5_ok": agg_rho(feat_rand5, ok),
           "n_ok": int(ok.sum()), "n_strict": int(strict.sum())}

    # subset baselines on the same records
    for name, sel in [("ok", ok), ("strict", strict)]:
        ys = yk[sel]; Pr = Pk[:, sel]
        res[f"rho_whole_{name}"] = float(np.mean([spearmanr(Pr[j], ys).statistic for j in range(len(SEEDS))]))
    # distribution of R per exercise
    from collections import Counter
    res["R_by_ex"] = {es: {int(k): int(v) for k, v in Counter(Rarr[[i for i, r in enumerate(recs) if r["exercise"] == es]]).items()} for es in ["Es1","Es2","Es3","Es4","Es5"]}
    res["seg_R_hist"] = {int(k): int(v) for k, v in Counter(Rarr.tolist()).items()}

    # paired bootstrap of delta rho on the ok subset (record-level resampling)
    rng = np.random.RandomState(0)
    ys = yk[ok]
    idx = np.where(ok)[0]
    Pw = Pk[:, ok].mean(axis=0)   # seeded-avg whole predictions
    # rebuild phase aggregate predictions
    ppr = np.full(len(idx), np.nan)
    for j, i in enumerate(idx):
        fs = feat_seg[i]
        if fs is None: continue
        ppr[j] = pred(fs).mean(axis=1).mean()
    valid = np.isfinite(ppr)
    ys, Pw, ppr = ys[valid], Pw[valid], ppr[valid]
    r_w = spearmanr(Pw, ys).statistic; r_p = spearmanr(ppr, ys).statistic
    d = []
    for _ in range(5000):
        b = rng.randint(0, len(ys), len(ys))
        d.append(spearmanr(Pw[b], ys[b]).statistic - spearmanr(ppr[b], ys[b]).statistic)
    d = np.array(d)
    res["rho_whole_ok_seedavg"] = float(r_w); res["rho_phase_ok_seedavg"] = float(r_p)
    res["delta_whole_minus_phase"] = float(r_w - r_p)
    res["delta_ci95"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    res["n_boot"] = int(valid.sum())
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}, indent=1, default=float))
    print("R hist", res["seg_R_hist"])
    # save per-record predictions (seed-averaged) for later CIs
    pw = Pk.mean(axis=0)
    pp = np.array([pred(feat_seg[i]).mean(axis=1).mean() if feat_seg[i] is not None else np.nan for i in range(len(recs))])
    prr = np.array([pred(feat_rand5[i]).mean(axis=1).mean() if feat_rand5[i] is not None else np.nan for i in range(len(recs))])
    np.savez(RES / "v26_repeat_probe_histgb_preds.npz", pw=pw, pp=pp, pr=prr, y=yk, ok=ok, strict=strict)
    (RES / "v26_repeat_probe.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    np.save(RES / "v26_repeat_probe_qc.npy", np.stack([Rarr, cvar, cov], axis=1))


if __name__ == "__main__":
    main()
