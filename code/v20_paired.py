"""Paired contrasts for the k = 5 HistGBR references (draw + subject-cluster bootstrap)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_core as ec

RES = ec.RESULTS
def rho_boot(y, p):
    return float(spearmanr(y, p).statistic)

kd = ec.load_dataset("kimore")
y, g = kd["y"], kd["g"]
subs = np.array(sorted(set(g.tolist())))
sub_idx = {s: np.where(g == s)[0] for s in subs}
deep = np.load(RES / "v20_e3_preds.npz"); hist = np.load(RES / "v17_histgb_preds.npz")
REG = ["none", "linear", "adapter", "lora", "full", "kshot", "joint", "jointw"]
out = {}
for k in [1, 3, 5]:
    P, T = {}, {}
    for d in range(20):
        T[d] = deep[f"tem_{k}_{d}"]
        for r in REG:
            src = deep if r in REG[:5] else hist
            P[(r, d)] = np.asarray(src[f"{r}_{k}_{d}"], float)
    per = {r: np.array([rho_boot(y[T[d]], P[(r, d)]) for d in range(20)]) for r in REG}
    res = {}
    pairs = [("kshot", r) for r in REG if r not in ("kshot", "jointw")] + [("joint", "none"), ("jointw", "none")]
    rng = np.random.default_rng(123)
    for a, b in pairs:
        diff = per[a] - per[b]
        bs = rng.choice(diff, (20000, 20), replace=True).mean(1)
        ci_draw = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        res[f"{a}_vs_{b}"] = {"mean": float(diff.mean()), "draw_ci": ci_draw,
                              "n_higher": int((diff > 0).sum())}
        if k == 5:
            cl = []
            rng2 = np.random.default_rng(99)
            for it in range(1000):
                w = rng2.multinomial(len(subs), np.full(len(subs), 1.0 / len(subs)))
                wmap = {s: int(w[i]) for i, s in enumerate(subs)}
                vals = []
                for d in range(20):
                    t = T[d]; ts = sorted(set(g[t].tolist())); parts = []
                    for s in ts:
                        if wmap[s] > 0:
                            parts.extend([sub_idx[s]] * wmap[s])
                    if not parts: continue
                    ii = np.concatenate(parts)
                    if np.ptp(y[ii]) == 0: continue
                    pos = np.searchsorted(t, ii)
                    vals.append(rho_boot(y[ii], P[(a, d)][pos]) - rho_boot(y[ii], P[(b, d)][pos]))
                if vals: cl.append(np.mean(vals))
            res[f"{a}_vs_{b}"]["cluster_ci"] = [float(np.percentile(cl, 2.5)), float(np.percentile(cl, 97.5))]
    out[str(k)] = res
    print("k", k)
    for kk, vv in res.items():
        s = f"  {kk:18s} {vv['mean']:+.3f} draw[{vv['draw_ci'][0]:+.3f},{vv['draw_ci'][1]:+.3f}] hi {vv['n_higher']}/20"
        if "cluster_ci" in vv:
            s += f" cluster[{vv['cluster_ci'][0]:+.3f},{vv['cluster_ci'][1]:+.3f}]"
        print(s)
json.dump(out, open(RES / "v20_paired.json", "w"), indent=1)
