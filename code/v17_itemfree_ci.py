"""Subject-level bootstrap CIs for the item-free transfer cells (M1 follow-up)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_core as ec
from sklearn.ensemble import HistGradientBoostingRegressor

RES = ec.RESULTS
src = json.load(open(RES / "v17_itemfree.json"))
names = ["fms_front", "fms_side", "kimore"]
ds = {n: ec.load_dataset(n) for n in names}
def center(y, item):
    out = np.empty_like(y)
    for it in np.unique(item):
        m = item == it; out[m] = y[m] - y[m].mean()
    return out
out = {}
rng = np.random.default_rng(20261226)
for s in names:
    for t in names:
        if s == t: continue
        cfg = src["cfg"][s]
        d, tg = ds[s], ds[t]
        m = HistGradientBoostingRegressor(random_state=0, **cfg).fit(d["X"], center(d["y"], d["item"]) / d["scale"])
        p = m.predict(tg["X"])
        yt = center(tg["y"], tg["item"]); g = tg["g"]
        subs = np.array(sorted(set(g.tolist()))); idx = {x: np.where(g == x)[0] for x in subs}
        point = float(spearmanr(yt, p).statistic)
        boots = []
        for b in range(2000):
            pick = rng.choice(subs, len(subs), replace=True)
            ii = np.concatenate([idx[x] for x in pick])
            if np.ptp(yt[ii]) == 0: continue
            boots.append(spearmanr(yt[ii], p[ii]).statistic)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[f"{s}->{t}"] = {"rho": point, "ci": [float(lo), float(hi)]}
        print(f"{s}->{t}: {point:+.3f} [{lo:+.3f}, {hi:+.3f}]", flush=True)
json.dump(out, open(RES / "v17_itemfree_ci.json", "w"), indent=1)
