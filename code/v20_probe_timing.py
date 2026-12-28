"""Wall-clock timing of the tuned linear probe (65 parameters) on one CPU core.

Re-runs probe_tuned (code/v20_e3_long.py) for the 60 (k, draw) cells with the
20 long-budget source pools and records seconds per fit, so the fit-time entry
of Table 8 and the range quoted in Section 3.4 are traceable to a result file.
Writes results/v20_probe_timing.json.
"""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
import v20_e3_long as v

v.CACHE = Path("C:/Users/Lenovo/WorkBuddy/2026-12-24-01-01-32/cache")
import run_deep

kd = run_deep.load_seq_ds("kimore")
y01, g = kd["y"] / 50.0, kd["g"]
z = np.load(RES / "v20_tt_pool.npz")
pool = z["pool"]
out = {}
for k in v.KS:
    secs = []
    for d in v.DRAWS:
        trm, tem, _ = v.draw_split(g, k, d)
        t0 = time.perf_counter()
        v.probe_tuned(pool[d].astype(float), y01, g, trm, tem, k, d)
        secs.append(time.perf_counter() - t0)
    out[str(k)] = {"secs": [round(s, 4) for s in secs],
                   "median": round(float(np.median(secs)), 3),
                   "min": round(float(np.min(secs)), 3),
                   "max": round(float(np.max(secs)), 3)}
    print("k", k, out[str(k)]["median"], out[str(k)]["min"], out[str(k)]["max"], flush=True)
allsec = [s for k in out for s in out[k]["secs"]]
print("overall median %.3f range %.3f-%.3f" % (np.median(allsec), min(allsec), max(allsec)))
json.dump(out, open(RES / "v20_probe_timing.json", "w"), indent=1)
