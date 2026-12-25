"""为 E3 的 20-draw 协议补训 tt 主干 ckpt（seed 5..19）。

复刻 run_deep.task_e2 的 FMS-front 全量训练（同协议：15% 内层验证早停，L1 损失，14 epochs），
产出 results/ckpt/tt_fms_front_s{s}.pt。s0..4 已由 E2 训练，这里只补 s5..19。
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_deep  # noqa: E402

SEEDS = list(range(5, 20))


def go(args):
    seed, threads = args
    import torch
    torch.set_num_threads(int(threads))
    t0 = time.time()
    r = run_deep.task_e2(("tt", "fms_front", seed, int(threads)))
    return seed, r["info"].get("source_train_rho"), r["info"].get("best_val_rho"), time.time() - t0


if __name__ == "__main__":
    t0 = time.time()
    todo = [s for s in SEEDS if not (run_deep.CKPT / f"tt_fms_front_s{s}.pt").exists()]
    print("todo", todo, flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(go, (s, 2)) for s in todo]
            for i, f in enumerate(as_completed(futs), 1):
                s, tr, va, sec = f.result()
                print(f"[{i}/{len(todo)}] {time.time()-t0:.0f}s s{s} train_rho={tr:+.3f} val={va:+.3f} {sec:.0f}s",
                      flush=True)
