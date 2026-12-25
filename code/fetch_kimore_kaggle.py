"""并发下载 Kaggle 上的 KIMORE 原始结构镜像（无需登录）。

数据集：dineshmanideep/kimore-dataset（186,678,342 字节；原始 Kimore/{CG,GPP}/... 结构，
含 Raw 骨架 CSV + Label/ClinicalAssessment*.xlsx + SuppInfo*.xlsx）。

Kaggle 的下载端点会 302 到 storage.googleapis.com 的签名地址，单连接约 50–90 KB/s；
用 N 个连接各取 Range 分片可近似线性提速。
"""
from __future__ import annotations

import concurrent.futures as cf
import os
import sys
import threading
import time
import urllib.request

API = "https://www.kaggle.com/api/v1/datasets/download/dineshmanideep/kimore-dataset"
HDR = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0 Safari/537.36"}
OUT = os.environ.get("KIMORE_ZIP", "data/kimore/kimore_kaggle_dineshmanideep.zip")
TOTAL = 186_678_342
CHUNK = 4_000_000
WORKERS = 12

lock = threading.Lock()
done = [0]


def fetch(start: int, end: int) -> bytes:
    """取 [start, end] 闭区间字节；失败重试 6 次。"""
    last = None
    for attempt in range(6):
        try:
            req = urllib.request.Request(API, headers={**HDR, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=90) as r:
                if r.status not in (200, 206):
                    raise RuntimeError(f"status {r.status}")
                cr = r.headers.get("Content-Range", "")
                if f"-{end}/" not in cr:
                    raise RuntimeError(f"bad Content-Range {cr}")
                data = r.read()
            if len(data) != end - start + 1:
                raise RuntimeError(f"short read {len(data)} != {end - start + 1}")
            return data
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"chunk {start}-{end} failed: {last}")


def work(start: int, end: int, fd: int) -> None:
    data = fetch(start, end)
    os.pwrite(fd, data, start) if hasattr(os, "pwrite") else None
    if not hasattr(os, "pwrite"):
        with open(OUT, "r+b") as f:
            f.seek(start)
            f.write(data)
    with lock:
        done[0] += len(data)


def main() -> int:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    if os.path.exists(OUT) and os.path.getsize(OUT) == TOTAL:
        print("already complete", flush=True)
        return 0
    with open(OUT, "wb") as f:
        f.truncate(TOTAL)
    fd = os.open(OUT, os.O_RDWR)
    jobs = [(s, min(s + CHUNK - 1, TOTAL - 1)) for s in range(0, TOTAL, CHUNK)]
    t0 = time.time()
    print(f"[start] {TOTAL/1e6:.1f} MB, {len(jobs)} chunks, {WORKERS} workers -> {OUT}", flush=True)

    def report() -> None:
        while done[0] < TOTAL:
            time.sleep(10)
            el = max(time.time() - t0, 1e-6)
            sp = done[0] / el / 1e6
            eta = (TOTAL - done[0]) / max(done[0] / el, 1)
            print(f"[{time.time()-t0:5.0f}s] {done[0]/1e6:6.1f}/{TOTAL/1e6:.1f} MB | {sp:.2f} MB/s | ETA {eta/60:4.1f} min", flush=True)

    threading.Thread(target=report, daemon=True).start()
    failed = []
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(work, s, e, fd): (s, e) for s, e in jobs}
        for fu in cf.as_completed(futs):
            try:
                fu.result()
            except Exception as e:  # noqa: BLE001
                failed.append((futs[fu], str(e)[:120]))
    os.close(fd)
    el = time.time() - t0
    print(f"[done] {done[0]/1e6:.1f} MB in {el:.0f}s ({done[0]/el/1e6:.2f} MB/s), failed={len(failed)}", flush=True)
    if failed:
        print("FAILED:", failed[:5], flush=True)
        return 1
    assert os.path.getsize(OUT) == TOTAL
    print("SIZE OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
