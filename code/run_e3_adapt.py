"""E3 少样本适配：源域 FMS-front 训练好的深度主干 → KIMORE 目标域 k ∈ {1,3,5} 名受试者的
临床总分（TS/50，连续），比较 5 种方案：
  none        零样本，不更新（k=0）
  linear      线性探针（冻结主干, 标准化 pooled 特征上的 Ridge 回归, alpha=1.0）
  adapter     瓶颈适配器（pooled 特征 h -> 64 -> h, 第二层零初始化, 仅适配器可训练）
  lora        低秩适配 LoRA（r=8, alpha=16; 1x1 卷积 in/out >= 16 与回归头）
  full        全量微调
协议：5 次独立抽样（draw d=0..4：随机抽 k 名受试者，用其录制文件训练；在其补集受试者上评测；
      主干权重用 seed=d 的 FMS-front 全量模型 results/ckpt/{model}_fms_front_s{d}.pt）。
监督信号：目标域受试者的临床总分（TS/50，L1 损失；线性探针为标准化特征上的 Ridge 回归 alpha=1.0）。
分数 = 预测的质量分（越高越好），rho=spearman(TS, score)，AUROC(poor)=auroc(poor, -score)。
每个 (draw, k) 为独立任务，可多进程并行并按任务缓存（results/e3_cache/）。
保存：results/e3_adapt_{model}.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_core as ec  # noqa: E402
import run_deep  # noqa: E402

RESULTS = ec.RESULTS
CKPT = RESULTS / "ckpt"
E3_CACHE = RESULTS / "e3_cache"
KS = [1, 3, 5]
DRAWS = list(range(5))  # 旧协议；--draws N 可扩到 N（需 ckpt s0..N-1）
EPOCHS = 40
LR = 1e-3
WD = 1e-4


# --------------------------------------------------------------------------- #
# 面向各主干的特征/头访问
# --------------------------------------------------------------------------- #
def pooled_features(model_name: str, model, x):
    if model_name in ("stgcnpp", "ctrgcn"):
        f = model.features(x)
        return torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3))], dim=1)
    if model_name == "skelgcn":
        x = x.permute(0, 3, 1, 2)
        x = model.inp(x)
        for b in model.blocks:
            x = b(x)
        x = x.mean(dim=2)
        return torch.cat([x.mean(-1), x.max(-1).values], dim=1)
    if model_name == "tt":
        b, t = x.shape[:2]
        h = model.inp(x.reshape(b, t, -1)) + model.pos[:, :t]
        h = model.norm(model.enc(h))
        return h.mean(dim=1)
    raise KeyError(model_name)


def head_logits(model_name: str, model, f):
    if model_name in ("stgcnpp", "ctrgcn"):
        return model.fc(f).squeeze(-1)
    if model_name == "tt":
        return model.head(f).squeeze(-1)
    return model.head(f).squeeze(-1)


def pool_dim(model_name: str, model) -> int:
    if model_name in ("stgcnpp", "ctrgcn"):
        return int(2 * model.out_channels)
    if model_name == "skelgcn":
        return 64
    if model_name == "tt":
        return 64
    raise KeyError(model_name)


class Adapter(nn.Module):
    def __init__(self, d: int, bottleneck: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(d, bottleneck)
        self.fc2 = nn.Linear(bottleneck, d)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        return x + self.fc2(F.relu(self.fc1(x)))


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(x, self.A), self.B)


class LoRAConv1x1(nn.Module):
    def __init__(self, base: nn.Conv2d, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        # 低秩支路继承 base 卷积的 kernel/stride/padding，保证输出 (T', V) 尺寸与 base 一致
        self.down = nn.Conv2d(base.in_channels, r, kernel_size=base.kernel_size,
                              stride=base.stride, padding=base.padding,
                              dilation=base.dilation, bias=False)
        self.up = nn.Conv2d(r, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=np.sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.scale * self.up(self.down(x))


LORA_R, LORA_ALPHA = 8, 16.0


def inject_lora(model, r=LORA_R, alpha=LORA_ALPHA):
    """把 1x1 卷积（in/out >= 16）与回归头替换为 LoRA 包装；返回可训练参数数。"""
    parents = {}
    for name, mod in model.named_modules():
        for cname in mod._modules:
            parents[(name + "." + cname) if name else cname] = mod
    targets = []
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Conv2d) and mod.kernel_size == (1, 1) and mod.groups == 1 \
                and min(mod.in_channels, mod.out_channels) >= 16:
            targets.append((name, LoRAConv1x1(mod, r, alpha)))
        elif isinstance(mod, nn.Linear) and name != "inp" and "self_attn" not in name \
                and (mod.out_features == 1 or min(mod.in_features, mod.out_features) >= 16):
            # nn.MultiheadAttention 的 out_proj 被 fast path 直接按 .weight 访问，不能替换
            targets.append((name, LoRALinear(mod, r, alpha)))
    for name, wrapper in targets:
        parent = parents[name]
        setattr(parent, name.split(".")[-1], wrapper)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- #
# 适配训练（torch 方案）
# --------------------------------------------------------------------------- #
def adapt_torch(model_name: str, ckpt_path: str, regime: str, X_tr, y_tr01, seed: int, epochs: int):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = run_deep.build_model(model_name)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    adapter = None
    if regime == "full":
        for p in model.parameters():
            p.requires_grad_(True)
        params = list(model.parameters())
    elif regime == "adapter":
        d = pool_dim(model_name, model)
        adapter = Adapter(d, 64)
        params = list(adapter.parameters())
    elif regime == "lora":
        inject_lora(model)
        params = [p for p in model.parameters() if p.requires_grad]
    else:
        raise ValueError(regime)

    xb = torch.from_numpy(np.ascontiguousarray(X_tr))
    yb = torch.from_numpy(np.asarray(y_tr01, dtype=np.float32))
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    if regime == "adapter":
        with torch.no_grad():
            f_all = pooled_features(model_name, model, xb)
        for ep in range(epochs):
            pred = head_logits(model_name, model, adapter(f_all))
            loss = F.l1_loss(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    else:
        for ep in range(epochs):
            f = pooled_features(model_name, model, xb)
            pred = head_logits(model_name, model, f)
            loss = F.l1_loss(pred, yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
    n_train = sum(p.numel() for p in params)
    return model, adapter, n_train


def score_pred(model_name: str, model, adapter, X):
    xb = torch.from_numpy(np.ascontiguousarray(X))
    with torch.no_grad():
        f = pooled_features(model_name, model, xb)
        if adapter is not None:
            f = adapter(f)
        out = head_logits(model_name, model, f)
    return out.numpy().astype(float)


# --------------------------------------------------------------------------- #
# 单个 (draw, k) 任务
# --------------------------------------------------------------------------- #
def run_task(args):
    model_name, d, k, epochs, threads = args
    torch.set_num_threads(int(threads))
    # LoRA 包装的 Linear 不能走 MHA/EncoderLayer 的快速路径（快速路径直接按 .weight 访问）
    torch.backends.mha.set_fastpath_enabled(False)
    t_all = time.time()
    from metrics import auroc, spearman
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cache = E3_CACHE / f"{model_name}_d{d}_k{k}.json"
    if cache.exists():
        rec = json.loads(cache.read_text(encoding="utf-8"))
        if rec.get("epochs") == epochs and rec.get("supervision") == "ts_l1":
            return rec

    kd = run_deep.load_seq_ds("kimore")      # 序列输入 (386, 32, 17, 3)
    X, y, g = kd["X"], kd["y"], kd["g"]
    y01 = y / 50.0
    poor = (y < 25.0).astype(int)            # 与 exp_core 的 KIMORE poor 定义一致
    subs = np.array(sorted(set(g.tolist())))
    rng = np.random.default_rng(2026 + 100 * k + d)
    chosen = set(rng.choice(subs, size=k, replace=False).tolist())
    trm = np.isin(g, list(chosen))
    tem = ~trm
    y_t, poor_t = y[tem], poor[tem]
    rec = {"draw": d, "k": k, "epochs": epochs, "supervision": "ts_l1",
           "chosen_subjects": sorted(str(s) for s in chosen),
           "n_train_recordings": int(trm.sum()), "n_test_recordings": int(tem.sum()),
           "n_train_poor": int(poor[trm].sum())}

    ckpt = str(CKPT / f"{model_name}_fms_front_s{d}.pt")
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model0 = run_deep.build_model(model_name)
    model0.load_state_dict(ck["state_dict"])
    model0.eval()
    x_all = torch.from_numpy(np.ascontiguousarray(X))
    with torch.no_grad():
        q0 = model0(x_all).numpy().astype(float)
        Fpool = pooled_features(model_name, model0, x_all).numpy().astype(float)
    rec["none"] = {"rho": float(spearman(y_t, q0[tem])), "auc": float(auroc(poor_t, -q0[tem])),
                   "params": 0, "secs": 0.0}
    del model0

    # 线性探针：标准化 pooled 特征上的 Ridge 回归
    t0 = time.time()
    clf = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    clf.fit(Fpool[trm], y01[trm])
    p = clf.predict(Fpool[tem])
    rec["linear"] = {"rho": float(spearman(y_t, p)), "auc": float(auroc(poor_t, -p)),
                     "params": int(Fpool.shape[1] + 1), "secs": time.time() - t0}

    for regime in ("adapter", "lora", "full"):
        t0 = time.time()
        model, adapter, npar = adapt_torch(model_name, ckpt, regime,
                                           X[trm], y01[trm], seed=1000 * k + d, epochs=epochs)
        sc = score_pred(model_name, model, adapter, X[tem])
        rec[regime] = {"rho": float(spearman(y_t, sc)), "auc": float(auroc(poor_t, -sc)),
                       "params": int(npar), "secs": float(time.time() - t0)}
        del model
    rec["total_secs"] = float(time.time() - t_all)
    E3_CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="stgcnpp")
    ap.add_argument("--draws", type=int, default=len(DRAWS))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    m = a.model
    E3_CACHE.mkdir(parents=True, exist_ok=True)

    draws = list(range(int(a.draws)))
    tasks = []
    for d in draws:
        if not (CKPT / f"{m}_fms_front_s{d}.pt").exists():
            raise FileNotFoundError(CKPT / f"{m}_fms_front_s{d}.pt")
        for k in KS:
            tasks.append((m, d, k, a.epochs, a.threads))

    recs = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(run_task, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            rec = f.result()
            recs.append(rec)
            print(f"[{i}/{len(tasks)}] {time.time()-t0:.0f}s {m} draw{rec['draw']} k={rec['k']} "
                  + " | ".join(f"{rr}:rho={rec[rr]['rho']:+.3f},A={rec[rr]['auc']:.3f}"
                               for rr in ("none", "linear", "adapter", "lora", "full")), flush=True)
    recs.sort(key=lambda r: (r["draw"], r["k"]))

    summary = {}
    for regime in ("none", "linear", "adapter", "lora", "full"):
        summary[regime] = {}
        for k in KS:
            rows = [r[regime] for r in recs if r["k"] == k]
            summary[regime][str(k)] = {
                "rho_mean": float(np.mean([x["rho"] for x in rows])),
                "rho_sd": float(np.std([x["rho"] for x in rows], ddof=1)),
                "auc_mean": float(np.mean([x["auc"] for x in rows])),
                "auc_sd": float(np.std([x["auc"] for x in rows], ddof=1)),
                "params": int(rows[0]["params"]),
                "secs_mean": float(np.mean([x["secs"] for x in rows])),
            }
    params_full = sum(p.numel() for p in run_deep.build_model(m).parameters())
    out = {"model": m, "epochs": a.epochs, "ks": KS, "draws": draws, "n_params_full": int(params_full),
           "summary": summary, "records": recs}
    (RESULTS / f"e3_adapt_{m}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
