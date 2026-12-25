"""深度骨架基线（PyTorch，CPU 可跑）。数据到位前先用合成数据验证前向/反向/评测。

约定输入： x  (B, T, V, C)   float32,  C=3 (x,y,z)
两个轻量基线：
  - SkeletonGCN        ：图混合（可学习邻接）+ 时间卷积块 × n，池化后回归
  - TemporalTransformer：按帧 flatten 关节 → 线性嵌入 → Transformer 编码器 → 时序均值池化

它们不是 SOTA 复现；定位是“深度对照 + 管线验证”。
SOTA 复现（ST-GCN++ / CTR-GCN / PoseC3D）留到数据到位后接入 PYSKL 或官方实现。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["SkeletonGCN", "TemporalTransformer"]


class GCNBlock(nn.Module):
    def __init__(self, c_in, c_out, V, k=5, dropout=0.1):
        super().__init__()
        self.A = nn.Parameter(torch.eye(V) + 0.02 * torch.randn(V, V))
        self.graph_proj = nn.Conv2d(c_in, c_out, 1)
        self.tcn = nn.Conv2d(c_out, c_out, (k, 1), padding=(k // 2, 0))
        self.bn = nn.BatchNorm2d(c_out)
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):                       # x: (B, C, T, V)
        A = torch.softmax(self.A, dim=-1)
        h = torch.einsum("bctv,vw->bctw", x, A)  # learnable graph mixing
        h = self.graph_proj(h)
        h = self.tcn(h)
        h = F.relu(self.bn(h))
        h = self.drop(h)
        return h + self.res(x)


class SkeletonGCN(nn.Module):
    def __init__(self, V: int, in_ch: int = 3, hid: int = 64, n_blocks: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Conv2d(in_ch, hid, 1)
        self.blocks = nn.ModuleList(
            [GCNBlock(hid, hid, V, dropout=dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.Linear(hid * 2, 64), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, x):                        # x: (B, T, V, C)
        x = x.permute(0, 3, 1, 2)                # (B, C, T, V)
        x = self.inp(x)
        for b in self.blocks:
            x = b(x)
        x = x.mean(dim=2)                        # (B, C, V)
        f = torch.cat([x.mean(dim=-1), x.max(dim=-1).values], dim=1)
        return self.head(f).squeeze(-1)


class TemporalTransformer(nn.Module):
    def __init__(self, V: int, in_ch: int = 3, d: int = 64, nhead: int = 4,
                 depth: int = 2, max_T: int = 512, dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Linear(V * in_ch, d)
        self.pos = nn.Parameter(torch.zeros(1, max_T, d))
        layer = nn.TransformerEncoderLayer(d, nhead, dim_feedforward=2 * d,
                                           dropout=dropout, batch_first=True,
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)

    def forward(self, x):                        # x: (B, T, V, C)
        b, t = x.shape[:2]
        h = self.inp(x.reshape(b, t, -1)) + self.pos[:, :t]
        h = self.norm(self.enc(h))
        return self.head(h.mean(dim=1)).squeeze(-1)


if __name__ == "__main__":
    torch.manual_seed(0)
    for m in (SkeletonGCN(V=25), TemporalTransformer(V=25)):
        y = m(torch.randn(4, 24, 25, 3))
        print(type(m).__name__, "out shape:", tuple(y.shape),
              "params:", sum(p.numel() for p in m.parameters()))
