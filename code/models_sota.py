"""SOTA skeleton backbones on plain PyTorch (no mmcv / no PYSKL install).

Ported from the official PYSKL sources (read 2026-12-24):
  pyskl/models/gcns/stgcn.py      -> ST-GCN++  (STGCN, STGCNBlock)
  pyskl/models/gcns/ctrgcn.py     -> CTR-GCN  (CTRGCN, CTRGCNBlock, CTRGC, unit_ctrgcn)
  pyskl/models/gcns/utils/gcn.py  -> unit_gcn
  pyskl/models/gcns/utils/tcn.py  -> unit_tcn, mstcn
  pyskl/models/gcns/utils/msg3d_utils.py -> MSTCN (used by CTR-GCN)

Only changes made: mmcv's build_norm_layer / build_activation_layer / registry /
checkpoint loading replaced by plain nn.BatchNorm2d / nn.ReLU; the person axis M is
fixed to 1 (single-person clips, as in 3D-Yoga); a small AQA regression head is added.

Input convention (same as code/models_torch.py): x (B, T, V, C) float32, C = 3.
Output: (B,) predicted score.

Graph: COCO-17 by default (matches the common 17-joint layout used for remapping).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

__all__ = ["STGCNppAQA", "CTRGCN_AQA", "build_graph"]

# COCO-17 skeleton edges (0-indexed)
COCO17_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]


def _normalize_adjacency(A: np.ndarray) -> np.ndarray:
    A = A + np.eye(A.shape[-1], dtype=A.dtype)
    d_inv_sqrt = np.power(A.sum(axis=-1), -0.5)
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
    D = np.diag(d_inv_sqrt)
    return D @ A @ D


def build_graph(num_joints: int = 17, edges=None, strategy: str = "spatial") -> torch.Tensor:
    """Return A of shape (K, V, V) with K = 3 partitions (identity, inward, outward)."""
    edges = COCO17_EDGES if (edges is None and num_joints == 17) else (edges or [])
    A = np.zeros((3, num_joints, num_joints), dtype=np.float32)
    A[0] = np.eye(num_joints, dtype=np.float32)
    for i, j in edges:
        A[1, i, j] = 1.0
        A[2, j, i] = 1.0
    for k in range(3):
        A[k] = _normalize_adjacency(A[k])
    return torch.tensor(A, dtype=torch.float32)


class unit_tcn(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=9, stride=1, dilation=1, norm=True,
                 dropout=0.0):
        super().__init__()
        pad = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=(kernel_size, 1),
                              padding=(pad, 0), stride=(stride, 1), dilation=(dilation, 1))
        self.bn = nn.BatchNorm2d(out_channels) if norm else nn.Identity()
        self.drop = nn.Dropout(dropout, inplace=True)
        self.stride = stride

    def forward(self, x):
        return self.drop(self.bn(self.conv(x)))


class mstcn(nn.Module):
    """Multi-scale temporal conv (PYSKL tcn.py), used by ST-GCN++."""

    def __init__(self, in_channels, out_channels, mid_channels=None, dropout=0.0,
                 ms_cfg=((3, 1), (3, 2), (3, 3), (3, 4), ("max", 3), "1x1"), stride=1):
        super().__init__()
        num_branches = len(ms_cfg)
        self.act = nn.ReLU()
        if mid_channels is None:
            mid_channels = out_channels // num_branches
            rem_mid_channels = out_channels - mid_channels * (num_branches - 1)
        else:
            mid_channels = int(out_channels * mid_channels)
            rem_mid_channels = mid_channels
        branches = []
        for i, cfg in enumerate(ms_cfg):
            branch_c = rem_mid_channels if i == 0 else mid_channels
            if cfg == "1x1":
                branches.append(nn.Conv2d(in_channels, branch_c, kernel_size=1, stride=(stride, 1)))
                continue
            if cfg[0] == "max":
                branches.append(nn.Sequential(
                    nn.Conv2d(in_channels, branch_c, kernel_size=1), nn.BatchNorm2d(branch_c), self.act,
                    nn.MaxPool2d(kernel_size=(cfg[1], 1), stride=(stride, 1), padding=(1, 0))))
                continue
            branches.append(nn.Sequential(
                nn.Conv2d(in_channels, branch_c, kernel_size=1), nn.BatchNorm2d(branch_c), self.act,
                unit_tcn(branch_c, branch_c, kernel_size=cfg[0], stride=stride, dilation=cfg[1], norm=False)))
        self.branches = nn.ModuleList(branches)
        tin_channels = mid_channels * (num_branches - 1) + rem_mid_channels
        self.transform = nn.Sequential(
            nn.BatchNorm2d(tin_channels), self.act, nn.Conv2d(tin_channels, out_channels, kernel_size=1))
        self.bn = nn.BatchNorm2d(out_channels)
        self.drop = nn.Dropout(dropout, inplace=True)

    def forward(self, x):
        feat = torch.cat([b(x) for b in self.branches], dim=1)
        return self.drop(self.bn(self.transform(feat)))


class unit_gcn(nn.Module):
    """Spatial GCN with importance-adaptive adjacency (PYSKL gcn.py)."""

    def __init__(self, in_channels, out_channels, A, adaptive="importance"):
        super().__init__()
        self.num_subsets = A.size(0)
        self.adaptive = adaptive
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU()
        if adaptive == "init":
            self.A = nn.Parameter(A.clone())
        else:
            self.register_buffer("A", A)
        if adaptive in ("offset", "importance"):
            self.PA = nn.Parameter(A.clone())
            if adaptive == "offset":
                nn.init.uniform_(self.PA, -1e-6, 1e-6)
            else:
                nn.init.constant_(self.PA, 1)
        self.conv = nn.Conv2d(in_channels, out_channels * self.num_subsets, 1)

    def forward(self, x):
        n, c, t, v = x.shape
        A = self.A * self.PA if self.adaptive == "importance" else self.A
        x = self.conv(x).view(n, self.num_subsets, -1, t, v)
        x = torch.einsum("nkctv,kvw->nctw", (x, A)).contiguous()
        return self.act(self.bn(x))


class STGCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, A, stride=1, residual=True):
        super().__init__()
        self.gcn = unit_gcn(in_channels, out_channels, A)
        self.tcn = mstcn(out_channels, out_channels, stride=stride)
        self.relu = nn.ReLU()
        if not residual:
            self.residual = lambda x: 0
        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x
        else:
            self.residual = unit_tcn(in_channels, out_channels, kernel_size=1, stride=stride)

    def forward(self, x):
        return self.relu(self.tcn(self.gcn(x)) + self.residual(x))


class STGCNppAQA(nn.Module):
    """ST-GCN++ backbone (PYSKL default schedule) + AQA regression head."""

    def __init__(self, V=17, in_channels=3, base_channels=32, num_stages=10,
                 inflate_stages=(5, 8), down_stages=(5, 8), A=None, dropout=0.2):
        super().__init__()
        A = build_graph(V) if A is None else A
        self.data_bn = nn.BatchNorm1d(in_channels * V)
        ch = base_channels
        inflate_times = 0
        blocks = []
        modules = []
        if in_channels != ch:
            modules.append(STGCNBlock(in_channels, ch, A.clone(), 1, residual=False))
        for i in range(2, num_stages + 1):
            stride = 1 + (i in down_stages)
            in_c = ch
            if i in inflate_stages:
                inflate_times += 1
            out_c = int(base_channels * 2 ** inflate_times + 1e-4)
            ch = out_c
            modules.append(STGCNBlock(in_c, out_c, A.clone(), stride))
        self.gcn = nn.ModuleList(modules)
        self.out_channels = ch
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(ch * 2, 1)

    def features(self, x):                       # x: (B, T, V, C)
        B, T, V, C = x.shape
        x = x.permute(0, 3, 1, 2).contiguous()   # (B, C, T, V)
        x = self.data_bn(x.reshape(B, V * C, T)).reshape(B, C, T, V)
        for blk in self.gcn:
            x = blk(x)
        return x                                 # (B, C', T', V)

    def forward(self, x):
        f = self.features(x)
        f = f.mean(dim=(2, 3)) , f.amax(dim=(2, 3))
        f = torch.cat(f, dim=1)
        return self.fc(self.drop(f)).squeeze(-1)


# ----------------------------- CTR-GCN (PYSKL) -----------------------------

class CTRGC(nn.Module):
    def __init__(self, in_channels, out_channels, rel_reduction=8):
        super().__init__()
        self.rel_channels = 8 if in_channels <= 16 else in_channels // rel_reduction
        self.conv1 = nn.Conv2d(in_channels, self.rel_channels, 1)
        self.conv2 = nn.Conv2d(in_channels, self.rel_channels, 1)
        self.conv3 = nn.Conv2d(in_channels, out_channels, 1)
        self.conv4 = nn.Conv2d(self.rel_channels, out_channels, 1)
        self.tanh = nn.Tanh()

    def forward(self, x, A=None, alpha=1.0):
        x1, x2, x3 = self.conv1(x).mean(-2), self.conv2(x).mean(-2), self.conv3(x)
        x1 = self.tanh(x1.unsqueeze(-1) - x2.unsqueeze(-2))
        x1 = self.conv4(x1) * alpha + (A[None, None] if A is not None else 0)
        return torch.einsum("ncuv,nctu->nctv", x1, x3)


class unit_ctrgcn(nn.Module):
    def __init__(self, in_channels, out_channels, A):
        super().__init__()
        self.num_subset = A.shape[0]
        self.convs = nn.ModuleList([CTRGC(in_channels, out_channels) for _ in range(self.num_subset)])
        if in_channels != out_channels:
            self.down = nn.Sequential(nn.Conv2d(in_channels, out_channels, 1), nn.BatchNorm2d(out_channels))
        else:
            self.down = lambda x: x
        self.A = nn.Parameter(A.clone())
        self.alpha = nn.Parameter(torch.zeros(1))
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        y = None
        for i in range(self.num_subset):
            z = self.convs[i](x, self.A[i], self.alpha)
            y = z + y if y is not None else z
        y = self.bn(y) + self.down(x)
        return self.relu(y)


class MSTCN(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1,
                 dilations=(1, 2), residual=True, tcn_dropout=0.0):
        super().__init__()
        num_branches = len(dilations) + 2
        branch_channels = out_channels // num_branches
        branch_rem = out_channels - branch_channels * (num_branches - 1)
        ks = [kernel_size] * len(dilations) if isinstance(kernel_size, int) else list(kernel_size)
        branches = []
        for k, d in zip(ks, dilations):
            branches.append(nn.Sequential(
                nn.Conv2d(in_channels, branch_channels, 1), nn.BatchNorm2d(branch_channels), nn.ReLU(),
                unit_tcn(branch_channels, branch_channels, kernel_size=k, stride=stride, dilation=d)))
        branches.append(nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, 1), nn.BatchNorm2d(branch_channels), nn.ReLU(),
            nn.MaxPool2d(kernel_size=(3, 1), stride=(stride, 1), padding=(1, 0)),
            nn.BatchNorm2d(branch_channels)))
        branches.append(nn.Sequential(
            nn.Conv2d(in_channels, branch_rem, 1, stride=(stride, 1)), nn.BatchNorm2d(branch_rem)))
        self.branches = nn.ModuleList(branches)
        if not residual:
            self.residual = lambda x: 0
        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x
        else:
            self.residual = unit_tcn(in_channels, out_channels, kernel_size=1, stride=stride)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(tcn_dropout)

    def forward(self, x):
        res = self.residual(x)
        out = torch.cat([b(x) for b in self.branches], dim=1) + res
        return self.drop(self.act(out))


class CTRGCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, A, stride=1, residual=True, kernel_size=5,
                 dilations=(1, 2), tcn_dropout=0.0):
        super().__init__()
        self.gcn1 = unit_ctrgcn(in_channels, out_channels, A)
        self.tcn1 = MSTCN(out_channels, out_channels, kernel_size, stride, dilations,
                          residual=False, tcn_dropout=tcn_dropout)
        self.relu = nn.ReLU(inplace=True)
        if not residual:
            self.residual = lambda x: 0
        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x
        else:
            self.residual = unit_tcn(in_channels, out_channels, kernel_size=1, stride=stride)

    def forward(self, x):
        return self.relu(self.tcn1(self.gcn1(x)) + self.residual(x))


class CTRGCN_AQA(nn.Module):
    """CTR-GCN backbone (PYSKL default schedule) + AQA regression head."""

    def __init__(self, V=17, in_channels=3, base_channels=32, num_stages=10,
                 inflate_stages=(5, 8), down_stages=(5, 8), A=None, dropout=0.2):
        super().__init__()
        A = build_graph(V) if A is None else A
        self.data_bn = nn.BatchNorm1d(in_channels * V)
        ch = base_channels
        modules = [CTRGCNBlock(in_channels, ch, A.clone(), residual=False)]
        for i in range(2, num_stages + 1):
            out_c = ch * (1 + (i in inflate_stages))
            stride = 1 + (i in down_stages)
            modules.append(CTRGCNBlock(ch, out_c, A.clone(), stride=stride))
            ch = out_c
        self.net = nn.ModuleList(modules)
        self.out_channels = ch
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(ch * 2, 1)

    def features(self, x):                       # x: (B, T, V, C)
        B, T, V, C = x.shape
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.data_bn(x.reshape(B, V * C, T)).reshape(B, C, T, V)
        for blk in self.net:
            x = blk(x)
        return x

    def forward(self, x):
        f = self.features(x)
        f = torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3))], dim=1)
        return self.fc(self.drop(f)).squeeze(-1)


if __name__ == "__main__":
    import time

    torch.manual_seed(0)
    x = torch.randn(4, 48, 17, 3)
    for cls in (STGCNppAQA, CTRGCN_AQA):
        m = cls(V=17, base_channels=32)
        t0 = time.time()
        y = m(x)
        y.sum().backward()
        n_par = sum(p.numel() for p in m.parameters())
        print(f"{cls.__name__:12s} out={tuple(y.shape)} params={n_par/1e6:.2f}M "
              f"fwd+bwd={time.time()-t0:.1f}s")
