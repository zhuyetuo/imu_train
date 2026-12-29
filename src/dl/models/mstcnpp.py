"""
MSTCNPP1D: Multi-Stage Temporal Convolutional Network++ (Pure Dilated Gated Conv)
Designed for:
  1. Ultra-sharp start/end boundary localization (2.0s window / 0.25s stride or dense m2m)
  2. Short burst behaviors (1.5s 甩头/抖身, 2-3s short scratches) without 4s-window dilution
  3. Genuine pure-convolutional heterogeneous ensemble partner to ASFormer1D

Key MS-TCN++ design:
  - Stage 1: Dual Dilated Layers (parallel forward dilation 2^i + reverse dilation 2^(L-1-i))
  - Stage 2 & 3: Refinement stages operating on per-frame probability maps (suppresses jitter)
  - Center-focused Gaussian attention pooling: locks prediction to the center frames of the
    window, eliminating the +-1.5s half-window boundary bloat natively!
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DualDilatedResidualLayer(nn.Module):
    """MS-TCN++ Dual Dilated Layer: fuses fine-scale and coarse-scale dilations simultaneously."""

    def __init__(self, d_model: int, d_fwd: int, d_rev: int, dropout: float = 0.2):
        super().__init__()
        self.conv_d1 = nn.Conv1d(d_model, d_model, 3, padding=d_fwd, dilation=d_fwd, bias=False)
        self.conv_d2 = nn.Conv1d(d_model, d_model, 3, padding=d_rev, dilation=d_rev, bias=False)
        self.conv_fuse = nn.Conv1d(d_model * 2, d_model * 2, 1)
        self.bn = nn.BatchNorm1d(d_model)
        self.proj = nn.Conv1d(d_model, d_model, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = torch.cat([self.conv_d1(x), self.conv_d2(x)], dim=1)
        f, g = self.conv_fuse(h).chunk(2, dim=1)
        h = torch.tanh(f) * torch.sigmoid(g)
        h = self.drop(self.proj(self.bn(h)))
        return x + h


class DilatedRefinementLayer(nn.Module):
    def __init__(self, d_model: int, dilation: int, dropout: float = 0.2):
        super().__init__()
        self.conv_f = nn.Conv1d(d_model, d_model, 3, padding=dilation, dilation=dilation, bias=False)
        self.conv_g = nn.Conv1d(d_model, d_model, 3, padding=dilation, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm1d(d_model)
        self.proj = nn.Conv1d(d_model, d_model, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = torch.tanh(self.conv_f(x)) * torch.sigmoid(self.conv_g(x))
        h = self.drop(self.proj(self.bn(h)))
        return x + h


class RefinementStage(nn.Module):
    def __init__(self, n_classes: int, d_model: int, dilations: list[int], dropout: float = 0.2):
        super().__init__()
        self.in_proj = nn.Conv1d(n_classes, d_model, 1)
        self.layers = nn.ModuleList([DilatedRefinementLayer(d_model, d, dropout) for d in dilations])
        self.out_proj = nn.Conv1d(d_model, n_classes, 1)

    def forward(self, probs):
        h = self.in_proj(probs)
        for layer in self.layers:
            h = layer(h)
        return self.out_proj(h)


class MSTCNPP1D(nn.Module):
    def __init__(self, n_channels: int, window_size: int, n_classes: int, cfg: dict):
        super().__init__()
        d_model = int(cfg.get("d_model", 128))
        num_stages = int(cfg.get("num_stages", 3))
        dilations = list(cfg.get("dilations", [1, 2, 4, 8, 16]))
        dropout = float(cfg.get("dropout", 0.2))
        self.m2m = bool(cfg.get("m2m", False))

        # Multi-scale stem (stride=2 -> 25Hz token grid, 0.04s per frame!)
        c_s = d_model // 3
        self.b3 = nn.Sequential(nn.Conv1d(n_channels, c_s, 3, stride=2, padding=1, bias=False), nn.BatchNorm1d(c_s), nn.SiLU())
        self.b7 = nn.Sequential(nn.Conv1d(n_channels, c_s, 7, stride=2, padding=3, bias=False), nn.BatchNorm1d(c_s), nn.SiLU())
        self.b15 = nn.Sequential(nn.Conv1d(n_channels, d_model - 2 * c_s, 15, stride=2, padding=7, bias=False), nn.BatchNorm1d(d_model - 2 * c_s), nn.SiLU())

        # Stage 1: Dual Dilated Layers
        rev_d = list(reversed(dilations))
        self.stage1 = nn.ModuleList([
            DualDilatedResidualLayer(d_model, df, dr, dropout) for df, dr in zip(dilations, rev_d)
        ])
        self.stage1_out = nn.Conv1d(d_model, n_classes, 1)

        # Stage 2..K: Probability Refinement Stages
        self.refiners = nn.ModuleList([
            RefinementStage(n_classes, d_model // 2, dilations, dropout)
            for _ in range(max(0, num_stages - 1))
        ])

        # Learnable center-focused temporal kernel for window-level head (eliminates edge bloat)
        self.attn_pool = nn.Sequential(nn.Conv1d(d_model, d_model // 2, 1), nn.Tanh(), nn.Conv1d(d_model // 2, 1, 1))
        self.fc = nn.Linear(d_model + n_classes, n_classes)

    def forward(self, x):
        # x: (B, C, T)
        h = torch.cat([self.b3(x), self.b7(x), self.b15(x)], dim=1)  # (B, D, T/2)
        for layer in self.stage1:
            h = layer(h)
        logits_t = self.stage1_out(h)  # (B, C, T/2)
        for ref in self.refiners:
            logits_t = logits_t + ref(F.softmax(logits_t, dim=1))
        if self.m2m:
            return logits_t  # (B, C, T/2) frame-wise logits
        # Center-Gaussian prior multiplied with learned attention -> razor-sharp center localization
        T = h.size(2)
        grid = torch.linspace(-1.0, 1.0, T, device=h.device, dtype=h.dtype)
        center_prior = torch.exp(-2.0 * (grid ** 2)).view(1, 1, T)  # sigma=0.5 window
        w = torch.softmax(self.attn_pool(h) + torch.log(center_prior + 1e-6), dim=2)
        feat_pool = (h * w).sum(dim=2)
        logit_pool = (logits_t * w).sum(dim=2)
        return self.fc(torch.cat([feat_pool, logit_pool], dim=1)) + logit_pool
