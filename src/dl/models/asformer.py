"""
ASFormer1D: Server-only 50Hz 6-Axis Heavy Architecture
Combines:
  1. Multi-Scale Conv Stem (k=3, 7, 15, stride=2)
  2. MS-TCN++ Gated Dilated Residual Conv Stack (dilations 1, 2, 4, 8)
  3. Deep Pre-LN Conformer Transformer Stack (FFN + MHSA + GLU-DWConv + FFN)
  4. Attention + Mean + Max Triple Pooling -> 9-class Head

Designed purely for maximum accuracy on RTX 5090 (no edge size limit).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DilatedGatedBlock(nn.Module):
    """MS-TCN++ style dilated residual block with gated activation."""

    def __init__(self, d_model: int, dilation: int, kernel_size: int = 5, dropout: float = 0.2):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv_f = nn.Conv1d(d_model, d_model, kernel_size, padding=pad, dilation=dilation, bias=False)
        self.conv_g = nn.Conv1d(d_model, d_model, kernel_size, padding=pad, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm1d(d_model)
        self.proj = nn.Conv1d(d_model, d_model, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, D, T)
        h = torch.tanh(self.conv_f(x)) * torch.sigmoid(self.conv_g(x))
        h = self.drop(self.proj(self.bn(h)))
        return x + h


class ConformerBlock(nn.Module):
    """Pre-LN Conformer block: FFN(1/2) -> MHSA -> GLU Depthwise Conv -> FFN(1/2)."""

    def __init__(self, d_model: int = 256, nhead: int = 8, dim_ff: int = 768, conv_k: int = 7, dropout: float = 0.2):
        super().__init__()
        self.ff1_norm = nn.LayerNorm(d_model)
        self.ff1 = nn.Sequential(
            nn.Linear(d_model, dim_ff), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model), nn.Dropout(dropout),
        )
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)

        self.conv_norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Conv1d(d_model, d_model * 2, 1)
        self.dw = nn.Conv1d(d_model, d_model, conv_k, padding=conv_k // 2, groups=d_model, bias=False)
        self.bn = nn.BatchNorm1d(d_model)
        self.pw2 = nn.Conv1d(d_model, d_model, 1)
        self.conv_drop = nn.Dropout(dropout)

        self.ff2_norm = nn.LayerNorm(d_model)
        self.ff2 = nn.Sequential(
            nn.Linear(d_model, dim_ff), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model), nn.Dropout(dropout),
        )
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # x: (B, T, D)
        x = x + 0.5 * self.ff1(self.ff1_norm(x))
        h = self.attn_norm(x)
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.attn_drop(h)
        c = self.conv_norm(x).transpose(1, 2)
        c = F.glu(self.pw1(c), dim=1)
        c = F.silu(self.bn(self.dw(c)))
        c = self.conv_drop(self.pw2(c)).transpose(1, 2)
        x = x + c
        x = x + 0.5 * self.ff2(self.ff2_norm(x))
        return self.out_norm(x)


class ASFormer1D(nn.Module):
    def __init__(self, n_channels: int, window_size: int, n_classes: int, cfg: dict):
        super().__init__()
        d_model = int(cfg.get("d_model", 256))
        nhead = int(cfg.get("nhead", 8))
        num_layers = int(cfg.get("num_layers", 5))
        dim_ff = int(cfg.get("dim_ff", 768))
        dropout = float(cfg.get("dropout", 0.2))
        dilations = list(cfg.get("dilations", [1, 2, 4, 8]))

        # Stage 1: Multi-scale stem (4x temporal downsample: 200 -> 50 tokens at 50Hz)
        c_s = d_model // 3
        self.b3 = nn.Sequential(nn.Conv1d(n_channels, c_s, 3, stride=2, padding=1, bias=False), nn.BatchNorm1d(c_s), nn.SiLU())
        self.b7 = nn.Sequential(nn.Conv1d(n_channels, c_s, 7, stride=2, padding=3, bias=False), nn.BatchNorm1d(c_s), nn.SiLU())
        self.b15 = nn.Sequential(nn.Conv1d(n_channels, d_model - 2 * c_s, 15, stride=2, padding=7, bias=False), nn.BatchNorm1d(d_model - 2 * c_s), nn.SiLU())
        self.sub = nn.Sequential(
            nn.Conv1d(d_model, d_model, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(d_model),
            nn.SiLU(),
        )

        # Stage 2: MS-TCN++ Dilated Gated Residual Stack
        self.tcn = nn.Sequential(*[DilatedGatedBlock(d_model, d, kernel_size=5, dropout=dropout) for d in dilations])

        # Stage 3: Pre-LN Conformer Transformer Stack
        max_len = max(128, (window_size + 3) // 4 + 8)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        self.blocks = nn.ModuleList([ConformerBlock(d_model, nhead, dim_ff, conv_k=7, dropout=dropout) for _ in range(num_layers)])

        # Stage 4: Triple pooling head
        self.attn_pool = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.Tanh(), nn.Linear(d_model // 2, 1))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model * 3, n_classes))
        self.fc = self.head[-1]

    def forward(self, x):
        # x: (B, C, T)
        h = torch.cat([self.b3(x), self.b7(x), self.b15(x)], dim=1)
        h = self.sub(h)
        h = self.tcn(h).transpose(1, 2)  # (B, T', D)
        h = h + self.pos_emb[:, :h.size(1), :]
        for blk in self.blocks:
            h = blk(h)
        w = torch.softmax(self.attn_pool(h), dim=1)
        p_attn = (h * w).sum(dim=1)
        p_mean = h.mean(dim=1)
        p_max = h.max(dim=1).values
        return self.head(torch.cat([p_attn, p_mean, p_max], dim=1))

