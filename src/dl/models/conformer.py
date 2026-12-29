import torch
import torch.nn as nn
import torch.nn.functional as F


class ConformerBlock(nn.Module):
    """Pre-LN Conformer block: FFN(1/2) -> Multi-Head Self-Attention -> Depthwise Conv -> FFN(1/2)."""

    def __init__(self, d_model: int = 192, nhead: int = 6, dim_ff: int = 512, conv_k: int = 7, dropout: float = 0.2):
        super().__init__()
        self.ff1_norm = nn.LayerNorm(d_model)
        self.ff1 = nn.Sequential(nn.Linear(d_model, dim_ff), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim_ff, d_model), nn.Dropout(dropout))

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
        self.ff2 = nn.Sequential(nn.Linear(d_model, dim_ff), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim_ff, d_model), nn.Dropout(dropout))
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # x: (B, T, D)
        x = x + 0.5 * self.ff1(self.ff1_norm(x))
        h = self.attn_norm(x)
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.attn_drop(h)
        # Depthwise conv module (captures local oscillatory harmonics inside Transformer)
        c = self.conv_norm(x).transpose(1, 2)  # (B, D, T)
        c = F.glu(self.pw1(c), dim=1)
        c = F.silu(self.bn(self.dw(c)))
        c = self.conv_drop(self.pw2(c)).transpose(1, 2)
        x = x + c
        x = x + 0.5 * self.ff2(self.ff2_norm(x))
        return self.out_norm(x)


class Conformer1D(nn.Module):
    """Server-only FP32 Multi-Scale Conv Stem + Conformer (Transformer) for 6-axis IMU."""

    def __init__(self, n_channels: int, window_size: int, n_classes: int, cfg: dict):
        super().__init__()
        d_model = int(cfg.get("d_model", 192))
        nhead = int(cfg.get("nhead", 6))
        num_layers = int(cfg.get("num_layers", 4))
        dim_ff = int(cfg.get("dim_ff", 512))
        dropout = float(cfg.get("dropout", 0.2))

        # Multi-scale stem with 4x temporal downsampling (100 -> 25 tokens for fast, sharp self-attention)
        c_s = d_model // 3
        self.b3 = nn.Sequential(nn.Conv1d(n_channels, c_s, 3, stride=2, padding=1, bias=False), nn.BatchNorm1d(c_s), nn.SiLU())
        self.b7 = nn.Sequential(nn.Conv1d(n_channels, c_s, 7, stride=2, padding=3, bias=False), nn.BatchNorm1d(c_s), nn.SiLU())
        self.b15 = nn.Sequential(nn.Conv1d(n_channels, d_model - 2 * c_s, 15, stride=2, padding=7, bias=False), nn.BatchNorm1d(d_model - 2 * c_s), nn.SiLU())
        self.sub = nn.Sequential(
            nn.Conv1d(d_model, d_model, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(d_model),
            nn.SiLU(),
        )
        max_len = max(64, (window_size + 3) // 4 + 4)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        self.blocks = nn.ModuleList([ConformerBlock(d_model, nhead, dim_ff, conv_k=7, dropout=dropout) for _ in range(num_layers)])
        self.attn_pool = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.Tanh(), nn.Linear(d_model // 2, 1))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model * 3, n_classes))

    def forward(self, x):
        # x: (B, C, T)
        h = torch.cat([self.b3(x), self.b7(x), self.b15(x)], dim=1)
        h = self.sub(h).transpose(1, 2)  # (B, T', D)
        h = h + self.pos_emb[:, :h.size(1), :]
        for blk in self.blocks:
            h = blk(h)
        w = torch.softmax(self.attn_pool(h), dim=1)
        p_attn = (h * w).sum(dim=1)
        p_mean = h.mean(dim=1)
        p_max = h.max(dim=1).values
        return self.head(torch.cat([p_attn, p_mean, p_max], dim=1))
