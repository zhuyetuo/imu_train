"""
16s 50Hz Many-to-Many (M2M) 原生流式/重叠相加推理器（供 label_service & App 数据交付使用）：
- 支持新一代 6 分类 24h 全谱系 M2M（m2m_16s_6cls: 静止/未佩戴, 活动/走路, 舔/啃/蹭, 进食/饮水, 甩头/吠叫, 抓挠），
  内置局部静置平直线能量门限 (loc_acc_std >= 0.022g) + 舔啃/进食竞争类别抑制 (p_抓挠 > max(p_舔啃, p_进食))
  + 片段均值置信度过滤 (min_mean)，彻底根除未佩戴平直线/拿起瞬态及理毛误报；
- 同时向后兼容第一代二分类 m2m_16s 权重。
"""

import datetime as dt
import json
import os
import threading
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WIN_IN = 800       # 16.0s @ 50Hz
STEP_OUT = 200     # 0.08s/step
COLS_3AX = [0, 1, 2, 6, 7, 8, 9]


class _Stem4(nn.Module):
    def __init__(self, in_ch: int, d: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, d // 2, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(d // 2), nn.GELU(),
            nn.Conv1d(d // 2, d, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(d), nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class _DilResBlock(nn.Module):
    def __init__(self, d: int, dilation: int, dropout: float = 0.15):
        super().__init__()
        self.conv = nn.Conv1d(d, d, 3, padding=dilation, dilation=dilation)
        self.norm = nn.GroupNorm(8, d)
        self.pw = nn.Conv1d(d, d, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = F.gelu(self.norm(self.conv(x)))
        h = self.drop(self.pw(h))
        return x + h


class _CausalDilBlock(nn.Module):
    def __init__(self, d: int, dilation: int, dropout: float = 0.12):
        super().__init__()
        self.pad = 2 * dilation
        self.dw = nn.Conv1d(d, d, 3, dilation=dilation, groups=d, bias=False)
        self.pw = nn.Conv1d(d, d, 1, bias=True)
        self.bn = nn.BatchNorm1d(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = F.pad(x, (self.pad, 0))
        h = F.relu6(self.bn(self.dw(h)))
        h = self.drop(self.pw(h))
        return x + h


# ── Legacy Binary 16s M2M Models ──
class ASFormerM2M(nn.Module):
    def __init__(self, in_ch: int = 10, d: int = 96, n_heads: int = 4, dropout: float = 0.15):
        super().__init__()
        self.stem = _Stem4(in_ch, d)
        self.enc_tcn = nn.Sequential(*[_DilResBlock(d, dl, dropout) for dl in (1, 2, 4, 8, 16)])
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=n_heads, dim_feedforward=d * 2,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.enc_tr = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head1 = nn.Conv1d(d, 1, 1)
        self.dec_in = nn.Conv1d(d + 1, d, 1)
        self.dec_tcn = nn.Sequential(*[_DilResBlock(d, dl, dropout) for dl in (1, 2, 4, 8)])
        self.head2 = nn.Conv1d(d, 1, 1)

    def forward(self, x):
        h = self.enc_tcn(self.stem(x))
        h = self.enc_tr(h.transpose(1, 2)).transpose(1, 2)
        o1 = self.head1(h).squeeze(1)
        p1 = torch.sigmoid(o1).unsqueeze(1)
        h2 = self.dec_tcn(self.dec_in(torch.cat([h, p1], dim=1)))
        o2 = self.head2(h2).squeeze(1)
        return o2, [o1, o2], None


class MSTCNppM2M(nn.Module):
    def __init__(self, in_ch: int = 10, d: int = 96, dropout: float = 0.15):
        super().__init__()
        self.stem = _Stem4(in_ch, d)
        self.s1 = nn.Sequential(*[_DilResBlock(d, dl, dropout) for dl in (1, 2, 4, 8, 16, 32)])
        self.h1 = nn.Conv1d(d, 1, 1)
        self.s2_in = nn.Conv1d(1, d, 1)
        self.s2 = nn.Sequential(*[_DilResBlock(d, dl, dropout) for dl in (1, 2, 4, 8, 16)])
        self.h2 = nn.Conv1d(d, 1, 1)
        self.s3_in = nn.Conv1d(1, d, 1)
        self.s3 = nn.Sequential(*[_DilResBlock(d, dl, dropout) for dl in (1, 2, 4, 8)])
        self.h3 = nn.Conv1d(d, 1, 1)

    def forward(self, x):
        h = self.s1(self.stem(x))
        o1 = self.h1(h).squeeze(1)
        o2 = self.h2(self.s2(self.s2_in(torch.sigmoid(o1).unsqueeze(1)))).squeeze(1)
        o3 = self.h3(self.s3(self.s3_in(torch.sigmoid(o2).unsqueeze(1)))).squeeze(1)
        return o3, [o1, o2, o3], None


class ActionFormerBdyM2M(nn.Module):
    def __init__(self, in_ch: int = 10, d: int = 96, n_heads: int = 4, dropout: float = 0.15):
        super().__init__()
        self.stem = _Stem4(in_ch, d)
        self.b1 = nn.Sequential(_DilResBlock(d, 1, dropout), _DilResBlock(d, 2, dropout))
        self.b2 = nn.Sequential(_DilResBlock(d, 4, dropout), _DilResBlock(d, 8, dropout))
        self.b3 = nn.Sequential(_DilResBlock(d, 16, dropout))
        self.fuse = nn.Conv1d(d * 3, d, 1)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=n_heads, dim_feedforward=d * 2,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.cls_head = nn.Conv1d(d, 1, 1)
        self.bdy_head = nn.Conv1d(d, 1, 1)

    def forward(self, x):
        h0 = self.stem(x)
        h1 = self.b1(h0); h2 = self.b2(h1); h3 = self.b3(h2)
        h = F.gelu(self.fuse(torch.cat([h1, h2, h3], dim=1)))
        h = self.tr(h.transpose(1, 2)).transpose(1, 2)
        o = self.cls_head(h).squeeze(1)
        bdy = self.bdy_head(h).squeeze(1)
        return o, [o], bdy


class FixedConformerBlock(nn.Module):
    def __init__(self, d: int, n_heads: int = 4, k: int = 15, dropout: float = 0.15):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.ff1 = nn.Sequential(nn.Linear(d, d * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d * 2, d), nn.Dropout(dropout))
        self.n2 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.n3 = nn.LayerNorm(d)
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.pw1 = nn.Conv1d(d, d * 2, 1)
        self.pw2 = nn.Conv1d(d, d, 1)
        self.bn = nn.BatchNorm1d(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + 0.5 * self.ff1(self.n1(x))
        xn = self.n2(x)
        x = x + self.drop(self.attn(xn, xn, xn, need_weights=False)[0])
        c = self.n3(x).transpose(1, 2)
        c = F.glu(self.pw1(c), dim=1)
        c = self.drop(self.pw2(F.silu(self.bn(self.dw(c)))))
        return x + c.transpose(1, 2)


class FixedConformerM2M(nn.Module):
    def __init__(self, in_ch: int = 10, d: int = 96, n_heads: int = 4, dropout: float = 0.15):
        super().__init__()
        self.stem = _Stem4(in_ch, d)
        self.blocks = nn.Sequential(*[FixedConformerBlock(d, n_heads, k=15, dropout=dropout) for _ in range(3)])
        self.head = nn.Conv1d(d, 1, 1)

    def forward(self, x):
        h = self.blocks(self.stem(x).transpose(1, 2)).transpose(1, 2)
        o = self.head(h).squeeze(1)
        return o, [o], None


class EdgeCausalMSTCNM2M(nn.Module):
    def __init__(self, in_ch: int = 7, d: int = 32, dropout: float = 0.12):
        super().__init__()
        self.s_c1 = nn.Conv1d(in_ch, d // 2, 4, stride=2, bias=False)
        self.s_b1 = nn.BatchNorm1d(d // 2)
        self.s_c2 = nn.Conv1d(d // 2, d, 4, stride=2, bias=False)
        self.s_b2 = nn.BatchNorm1d(d)
        self.s1 = nn.Sequential(*[_CausalDilBlock(d, dl, dropout) for dl in (1, 2, 4, 8, 16, 32)])
        self.h1 = nn.Conv1d(d, 1, 1)
        self.s2_in = nn.Conv1d(d + 1, d, 1)
        self.s2 = nn.Sequential(*[_CausalDilBlock(d, dl, dropout) for dl in (1, 2, 4, 8, 16)])
        self.h2 = nn.Conv1d(d, 1, 1)

    def forward(self, x):
        h = F.relu6(self.s_b1(self.s_c1(F.pad(x, (2, 0)))))
        h = F.relu6(self.s_b2(self.s_c2(F.pad(h, (2, 0)))))
        h = self.s1(h)
        o1 = self.h1(h).squeeze(1)
        h2 = self.s2(self.s2_in(torch.cat([h, torch.sigmoid(o1).unsqueeze(1)], dim=1)))
        o2 = self.h2(h2).squeeze(1)
        return o2, [o1, o2], None


# ── New 6-Class 24h-Complete 16s M2M Models (SSL-v4) ──
class MSTCNpp6ClsM2M(nn.Module):
    def __init__(self, in_ch: int = 10, d: int = 96, n_cls: int = 6, dropout: float = 0.15):
        super().__init__()
        self.stem = _Stem4(in_ch, d)
        self.s1 = nn.Sequential(*[_DilResBlock(d, dl, dropout) for dl in (1, 2, 4, 8, 16, 32)])
        self.h1 = nn.Conv1d(d, n_cls, 1)
        self.s2_in = nn.Conv1d(d + n_cls, d, 1)
        self.s2 = nn.Sequential(*[_DilResBlock(d, dl, dropout) for dl in (1, 2, 4, 8, 16)])
        self.h2 = nn.Conv1d(d, n_cls, 1)
        self.s3_in = nn.Conv1d(d + n_cls, d, 1)
        self.s3 = nn.Sequential(*[_DilResBlock(d, dl, dropout) for dl in (1, 2, 4, 8)])
        self.h3 = nn.Conv1d(d, n_cls, 1)

    def forward(self, x):
        h0 = self.stem(x)
        h1 = self.s1(h0)
        o1 = self.h1(h1)
        h2 = self.s2(self.s2_in(torch.cat([h1, F.softmax(o1, dim=1)], dim=1)))
        o2 = self.h2(h2)
        h3 = self.s3(self.s3_in(torch.cat([h2, F.softmax(o2, dim=1)], dim=1)))
        o3 = self.h3(h3)
        return o3, [o1, o2, o3]


class ASFormer6ClsM2M(nn.Module):
    def __init__(self, in_ch: int = 10, d: int = 96, n_cls: int = 6, n_heads: int = 4, dropout: float = 0.15):
        super().__init__()
        self.stem = _Stem4(in_ch, d)
        self.enc_tcn = nn.Sequential(*[_DilResBlock(d, dl, dropout) for dl in (1, 2, 4, 8, 16)])
        enc_layer = nn.TransformerEncoderLayer(d_model=d, nhead=n_heads, dim_feedforward=d * 2, dropout=dropout, activation="gelu", batch_first=True)
        self.enc_tr = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.h1 = nn.Conv1d(d, n_cls, 1)
        self.dec_in = nn.Conv1d(d + n_cls, d, 1)
        self.dec_tcn = nn.Sequential(*[_DilResBlock(d, dl, dropout) for dl in (1, 2, 4, 8)])
        self.h2 = nn.Conv1d(d, n_cls, 1)

    def forward(self, x):
        h = self.enc_tcn(self.stem(x))
        h = self.enc_tr(h.transpose(1, 2)).transpose(1, 2)
        o1 = self.h1(h)
        h2 = self.dec_tcn(self.dec_in(torch.cat([h, F.softmax(o1, dim=1)], dim=1)))
        o2 = self.h2(h2)
        return o2, [o1, o2]


class ActionFormer6ClsM2M(nn.Module):
    def __init__(self, in_ch: int = 10, d: int = 96, n_cls: int = 6, n_heads: int = 4, dropout: float = 0.15):
        super().__init__()
        self.stem = _Stem4(in_ch, d)
        self.b1 = nn.Sequential(_DilResBlock(d, 1, dropout), _DilResBlock(d, 2, dropout))
        self.b2 = nn.Sequential(_DilResBlock(d, 4, dropout), _DilResBlock(d, 8, dropout))
        self.b3 = nn.Sequential(_DilResBlock(d, 16, dropout))
        self.fuse = nn.Conv1d(d * 3, d, 1)
        enc_layer = nn.TransformerEncoderLayer(d_model=d, nhead=n_heads, dim_feedforward=d * 2, dropout=dropout, activation="gelu", batch_first=True)
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.h1 = nn.Conv1d(d, n_cls, 1)
        self.s2_in = nn.Conv1d(d + n_cls, d, 1)
        self.s2 = nn.Sequential(*[_DilResBlock(d, dl, dropout) for dl in (1, 2, 4, 8)])
        self.h2 = nn.Conv1d(d, n_cls, 1)

    def forward(self, x):
        h0 = self.stem(x)
        h1 = self.b1(h0); h2 = self.b2(h1); h3 = self.b3(h2)
        h = F.gelu(self.fuse(torch.cat([h1, h2, h3], dim=1)))
        h = self.tr(h.transpose(1, 2)).transpose(1, 2)
        o1 = self.h1(h)
        o2 = self.h2(self.s2(self.s2_in(torch.cat([h, F.softmax(o1, dim=1)], dim=1))))
        return o2, [o1, o2]


class EdgeCausalMSTCN6ClsM2M(nn.Module):
    def __init__(self, in_ch: int = 7, d: int = 48, n_cls: int = 6, dropout: float = 0.10):
        super().__init__()
        self.s_c1 = nn.Conv1d(in_ch, d // 2, 4, stride=2, bias=False)
        self.s_b1 = nn.BatchNorm1d(d // 2)
        self.s_c2 = nn.Conv1d(d // 2, d, 4, stride=2, bias=False)
        self.s_b2 = nn.BatchNorm1d(d)
        self.s1 = nn.Sequential(*[_CausalDilBlock(d, dl, dropout) for dl in (1, 2, 4, 8, 16, 32)])
        self.h1 = nn.Conv1d(d, n_cls, 1)
        self.s2_in = nn.Conv1d(d + n_cls, d, 1)
        self.s2 = nn.Sequential(*[_CausalDilBlock(d, dl, dropout) for dl in (1, 2, 4, 8, 16)])
        self.h2 = nn.Conv1d(d, n_cls, 1)

    def forward(self, x):
        h = F.relu6(self.s_b1(self.s_c1(F.pad(x, (2, 0)))))
        h = F.relu6(self.s_b2(self.s_c2(F.pad(h, (2, 0)))))
        h = self.s1(h)
        o1 = self.h1(h)
        h2 = self.s2(self.s2_in(torch.cat([h, F.softmax(o1, dim=1)], dim=1)))
        o2 = self.h2(h2)
        return o2, [o1, o2]


def _build_arch(arch: str, in_ch: int, cfg: dict) -> nn.Module:
    d = int(cfg.get("d", 32 if "edge" in arch else 96))
    dropout = float(cfg.get("dropout", 0.10 if "6cls" in arch and "edge" in arch else (0.12 if "edge" in arch else 0.15)))
    n_heads = int(cfg.get("n_heads", 4))
    n_cls = int(cfg.get("n_cls", 6))
    if arch == "edge_causal_mstcn_6cls_m2m":
        return EdgeCausalMSTCN6ClsM2M(in_ch=in_ch, d=d, n_cls=n_cls, dropout=dropout)
    if arch == "ms_tcnpp_6cls_m2m":
        return MSTCNpp6ClsM2M(in_ch=in_ch, d=d, n_cls=n_cls, dropout=dropout)
    if arch == "asformer_6cls_m2m":
        return ASFormer6ClsM2M(in_ch=in_ch, d=d, n_cls=n_cls, n_heads=n_heads, dropout=dropout)
    if arch == "actionformer_6cls_m2m":
        return ActionFormer6ClsM2M(in_ch=in_ch, d=d, n_cls=n_cls, n_heads=n_heads, dropout=dropout)
    if arch == "edge_causal_mstcn_m2m":
        return EdgeCausalMSTCNM2M(in_ch=in_ch, d=d, dropout=dropout)
    if arch == "ms_tcnpp_m2m":
        return MSTCNppM2M(in_ch=in_ch, d=d, dropout=dropout)
    if arch == "actionformer_bdy_m2m":
        return ActionFormerBdyM2M(in_ch=in_ch, d=d, n_heads=n_heads, dropout=dropout)
    if arch == "asformer_m2m":
        return ASFormerM2M(in_ch=in_ch, d=d, n_heads=n_heads, dropout=dropout)
    if arch == "conformer_m2m":
        return FixedConformerM2M(in_ch=in_ch, d=d, n_heads=n_heads, dropout=dropout)
    raise ValueError(f"Unknown m2m_16s arch: {arch}")


def _local_acc_std_1d(X_raw10: np.ndarray, n_out: int) -> np.ndarray:
    if len(X_raw10) == 0 or n_out <= 0:
        return np.zeros(max(0, n_out), dtype=np.float32)
    acc_m = np.linalg.norm(X_raw10[:, :3], axis=1)
    ap = np.pad(acc_m, (18, 22), mode="edge")
    idx = np.arange(0, n_out * 4, 4)[:, None] + np.arange(40)[None, :]
    idx = np.minimum(idx, len(ap) - 1)
    return ap[idx].std(axis=1).astype(np.float32)


def _step_trot_hi_shares_1d(X_raw10: np.ndarray, n_out: int) -> tuple[np.ndarray, np.ndarray]:
    if len(X_raw10) == 0 or n_out <= 0:
        z = np.zeros(max(0, n_out), dtype=np.float32)
        return z, z
    acc3 = X_raw10[:, :3].astype(np.float32)
    ap = np.pad(acc3, ((62, 66), (0, 0)), mode="edge")
    idx = np.arange(0, n_out * 4, 4)[:, None] + np.arange(128)[None, :]
    idx = np.minimum(idx, len(ap) - 1)
    w = ap[idx]
    w = (w - w.mean(axis=1, keepdims=True)) * np.hanning(128).astype(np.float32)[None, :, None]
    sp = (np.abs(np.fft.rfft(w, axis=1)) ** 2).sum(axis=2)
    e_tot  = np.maximum(sp[:, 2:62].sum(axis=1), 1e-8)
    e_trot = sp[:, 8:12].sum(axis=1)
    e_hi   = sp[:, 24:62].sum(axis=1)
    return (e_trot / e_tot).astype(np.float32), (e_hi / e_tot).astype(np.float32)



_SENT_STEP_SAMPLES = 32   # 0.64s @ 50Hz
_SENT_STEP_TOKENS  = 8    # 8 * 0.08s = 0.64s
_SENT_WIN          = 128  # 2.56s @ 50Hz (128-pt rFFT)
_SENT_HANN128      = np.hanning(_SENT_WIN).astype(np.float32)


def _extract_mcu_sentinel_features_seq(X7: np.ndarray) -> np.ndarray:
    """44-dim causal 3-axis 50Hz MCU features at 0.64s steps for the 3.2KB LightGBM sentinel."""
    T = len(X7)
    n_tok = T // 4
    n_sub = (n_tok + _SENT_STEP_TOKENS - 1) // _SENT_STEP_TOKENS
    if n_sub <= 0:
        return np.zeros((0, 44), dtype=np.float32)
    pad_l = _SENT_WIN - _SENT_STEP_SAMPLES
    pad_r = max(0, (n_sub - 1) * _SENT_STEP_SAMPLES + _SENT_WIN - pad_l - T)
    Xp = np.pad(X7.astype(np.float32), ((pad_l, pad_r), (0, 0)), mode="edge")
    idx = (np.arange(n_sub) * _SENT_STEP_SAMPLES)[:, None] + np.arange(_SENT_WIN)[None, :]
    W = Xp[idx]

    feats = []
    W5 = W[:, :, :5]
    mu5 = W5.mean(axis=1)
    dif5 = W5 - mu5[:, None, :]
    std5 = np.sqrt((dif5 ** 2).mean(axis=1) + 1e-10)
    ptp5 = W5.max(axis=1) - W5.min(axis=1)
    mad5 = np.abs(dif5).mean(axis=1)
    skew5 = np.clip((dif5 ** 3).mean(axis=1) / (std5 ** 3 + 1e-5), -6.0, 6.0)
    feats.extend([mu5, std5, ptp5, mad5, skew5])

    Wp = W[:, :, 5:7]
    feats.extend([Wp.mean(axis=1), Wp.std(axis=1)])

    acc3 = (W[:, :, :3] - mu5[:, None, :3]) * _SENT_HANN128[None, :, None]
    sp3 = (np.abs(np.fft.rfft(acc3, axis=1)) ** 2).sum(axis=2)
    etot = np.maximum(sp3[:, 2:62].sum(axis=1), 1e-8)
    b_slow = sp3[:, 2:6].sum(axis=1) / etot
    b_walk = sp3[:, 6:8].sum(axis=1) / etot
    b_trot = sp3[:, 8:12].sum(axis=1) / etot
    b_scr1 = sp3[:, 12:20].sum(axis=1) / etot
    b_scr2 = sp3[:, 20:31].sum(axis=1) / etot
    b_hi   = sp3[:, 31:62].sum(axis=1) / etot
    peak3  = sp3[:, 2:62].max(axis=1) / etot
    trot_hi_ratio = b_trot / (b_hi + b_scr2 + 0.02)
    feats.append(np.stack([
        np.log1p(etot), b_slow, b_walk, b_trot, b_scr1, b_scr2, b_hi, peak3, trot_hi_ratio
    ], axis=1))

    am = (W[:, :, 3] - mu5[:, None, 3]) * _SENT_HANN128[None, :]
    spm = np.abs(np.fft.rfft(am, axis=1)) ** 2
    em_tot = np.maximum(spm[:, 2:62].sum(axis=1), 1e-8)
    em_scr = spm[:, 7:20].sum(axis=1) / em_tot
    em_trot2 = spm[:, 15:24].sum(axis=1) / em_tot
    feats.append(np.stack([em_scr, em_trot2], axis=1))

    am_std = std5[:, 3]
    K = 13
    ap_hist = np.pad(am_std, (K - 1, 0), mode="edge")
    tp_hist = np.pad(b_trot, (K - 1, 0), mode="edge")
    h_idx = np.arange(n_sub)[:, None] + np.arange(K)[None, :]
    h_std = ap_hist[h_idx]
    h_trt = tp_hist[h_idx]
    feats.append(np.stack([
        (h_std >= 0.15).mean(axis=1),
        (h_std < 0.025).mean(axis=1),
        h_std.mean(axis=1),
        h_trt.mean(axis=1),
    ], axis=1))

    F_out = np.concatenate(feats, axis=1).astype(np.float32)
    return np.nan_to_num(F_out, nan=0.0, posinf=10.0, neginf=-10.0)


class M2M16sRunner:
    def __init__(self, models_with_weights: list[tuple[nn.Module, float]], device: torch.device, meta: dict):
        self.models = models_with_weights
        self.device = device
        self.meta = meta
        self.is_6cls = (meta.get("pipeline") == "m2m_16s_6cls") or ("6cls" in str(meta.get("arch", "")))
        self.ch_mean = np.asarray(meta["ch_mean"], dtype=np.float32)
        self.ch_std = np.maximum(np.asarray(meta["ch_std"], dtype=np.float32), 1e-6)
        self.n_channels = int(meta["n_channels"])
        self.thr = float(meta.get("thr", 0.62))
        self.min_mean = float(meta.get("min_mean", self.thr + 0.05 if self.is_6cls else 0.0))
        self.min_dur = float(meta.get("min_dur", 2.0))
        self.merge_gap = float(meta.get("merge_gap", 0.80 if self.is_6cls else 1.5))
        self.static_std_min = float(meta.get("static_std_min", 0.022))
        self.valley_split = bool(meta.get("valley_split", self.is_6cls))
        self.use_trot_guard = bool(meta.get("use_trot_guard", False))
        self.sentinel_booster = None
        self.sentinel_thr = 0.04
        self.sentinel_pad_sub = 4
        self.sentinel_min_std = 0.022
        sent_cfg = meta.get("ml_sentinel")
        if isinstance(sent_cfg, dict) and sent_cfg.get("booster_path"):
            import lightgbm as lgb
            bpath = str(sent_cfg["booster_path"])
            if os.path.exists(bpath):
                self.sentinel_booster = lgb.Booster(model_file=bpath)
                self.sentinel_thr = float(sent_cfg.get("thr", 0.04))
                self.sentinel_pad_sub = int(sent_cfg.get("pad_sub", 4))
                self.sentinel_min_std = float(sent_cfg.get("min_std", 0.022))
        self.lock = threading.Lock()

    def predict_probs_6cls(self, X_raw_ch: np.ndarray, good: np.ndarray, n_out: int) -> np.ndarray:
        T = len(X_raw_ch)
        if T < WIN_IN or n_out <= 0:
            out = np.zeros((max(0, n_out), 6), dtype=np.float32)
            out[:, 0] = 1.0
            return out
        X_norm = (X_raw_ch.astype(np.float32) - self.ch_mean) / self.ch_std
        p_sum = np.zeros((n_out, 6), dtype=np.float32)
        w_sum = np.zeros((n_out, 1), dtype=np.float32)
        win_w = (np.hanning(STEP_OUT).astype(np.float32) + 0.05)[:, None]
        starts = list(range(0, T - WIN_IN + 1, 400))
        if not starts or starts[-1] < T - WIN_IN:
            starts.append(max(0, T - WIN_IN))
        vs = [s for s in starts if good[s:s + WIN_IN].mean() > 0.2]
        awake_tok = None
        if self.sentinel_booster is not None and vs:
            F_sub = _extract_mcu_sentinel_features_seq(X_raw_ch[:, :7])
            if len(F_sub) > 0:
                std_sub = F_sub[:, 8]
                act_m = std_sub >= self.sentinel_min_std
                p_sub = np.zeros(len(F_sub), dtype=np.float32)
                if act_m.any():
                    z = self.sentinel_booster.predict(F_sub[act_m])
                    p_sub[act_m] = (1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))).astype(np.float32)
                trig = act_m & (p_sub >= self.sentinel_thr)
                if self.sentinel_pad_sub > 0:
                    kern = np.ones(2 * self.sentinel_pad_sub + 1, dtype=np.int32)
                    awake_sub = np.convolve(trig.astype(np.int32), kern, mode="same") > 0
                else:
                    awake_sub = trig
                awake_tok = np.repeat(awake_sub, _SENT_STEP_TOKENS)[:n_out]
                if len(awake_tok) < n_out:
                    awake_tok = np.pad(awake_tok, (0, n_out - len(awake_tok)), mode="edge")
                vs = [s for s in vs if awake_tok[s // 4 : min(n_out, s // 4 + STEP_OUT)].any()]
        if not vs:
            p_sum[:, 0] = 1.0
            return p_sum
        tot_w = sum(w for _, w in self.models)
        with self.lock, torch.no_grad():
            for i in range(0, len(vs), 64):
                sb = vs[i:i + 64]
                xb = np.stack([X_norm[s:s + WIN_IN] for s in sb]).transpose(0, 2, 1)
                xt = torch.from_numpy(xb).to(self.device)
                acc_p = 0.0
                for mdl, mw in self.models:
                    out_m = mdl(xt)
                    o = out_m[0]
                    acc_p = acc_p + float(mw) * F.softmax(o, dim=1)
                pr = (acc_p / tot_w).transpose(1, 2).cpu().numpy()
                for s, prow in zip(sb, pr):
                    o0 = s // 4
                    o1 = min(n_out, o0 + STEP_OUT)
                    ln = o1 - o0
                    if ln > 0:
                        p_sum[o0:o1] += prow[:ln] * win_w[:ln]
                        w_sum[o0:o1] += win_w[:ln]
        out_p6 = np.where(w_sum > 0, p_sum / np.maximum(w_sum, 1e-6), np.array([1, 0, 0, 0, 0, 0], dtype=np.float32))
        if awake_tok is not None:
            out_p6[~awake_tok, 5] = 0.0
            out_p6[~awake_tok, 1] = np.maximum(out_p6[~awake_tok, 1], 1.0 - out_p6[~awake_tok, :5].sum(axis=1))
        return out_p6

    def predict_probs_1d(self, X_raw_ch: np.ndarray, good: np.ndarray, n_out: int) -> np.ndarray:
        if self.is_6cls:
            p6 = self.predict_probs_6cls(X_raw_ch, good, n_out)
            p_rival = p6[:, :5].max(axis=1)
            return np.where(p6[:, 5] > p_rival, p6[:, 5], 0.0)
        T = len(X_raw_ch)
        if T < WIN_IN or n_out <= 0:
            return np.zeros(max(0, n_out), dtype=np.float32)
        X_norm = (X_raw_ch.astype(np.float32) - self.ch_mean) / self.ch_std
        p_sum = np.zeros(n_out, dtype=np.float32)
        w_sum = np.zeros(n_out, dtype=np.float32)
        win_w = np.hanning(STEP_OUT).astype(np.float32) + 0.05
        starts = list(range(0, T - WIN_IN + 1, 400))
        if not starts or starts[-1] < T - WIN_IN:
            starts.append(max(0, T - WIN_IN))
        vs = [s for s in starts if good[s:s + WIN_IN].mean() > 0.2]
        if not vs:
            return np.zeros(n_out, dtype=np.float32)
        tot_w = sum(w for _, w in self.models)
        with self.lock, torch.no_grad():
            for i in range(0, len(vs), 64):
                sb = vs[i:i + 64]
                xb = np.stack([X_norm[s:s + WIN_IN] for s in sb]).transpose(0, 2, 1)
                xt = torch.from_numpy(xb).to(self.device)
                acc_p = 0.0
                for mdl, mw in self.models:
                    o = mdl(xt)[0]
                    acc_p = acc_p + float(mw) * torch.sigmoid(o)
                pr = (acc_p / tot_w).cpu().numpy()
                for s, prow in zip(sb, pr):
                    o0 = s // 4
                    o1 = min(n_out, o0 + STEP_OUT)
                    ln = o1 - o0
                    if ln > 0:
                        p_sum[o0:o1] += prow[:ln] * win_w[:ln]
                        w_sum[o0:o1] += win_w[:ln]
        return np.where(w_sum > 0, p_sum / np.maximum(w_sum, 1e-6), 0.0)


def is_m2m_16s_meta(model_path: str) -> bool:
    if not model_path.endswith(".pt"):
        return False
    meta_path = model_path[:-3] + ".json"
    if not os.path.exists(meta_path):
        return False
    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        return meta.get("pipeline") in ("m2m_16s", "m2m_16s_6cls")
    except Exception:
        return False


def load_m2m_16s_bundle(model_path: str) -> dict[str, Any]:
    meta_path = model_path[:-3] + ".json"
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    force_cpu = os.environ.get("INFER_FORCE_CPU") == "1"
    device = torch.device("cpu") if force_cpu else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_ch = int(meta["n_channels"])
    members = meta.get("ensemble_members")
    loaded: list[tuple[nn.Module, float]] = []
    if members:
        for mb in members:
            net = _build_arch(mb["arch"], in_ch, mb.get("model_cfg") or meta.get("model_cfg") or {})
            net.load_state_dict(torch.load(mb["path"], map_location=device, weights_only=False))
            net.to(device).eval()
            loaded.append((net, float(mb.get("weight", 1.0))))
    else:
        net = _build_arch(meta["arch"], in_ch, meta.get("model_cfg") or {})
        net.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
        net.to(device).eval()
        loaded.append((net, 1.0))

    runner = M2M16sRunner(loaded, device, meta)
    low_hz_runner = None
    low_pt = model_path[:-3] + "_16hz.pt"
    low_js = model_path[:-3] + "_16hz.json"
    if os.path.exists(low_pt) and os.path.exists(low_js):
        try:
            with open(low_js, encoding="utf-8") as lf:
                lmeta = json.load(lf)
            lin_ch = int(lmeta["n_channels"])
            lnet = _build_arch(lmeta["arch"], lin_ch, lmeta.get("model_cfg") or {})
            lnet.load_state_dict(torch.load(low_pt, map_location=device, weights_only=False))
            lnet.to(device).eval()
            low_hz_runner = M2M16sRunner([(lnet, 1.0)], device, lmeta)
            print(f"[模型 M2M-16s] 已挂载 <=20Hz 频带对齐子分支: {os.path.basename(low_pt)} thr={low_hz_runner.thr} min_mean={low_hz_runner.min_mean}")
        except Exception as exc:
            print(f"[模型 M2M-16s] 加载 16Hz 子分支失败（跳过）: {exc}")
    classes = meta.get("classes") or ["未佩戴", "静止/休息", "活动", "抓挠"]
    axes = int(meta.get("axes", 3 if in_ch < 8 else 6))
    print(f"[模型 M2M-16s] pipeline={meta.get('pipeline')} arch={meta.get('arch')} members={len(loaded)} "
          f"device={device} axes={axes} thr={runner.thr} min_mean={runner.min_mean} min_dur={runner.min_dur}s")
    return {
        "model": runner,
        "low_hz_model": low_hz_runner,
        "model_path": model_path,
        "m2m_16s": True,
        "classes": classes,
        "is_dl": True,
        "gravity_aligned": True,
        "hz": 50,
        "axes": axes,
        "window_s": 0.4,
        "stride_s": 0.4,
        "label_mode": "m2m_16s",
        "n_channels": in_ch,
        "channel_mode": "inv_pose",
    }


def _fmt_dt(base_dt: dt.datetime, offset_s: float) -> str:
    t = base_dt + dt.timedelta(seconds=float(offset_s))
    return t.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def _split_and_trim_seg(
    i0: int,
    i1: int,
    p_sc: np.ndarray,
    loc_astd: np.ndarray | None,
    stay: float,
    static_min: float = 0.022,
    valley_split: bool = True,
) -> list[tuple[int, int]]:
    if i1 <= i0:
        return []
    if loc_astd is None or not valley_split:
        return [(i0, i1)]

    seg_a = loc_astd[i0:i1 + 1]
    p85 = float(np.percentile(seg_a, 85)) if len(seg_a) else 0.0
    valley_thr = max(0.035, 0.16 * p85)

    sub_ranges: list[tuple[int, int]] = []
    cur_s = i0
    k = i0
    while k <= i1:
        if loc_astd[k] < valley_thr:
            q0 = k
            while k <= i1 and loc_astd[k] < valley_thr:
                k += 1
            q_len = k - q0
            if q_len >= 7 and q0 > cur_s and k <= i1:
                sub_ranges.append((cur_s, q0 - 1))
                cur_s = k
        else:
            k += 1
    if cur_s <= i1:
        sub_ranges.append((cur_s, i1))

    trimmed: list[tuple[int, int]] = []
    for a0, a1 in sub_ranges:
        if a1 <= a0:
            continue
        sub_p85 = float(np.percentile(loc_astd[a0:a1 + 1], 85))
        edge_thr = max(static_min, 0.15 * sub_p85)
        while a0 < a1 and (loc_astd[a0] < edge_thr or p_sc[a0] < stay):
            a0 += 1
        while a1 > a0 and (loc_astd[a1] < edge_thr or p_sc[a1] < stay):
            a1 -= 1
        if a1 > a0:
            trimmed.append((a0, a1))
    return trimmed


def _decode_scratch_segments(
    probs_1d: np.ndarray,
    t_out: np.ndarray,
    thr: float,
    min_dur: float,
    merge_gap: float,
    loc_astd_1d: np.ndarray | None = None,
    static_std_min: float = 0.022,
    min_mean: float = 0.0,
    valley_split: bool = False,
    trot_1d: np.ndarray | None = None,
    hi_1d: np.ndarray | None = None,
    use_trot_guard: bool = False,
):
    p = np.where(loc_astd_1d >= static_std_min, probs_1d, 0.0) if loc_astd_1d is not None else probs_1d
    stay = max(0.24 if valley_split else 0.25, thr - (0.14 if valley_split else 0.15))
    raw_segs = []
    in_s = False
    st = 0
    for i, val in enumerate(p):
        if not in_s:
            if val >= thr:
                in_s = True
                st = i
        else:
            if val < stay:
                raw_segs.append([st, min(len(t_out) - 1, i)])
                in_s = False
    if in_s:
        raw_segs.append([st, len(t_out) - 1])

    merged = []
    for i0, i1 in raw_segs:
        s, e = float(t_out[i0]), float(t_out[i1])
        if merged and (s - merged[-1][1]) <= merge_gap:
            if valley_split and loc_astd_1d is not None:
                g0, g1 = merged[-1][3], i0
                seg_ref = float(np.percentile(loc_astd_1d[merged[-1][2]:i1 + 1], 80))
                gap_min = float(loc_astd_1d[g0:max(g0 + 1, g1)].mean()) if g1 > g0 else seg_ref
                if (s - merged[-1][1]) <= 0.35 or gap_min >= max(0.035, 0.18 * seg_ref):
                    merged[-1][1] = e
                    merged[-1][3] = i1
                else:
                    merged.append([s, e, i0, i1])
            else:
                merged[-1][1] = e
                merged[-1][3] = i1
        else:
            merged.append([s, e, i0, i1])

    out = []
    n_tot = len(t_out)
    for raw_s, raw_e, i0, i1 in merged:
        raw_dur = raw_e - raw_s
        if raw_dur < min_dur:
            continue
        if valley_split and loc_astd_1d is not None:
            if raw_dur >= 5.5:
                subs = _split_and_trim_seg(i0, i1, p, loc_astd_1d, stay, static_std_min, valley_split=True)
                eff_min_dur = min_dur
            else:
                a0, a1 = i0, i1
                sub_p85 = float(np.percentile(loc_astd_1d[a0:a1 + 1], 85))
                edge_thr = max(static_std_min, 0.12 * sub_p85)
                while a0 < a1 and (t_out[a1] - t_out[a0]) > 1.76 and loc_astd_1d[a0] < edge_thr:
                    a0 += 1
                while a1 > a0 and (t_out[a1] - t_out[a0]) > 1.76 and loc_astd_1d[a1] < edge_thr:
                    a1 -= 1
                subs = [(a0, a1)]
                eff_min_dur = 1.65
        else:
            subs = [(i0, i1)]
            eff_min_dur = min_dur

        for a0, a1 in subs:
            s, e = float(t_out[a0]), float(t_out[a1])
            if (e - s) < eff_min_dur:
                continue
            sl = p[a0:max(a0 + 1, a1 + 1)]
            cmean = float(sl.mean())
            if cmean < min_mean:
                continue
            if use_trot_guard and trot_1d is not None and hi_1d is not None and loc_astd_1d is not None:
                m_trot = float(trot_1d[a0:a1 + 1].mean())
                m_hi   = float(hi_1d[a0:a1 + 1].mean())
                ctx0 = max(0, a0 - 100); ctx1 = min(n_tot, a1 + 100)
                roam_ctx = float((loc_astd_1d[ctx0:ctx1] >= 0.16).mean())
                if m_trot >= 0.48 and m_hi <= 0.142 and roam_ctx >= 0.35 and cmean < 0.95:
                    continue
            out.append((s, e, float(sl.max()), cmean, int(len(sl))))
    return out


def infer_one_m2m_16s(bundle: dict[str, Any], full_path: str, missing_holes_fn) -> dict[str, Any]:
    from infer_csv_scratch import downsample, load_csv
    from gravity_align import compute_session_pose_channels, map_channels

    runner: M2M16sRunner = bundle["model"]
    classes: list[str] = bundle["classes"]
    acc, gyro, ts, valid_mask, _null = load_csv(full_path)
    if acc is None or ts is None or len(acc) == 0:
        return {
            "segments": {c: [] for c in classes},
            "windows": [],
            "n_windows": 0,
            "envelope": None,
            "missing_holes": [],
            "grooming": [],
        }

    ts_vals = ts.values.astype("datetime64[ns]")
    zero_mask = (np.abs(acc) < 1e-9).all(axis=1) & (np.abs(gyro) < 1e-9).all(axis=1)
    bad_mask = (~valid_mask) | zero_mask
    missing_holes = missing_holes_fn(ts_vals, bad_mask)

    base_dt = ts.iloc[0].to_pydatetime()
    if base_dt.tzinfo is not None:
        base_dt = base_dt.replace(tzinfo=None)
    t_s = (ts - ts.iloc[0]).dt.total_seconds().to_numpy(dtype=np.float64)
    dt_tot = float(t_s[-1] - t_s[0]) if len(t_s) > 1 else 0.0
    eff_hz = len(acc) / dt_tot if dt_tot > 0 else 50.0

    if eff_hz < 20.0 and dt_tot > 1.0:
        low_rn = bundle.get("low_hz_model")
        if low_rn is None and bundle.get("model_path"):
            mp_base = str(bundle["model_path"])
            lpt, ljs = mp_base[:-3] + "_16hz.pt", mp_base[:-3] + "_16hz.json"
            if os.path.exists(lpt) and os.path.exists(ljs):
                try:
                    with open(ljs, encoding="utf-8") as lf:
                        lmeta = json.load(lf)
                    lnet = _build_arch(lmeta["arch"], int(lmeta["n_channels"]), lmeta.get("model_cfg") or {})
                    lnet.load_state_dict(torch.load(lpt, map_location=runner.device, weights_only=False))
                    lnet.to(runner.device).eval()
                    low_rn = M2M16sRunner([(lnet, 1.0)], runner.device, lmeta)
                    bundle["low_hz_model"] = low_rn
                except Exception:
                    low_rn = None
        if low_rn is not None:
            runner = low_rn

    if eff_hz < 38.0 and dt_tot > 1.0:
        acc_50 = downsample(acc, eff_hz, 50.0, method="poly")
        gyro_50 = downsample(gyro, eff_hz, 50.0, method="poly")
        vm_f = downsample((~bad_mask).astype(np.float32)[:, None], eff_hz, 50.0, method="linear")[:, 0] > 0.5
        t_s50 = np.arange(len(acc_50), dtype=np.float64) / 50.0
    else:
        acc_50 = acc.astype(np.float32)
        gyro_50 = gyro.astype(np.float32)
        vm_f = ~bad_mask
        t_s50 = t_s

    segments_out: dict[str, list[dict[str, Any]]] = {c: [] for c in classes}
    if len(acc_50) < WIN_IN:
        return {
            "segments": segments_out,
            "windows": [],
            "n_windows": 0,
            "envelope": None,
            "missing_holes": missing_holes,
            "grooming": [],
        }

    data6 = np.concatenate([acc_50, gyro_50], axis=1).astype(np.float32)
    pose_full = compute_session_pose_channels(acc_50, hz=50.0, good_mask=vm_f)
    X_raw10 = map_channels(data6[None], "inv_pose", True, pose_windows=pose_full[None])[0].astype(np.float32)
    X_in = X_raw10[:, COLS_3AX] if runner.n_channels == 7 else X_raw10
    n_out = len(X_raw10) // 4
    t_out = t_s50[::4][:n_out]
    loc_astd = _local_acc_std_1d(X_raw10, n_out)
    trot_1d, hi_1d = _step_trot_hi_shares_1d(X_raw10, n_out) if runner.use_trot_guard else (None, None)

    pr = runner.predict_probs_1d(X_in, vm_f, n_out)
    sc_segs = _decode_scratch_segments(
        pr, t_out,
        thr=runner.thr,
        min_dur=runner.min_dur,
        merge_gap=runner.merge_gap,
        loc_astd_1d=loc_astd,
        static_std_min=runner.static_std_min,
        min_mean=runner.min_mean,
        valley_split=runner.valley_split,
        trot_1d=trot_1d,
        hi_1d=hi_1d,
        use_trot_guard=runner.use_trot_guard,
    )

    for s0, e0, cmax, cmean, nw in sc_segs:
        if e0 > s0:
            segments_out.setdefault("抓挠", []).append({
                "start_ts": _fmt_dt(base_dt, s0),
                "end_ts": _fmt_dt(base_dt, e0),
                "conf_max": round(cmax, 4),
                "conf_mean": round(cmean, 4),
                "n_windows": nw,
            })

    gate = runner.meta.get("motion_gate") or {"channel": 2, "notworn_g": 0.000684, "still_g": 0.005}
    g_ch = int(gate.get("channel", 2))
    nw_g = float(gate.get("notworn_g", 0.000684))
    st_g = float(gate.get("still_g", 0.005))

    step_frames = 20  # 0.40s @ 50Hz
    n_blk = len(X_raw10) // step_frames
    windows_out = []
    bg_blocks = []

    for b_i in range(n_blk):
        f0 = b_i * step_frames
        f1 = f0 + step_frames
        t0_b = float(t_s50[f0])
        t1_b = float(t_s50[min(len(t_s50) - 1, f1)])
        if t1_b <= t0_b:
            t1_b = t0_b + 0.4
        o0 = b_i * 5
        o1 = min(n_out, o0 + 5)
        p_sc = float(pr[o0:o1].mean()) if o1 > o0 else 0.0
        ch_std_val = float(X_raw10[f0:f1, g_ch].astype(np.float64).std())

        mid_t = 0.5 * (t0_b + t1_b)
        in_sc = any(s0 <= mid_t <= e0 for s0, e0, _, _, _ in sc_segs)
        if not in_sc:
            p_sc = min(p_sc, 0.35)

        if ch_std_val < nw_g:
            bg_label = "未佩戴"
            p_rem = max(0.0, 1.0 - p_sc)
            p_map = {"未佩戴": p_rem * 0.96, "静止/休息": p_rem * 0.03, "活动": p_rem * 0.01, "抓挠": p_sc}
        elif ch_std_val < st_g:
            bg_label = "静止/休息"
            p_rem = max(0.0, 1.0 - p_sc)
            p_map = {"未佩戴": p_rem * 0.02, "静止/休息": p_rem * 0.93, "活动": p_rem * 0.05, "抓挠": p_sc}
        else:
            bg_label = "活动"
            p_rem = max(0.0, 1.0 - p_sc)
            p_map = {"未佩戴": 0.0, "静止/休息": p_rem * 0.05, "活动": p_rem * 0.95, "抓挠": p_sc}

        win_label = "抓挠" if in_sc else bg_label
        win_conf = p_sc if in_sc else p_map[bg_label]
        windows_out.append({
            "ts": _fmt_dt(base_dt, t0_b),
            "label": win_label,
            "conf": round(float(win_conf), 4),
            "probs": {c: round(float(p_map.get(c, 0.0)), 4) for c in classes},
        })
        if not in_sc:
            bg_blocks.append([t0_b, t1_b, bg_label, float(p_map[bg_label])])

    merged_bg = []
    for t0_b, t1_b, lbl, cf in bg_blocks:
        if merged_bg and merged_bg[-1][2] == lbl and (t0_b - merged_bg[-1][1]) <= 0.15:
            merged_bg[-1][1] = t1_b
            merged_bg[-1][3].append(cf)
        else:
            merged_bg.append([t0_b, t1_b, lbl, [cf]])

    smoothed_bg = []
    for seg in merged_bg:
        if smoothed_bg and (seg[1] - seg[0]) < 1.6 and (seg[0] - smoothed_bg[-1][1]) <= 0.15:
            smoothed_bg[-1][1] = seg[1]
            smoothed_bg[-1][3].extend(seg[3])
        else:
            smoothed_bg.append(seg)

    for s0, e0, lbl, cfs in smoothed_bg:
        if e0 > s0 and lbl in segments_out:
            segments_out[lbl].append({
                "start_ts": _fmt_dt(base_dt, s0),
                "end_ts": _fmt_dt(base_dt, e0),
                "conf_max": round(float(max(cfs)), 4),
                "conf_mean": round(float(sum(cfs) / len(cfs)), 4),
                "n_windows": len(cfs),
            })

    return {
        "segments": segments_out,
        "windows": windows_out,
        "n_windows": len(windows_out),
        "envelope": None,
        "missing_holes": missing_holes,
        "grooming": [],
    }
