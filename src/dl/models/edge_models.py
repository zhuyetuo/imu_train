"""
GR5155 / Cortex-M4F 端侧 3 轴 25Hz 轻量模型家族（全部严格兼容 CMSIS-NN + int8 量化，15~28 KB）：

1. DSCNN1D       (arch="ds_cnn")       : MobileNet 风格深度可分离 1D-CNN（极低 MAC / 极低 RAM）
2. TinyMSTCN1D   (arch="tiny_mstcn")   : 因果空洞多阶段 TCN（纯 1D 卷积，4~6s 视野 + 0.25s 精准起止边界）
3. TinyCNNGRU1D  (arch="tiny_cnn_gru") : 轻量 DS-CNN 前端 + 1 层单向 GRU(hidden=32，流式隐状态仅 128B RAM)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _DSConv1dBlock(nn.Module):
    """Depthwise Conv1d + Pointwise 1x1 Conv1d + BN + ReLU6（可选残差）"""
    def __init__(self, in_ch: int, out_ch: int, k: int = 5, stride: int = 1, dilation: int = 1, causal: bool = False):
        super().__init__()
        self.causal = causal
        self.pad = (k - 1) * dilation if causal else ((k - 1) * dilation) // 2
        self.dw = nn.Conv1d(
            in_ch, in_ch, kernel_size=k, stride=stride,
            padding=0 if causal else self.pad, dilation=dilation, groups=in_ch, bias=False,
        )
        self.bn1 = nn.BatchNorm1d(in_ch)
        self.pw = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU6(inplace=True)
        self.use_res = (in_ch == out_ch and stride == 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x, (self.pad, 0)) if (self.causal and self.pad > 0) else x
        h = self.act(self.bn1(self.dw(h)))
        h = self.bn2(self.pw(h))
        if self.use_res:
            h = h + x
        return self.act(h)


class DSCNN1D(nn.Module):
    """架构 1：深度可分离 1D-CNN（~14 KB int8）"""
    def __init__(self, n_channels: int, window_size: int, n_classes: int, cfg: dict | None = None):
        super().__init__()
        cfg = cfg or {}
        ch = list(cfg.get("channels") or [24, 32, 48, 48, 64])
        dropout = float(cfg.get("dropout", 0.15))
        self.stem = nn.Sequential(
            nn.Conv1d(n_channels, ch[0], kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(ch[0]),
            nn.ReLU6(inplace=True),
        )
        blocks = []
        strides = [2, 2, 1, 1]
        kernels = [5, 5, 7, 5]
        c_prev = ch[0]
        for idx, c_out in enumerate(ch[1:]):
            st = strides[idx] if idx < len(strides) else 1
            ks = kernels[idx] if idx < len(kernels) else 5
            blocks.append(_DSConv1dBlock(c_prev, c_out, k=ks, stride=st, causal=False))
            c_prev = c_out
        self.blocks = nn.Sequential(*blocks)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(c_prev, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        h = self.blocks(self.stem(x))
        h = h.mean(dim=-1)
        return self.fc(self.drop(h))


class _CausalDilatedStage(nn.Module):
    """因果空洞深度可分离 TCN 阶段"""
    def __init__(self, in_ch: int, hidden_ch: int, out_ch: int, dilations: list[int], k: int = 3, dropout: float = 0.15):
        super().__init__()
        self.proj_in = nn.Sequential(
            nn.Conv1d(in_ch, hidden_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(hidden_ch),
            nn.ReLU6(inplace=True),
        )
        self.layers = nn.ModuleList([
            _DSConv1dBlock(hidden_ch, hidden_ch, k=k, stride=1, dilation=d, causal=True)
            for d in dilations
        ])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Conv1d(hidden_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj_in(x)
        for layer in self.layers:
            h = layer(h)
        return self.head(self.drop(h))  # (B, out_ch, T)


class TinyMSTCN1D(nn.Module):
    """架构 2：轻量因果多阶段 TCN（Tiny-MSTCN，~20 KB int8，支持逐帧输出与中心/末端聚焦池化）"""
    def __init__(self, n_channels: int, window_size: int, n_classes: int, cfg: dict | None = None):
        super().__init__()
        cfg = cfg or {}
        d1 = int(cfg.get("d_stage1", 32))
        d2 = int(cfg.get("d_stage2", 24))
        dil1 = list(cfg.get("dilations_stage1") or [1, 2, 4, 8])
        dil2 = list(cfg.get("dilations_stage2") or [1, 2, 4])
        dropout = float(cfg.get("dropout", 0.15))
        self.focus = str(cfg.get("focus", "tail"))  # "tail" (因果流式末端聚焦) 或 "center"

        self.stem = nn.Sequential(
            nn.Conv1d(n_channels, d1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(d1),
            nn.ReLU6(inplace=True),
        )
        self.stage1 = _CausalDilatedStage(d1, d1, n_classes, dil1, k=3, dropout=dropout)
        self.stage2 = _CausalDilatedStage(n_classes, d2, n_classes, dil2, k=3, dropout=dropout)

    def forward(self, x: torch.Tensor, return_seq: bool = False) -> torch.Tensor:
        # x: (B, C, T)
        h = self.stem(x)                     # (B, d1, T/2)
        logits1 = self.stage1(h)             # (B, n_classes, T/2)
        probs1 = F.softmax(logits1, dim=1)
        logits2 = self.stage2(probs1) + logits1  # 残差精修，抑制帧间抖动
        if return_seq:
            return logits2
        T2 = logits2.shape[-1]
        # 因果末端/中心加权池化：锁紧事件起止边界（不把首尾静止平均进来）
        if self.focus == "center":
            idx = torch.linspace(-1.0, 1.0, T2, device=logits2.device, dtype=logits2.dtype)
            w = torch.exp(-0.5 * (idx / 0.45) ** 2)
        else:
            # 末端 1/3 聚焦（端侧实时因果推演时对应当前时刻）
            idx = torch.linspace(0.0, 1.0, T2, device=logits2.device, dtype=logits2.dtype)
            w = torch.exp(-0.5 * ((idx - 0.85) / 0.28) ** 2)
        w = w / (w.sum() + 1e-8)
        return (logits2 * w.view(1, 1, T2)).sum(dim=-1)


class TinyCNNGRU1D(nn.Module):
    """架构 3：轻量 DS-CNN 前端 + 1 层单向 GRU(hidden=32)（~18 KB int8，流式隐状态仅 128B RAM）"""
    def __init__(self, n_channels: int, window_size: int, n_classes: int, cfg: dict | None = None):
        super().__init__()
        cfg = cfg or {}
        c1 = int(cfg.get("c1", 24))
        c2 = int(cfg.get("c2", 32))
        gru_h = int(cfg.get("gru_hidden", 32))
        dropout = float(cfg.get("dropout", 0.15))

        self.stem = nn.Sequential(
            nn.Conv1d(n_channels, c1, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(c1),
            nn.ReLU6(inplace=True),
            _DSConv1dBlock(c1, c2, k=5, stride=2, causal=False),
            _DSConv1dBlock(c2, c2, k=3, stride=1, causal=False),
        )
        self.gru = nn.GRU(
            input_size=c2, hidden_size=gru_h, num_layers=1,
            batch_first=True, bidirectional=False,
        )
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(gru_h, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        h = self.stem(x)              # (B, c2, T/4)
        h = h.transpose(1, 2)         # (B, T/4, c2)
        out, h_last = self.gru(h)     # h_last: (1, B, gru_h)
        # 融合末尾隐状态与后半段均值，兼顾实时响应与稳态分类
        feat = 0.6 * h_last.squeeze(0) + 0.4 * out[:, -max(1, out.shape[1] // 2):, :].mean(dim=1)
        return self.fc(self.drop(feat))
