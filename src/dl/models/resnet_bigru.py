import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock1D(nn.Module):
    def __init__(self, ch: int, r: int = 8):
        super().__init__()
        mid = max(8, ch // r)
        self.fc1 = nn.Linear(ch, mid)
        self.fc2 = nn.Linear(mid, ch)

    def forward(self, x):
        s = x.mean(dim=2)
        s = torch.sigmoid(self.fc2(F.silu(self.fc1(s)))).unsqueeze(2)
        return x * s


class ResBlock1D(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 5, stride: int = 2, dropout: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_out, k, stride=stride, padding=k // 2, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, k, stride=1, padding=k // 2, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.se = SEBlock1D(c_out)
        self.drop = nn.Dropout(dropout)
        self.short = (
            nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm1d(c_out))
            if (c_in != c_out or stride != 1)
            else nn.Identity()
        )

    def forward(self, x):
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.se(self.bn2(self.conv2(h)))
        return F.silu(h + self.short(x))


class ResNetBiGRU(nn.Module):
    """Server-side FP32 Multi-Scale SE-ResNet1D + BiGRU + Attentive Pooling."""

    def __init__(self, n_channels: int, window_size: int, n_classes: int, cfg: dict):
        super().__init__()
        stem_c = int(cfg.get("stem_c", 32))
        chs = list(cfg.get("channels", [96, 160, 192]))
        gru_h = int(cfg.get("gru_hidden", 96))
        drop = float(cfg.get("dropout", 0.25))

        self.b3 = nn.Sequential(nn.Conv1d(n_channels, stem_c, 3, padding=1, bias=False), nn.BatchNorm1d(stem_c), nn.SiLU())
        self.b7 = nn.Sequential(nn.Conv1d(n_channels, stem_c, 7, padding=3, bias=False), nn.BatchNorm1d(stem_c), nn.SiLU())
        self.b15 = nn.Sequential(nn.Conv1d(n_channels, stem_c, 15, padding=7, bias=False), nn.BatchNorm1d(stem_c), nn.SiLU())

        c_prev = stem_c * 3
        blocks = []
        for i, c_out in enumerate(chs):
            k = 5 if i < 2 else 3
            blocks.append(ResBlock1D(c_prev, c_out, k=k, stride=2, dropout=drop * 0.4))
            c_prev = c_out
        self.backbone = nn.Sequential(*blocks)

        self.gru = nn.GRU(c_prev, gru_h, num_layers=1, batch_first=True, bidirectional=True)
        d_feat = gru_h * 2
        self.attn = nn.Sequential(nn.Linear(d_feat, d_feat // 2), nn.Tanh(), nn.Linear(d_feat // 2, 1))
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(d_feat * 3, n_classes))

    def forward(self, x):
        # x: (B, C, T)
        h = torch.cat([self.b3(x), self.b7(x), self.b15(x)], dim=1)
        h = self.backbone(h)          # (B, c_prev, T')
        h = h.permute(0, 2, 1)        # (B, T', c_prev)
        h, _ = self.gru(h)            # (B, T', 2*gru_h)
        w = torch.softmax(self.attn(h), dim=1)
        p_attn = (h * w).sum(dim=1)
        p_mean = h.mean(dim=1)
        p_max = h.max(dim=1).values
        return self.head(torch.cat([p_attn, p_mean, p_max], dim=1))
