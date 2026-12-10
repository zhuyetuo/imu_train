import torch.nn as nn


class CNN(nn.Module):
    def __init__(self, n_channels, window_size, n_classes, cfg):
        super().__init__()
        filters = cfg["filters"]
        k = cfg["kernel_size"]
        drop = cfg["dropout"]
        depthwise = bool(cfg.get("depthwise", False))
        gap = bool(cfg.get("gap", False))
        pools = list(cfg.get("pools") or [2] * len(filters))

        layers = []
        in_ch = n_channels
        out_len = window_size
        for idx, out_ch in enumerate(filters):
            is_last = (idx == len(filters) - 1)
            p_sz = int(pools[idx]) if idx < len(pools) else 2
            pool_mod = nn.AdaptiveAvgPool1d(1) if (gap and is_last) else nn.MaxPool1d(p_sz)
            if not (gap and is_last):
                out_len = out_len // p_sz
            if depthwise and idx > 0:
                layers += [
                    nn.Conv1d(in_ch, in_ch, kernel_size=k, padding=k // 2, groups=in_ch),
                    nn.BatchNorm1d(in_ch),
                    nn.ReLU(),
                    nn.Conv1d(in_ch, out_ch, kernel_size=1, padding=0),
                    nn.BatchNorm1d(out_ch),
                    nn.ReLU(),
                    pool_mod,
                    nn.Dropout(drop),
                ]
            else:
                layers += [
                    nn.Conv1d(in_ch, out_ch, kernel_size=k, padding=k // 2),
                    nn.BatchNorm1d(out_ch),
                    nn.ReLU(),
                    pool_mod,
                    nn.Dropout(drop),
                ]
            in_ch = out_ch

        self.conv = nn.Sequential(*layers)
        if gap:
            flat_dim = in_ch
        else:
            flat_dim = in_ch * max(out_len, 1)
        self.fc = nn.Linear(flat_dim, n_classes)

    def forward(self, x):
        # x: (B, C, T)
        x = self.conv(x)
        x = x.flatten(1)
        return self.fc(x)
