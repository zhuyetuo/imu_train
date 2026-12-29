"""
自家海量无标注 50Hz 6 轴犬类 IMU 自监督预训练（BEBE / Masked Patch Autoencoding 路线）

直接预训练 ASFormer1D 编码器主干（Multi-Scale Stem + MS-TCN++ Dilated Stack + 5层 Conformer Transformer），
输出 backbone_pretrained.pt，无缝接入 train_v2.py 的 `pretrained_backbone` 微调参数。

用法示例：
  # 冒烟测试（5 个真实 50Hz CSV，1 轮）
  python3 src/dl/ssl_pretrain.py --max-files 5 --max-windows 400 --epochs 1 --out results/ssl_smoke

  # 5090 通宵正式预训练（3000 小时无标注 50Hz 6 轴，约 30 万高信息量窗口，30 轮）
  python3 src/dl/ssl_pretrain.py --max-files 3000 --max-windows 300000 --epochs 30 --out results/ssl_asformer_50hz_6ax
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "models"))
sys.path.insert(0, os.path.join(_HERE, "..", "data"))
sys.path.insert(0, os.path.join(_HERE, "..", "ml"))

from gravity_align import map_channels
from asformer import ASFormer1D


def _extract_unlabeled_windows(args: tuple[str, int, int, float, int]) -> np.ndarray | None:
    """从一个 50Hz 6 轴 raw CSV 里抽取高信息量（过滤掉大部分纯平静止/未佩戴）4s 窗口 (M, 200, 9) float16。"""
    csv_path, win_len, max_per_file, keep_still_prob, seed = args
    try:
        df = pd.read_csv(csv_path, usecols=lambda c: c.lower() in ("acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"))
    except Exception:
        return None
    if len(df) < win_len * 4:
        return None
    cols = {c.lower(): c for c in df.columns}
    need = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]
    if not all(k in cols for k in need):
        return None
    arr = df[[cols[k] for k in need]].to_numpy(dtype=np.float32, copy=False)
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    rng = np.random.default_rng(seed)
    n_total = len(arr)
    stride = win_len  # 无重叠 4s 步长
    starts = np.arange(0, n_total - win_len + 1, stride)
    if len(starts) == 0:
        return None

    picked = []
    for st in starts:
        w = arr[st : st + win_len]
        motion = float(np.std(w[:, :3]))
        if motion < 0.003:
            continue
        if motion < 0.025 and rng.random() > keep_still_prob:
            continue
        picked.append(w)

    if not picked:
        return None
    if len(picked) > max_per_file:
        idx = rng.choice(len(picked), size=max_per_file, replace=False)
        picked = [picked[i] for i in idx]
    W6 = np.stack(picked, axis=0).astype(np.float32)  # (M, 200, 6)
    W8 = map_channels(W6, channel_mode="tilt", use_gravity_align=True)  # (M, 200, 8)
    return W8.astype(np.float16)


class ASFormerMAE(nn.Module):
    """Masked Patch Autoencoder wrapper around ASFormer1D encoder."""

    def __init__(self, n_channels: int = 9, window_size: int = 200, cfg: dict | None = None):
        super().__init__()
        cfg = cfg or {}
        self.encoder = ASFormer1D(n_channels, window_size, n_classes=9, cfg=cfg)
        d_model = int(cfg.get("d_model", 256))
        # Lightweight decoder: upsample 4x back to original window_size (50 -> 200) and reconstruct 9 channels
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(d_model, d_model // 2, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose1d(d_model // 2, d_model // 4, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv1d(d_model // 4, n_channels, kernel_size=3, padding=1),
        )
        self.window_size = window_size

    def forward(self, x: torch.Tensor, mask_ratio: float = 0.40, patch_len: int = 10):
        # x: (B, C, T)
        B, C, T = x.shape
        n_patches = T // patch_len
        n_mask = max(1, int(n_patches * mask_ratio))
        # Random patch mask per sample
        noise = torch.rand(B, n_patches, device=x.device)
        ids = noise.argsort(dim=1)[:, :n_mask]
        pmask = torch.zeros(B, n_patches, device=x.device, dtype=torch.bool)
        pmask.scatter_(1, ids, True)
        tmask = pmask.repeat_interleave(patch_len, dim=1)  # (B, T)
        if tmask.size(1) < T:
            tmask = F.pad(tmask, (0, T - tmask.size(1)), value=False)

        x_masked = x.masked_fill(tmask.unsqueeze(1), 0.0)

        # Forward through ASFormer1D encoder stages
        e = self.encoder
        h = torch.cat([e.b3(x_masked), e.b7(x_masked), e.b15(x_masked)], dim=1)
        h = e.sub(h)
        h = e.tcn(h).transpose(1, 2)  # (B, T', D)
        h = h + e.pos_emb[:, :h.size(1), :]
        for blk in e.blocks:
            h = blk(h)

        recon = self.decoder(h.transpose(1, 2))
        if recon.size(2) != T:
            recon = F.interpolate(recon, size=T, mode="linear", align_corners=False)

        # SmoothL1 loss strictly on masked patches
        m3 = tmask.unsqueeze(1).expand_as(x)
        loss = F.smooth_l1_loss(recon[m3], x[m3])
        return loss, recon

    def encoder_state_dict(self) -> dict[str, torch.Tensor]:
        """Export only encoder backbone weights (excluding task-specific head & attn_pool)."""
        sd = self.encoder.state_dict()
        return {k: v.cpu() for k, v in sd.items() if not k.startswith("head.") and not k.startswith("attn_pool.")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.environ.get("NAS_ROOT", "/home/toky/ai_data") + "/data_raw")
    ap.add_argument("--out", default="/home/toky/imu_train/results/ssl_asformer_50hz_6ax")
    ap.add_argument("--max-files", type=int, default=2000)
    ap.add_argument("--max-windows", type=int, default=250000)
    ap.add_argument("--max-per-file", type=int, default=160)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--mask-ratio", type=float, default=0.40)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)

    # 1. Discover 50Hz raw CSVs (post 2026-08-11)
    all_csvs = sorted(glob.glob(os.path.join(args.data_root, "**", "*_raw.csv"), recursive=True))
    # Keep 50Hz folders (2026_8_11 onwards; exclude July/early-Aug 16Hz)
    csvs_50 = [p for p in all_csvs if not any(old in p for old in ("2026_7_", "2026_07_", "2026_8_0", "2026_8_10"))]
    rng.shuffle(csvs_50)
    chosen = csvs_50[: args.max_files]
    print(f"[SSL] 发现 {len(csvs_50)} 份 50Hz 原始 CSV，本次抽样 {len(chosen)} 份抽取无标注窗口...")

    t0 = time.time()
    tasks = [(p, 200, args.max_per_file, 0.15, args.seed + i) for i, p in enumerate(chosen)]
    chunks = []
    tot_w = 0
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for idx, res in enumerate(ex.map(_extract_unlabeled_windows, tasks, chunksize=8)):
            if res is not None and len(res) > 0:
                chunks.append(res)
                tot_w += len(res)
                if tot_w >= args.max_windows:
                    break
            if (idx + 1) % 200 == 0:
                print(f"  已扫描 {idx + 1}/{len(chosen)} 份 CSV，累计 {tot_w} 窗 ({time.time() - t0:.1f}s)")

    if not chunks:
        raise SystemExit("未抽取出任何有效无标注窗口！")
    X = np.concatenate(chunks, axis=0)[: args.max_windows]  # (N, 200, 9) float16
    del chunks
    print(f"[SSL] 抽取完成：{X.shape} ({X.nbytes / 1e6:.1f} MB)，耗时 {time.time() - t0:.1f}s")

    # Channel normalization stats
    sub = X[:: max(1, len(X) // 50000)].astype(np.float32)
    mu = sub.mean(axis=(0, 1))
    sd = np.maximum(sub.std(axis=(0, 1)), 1e-4)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = {"d_model": 256, "nhead": 8, "num_layers": 5, "dim_ff": 768, "dilations": [1, 2, 4, 8], "dropout": 0.15}
    n_ch = X.shape[2]
    model = ASFormerMAE(n_channels=n_ch, window_size=200, cfg=cfg).to(dev)
    n_params = sum(p.numel() for p in model.encoder.parameters())
    print(f"[SSL] ASFormer1D 编码器参数量：{n_params / 1e6:.2f}M (C={n_ch})，设备：{dev}")

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-3)
    bs = args.batch_size
    nb = (len(X) + bs - 1) // bs
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs * nb), eta_min=5e-5)

    mu_t = torch.tensor(mu, dtype=torch.float32, device=dev).view(1, n_ch, 1)
    sd_t = torch.tensor(sd, dtype=torch.float32, device=dev).view(1, n_ch, 1)

    hist = []
    for ep in range(args.epochs):
        t_ep = time.time()
        model.train()
        perm = np.random.permutation(len(X))
        tot_loss, seen = 0.0, 0
        for b in range(nb):
            ix = perm[b * bs : (b + 1) * bs]
            xb = torch.from_numpy(X[ix].astype(np.float32)).permute(0, 2, 1).to(dev, non_blocking=True)
            xb = (xb - mu_t) / sd_t
            opt.zero_grad()
            if dev == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = model(xb, mask_ratio=args.mask_ratio, patch_len=10)
            else:
                loss, _ = model(xb, mask_ratio=args.mask_ratio, patch_len=10)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sch.step()
            tot_loss += float(loss.detach()) * len(ix)
            seen += len(ix)
        avg_loss = tot_loss / max(1, seen)
        hist.append({"epoch": ep + 1, "mae_loss": round(avg_loss, 5), "sec": round(time.time() - t_ep, 1)})
        print(f"  Epoch {ep + 1:02d}/{args.epochs} | MAE loss={avg_loss:.5f} | {time.time() - t_ep:.1f}s")

        # Save pretrained backbone every epoch
        torch.save(
            {"state_dict": model.encoder_state_dict(), "cfg": cfg, "mu": mu.tolist(), "sd": sd.tolist(), "n_windows": int(len(X)), "epoch": ep + 1},
            os.path.join(args.out, "backbone_pretrained.pt"),
        )

    with open(os.path.join(args.out, "ssl_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"n_files": len(chosen), "n_windows": int(len(X)), "cfg": cfg, "history": hist}, f, ensure_ascii=False, indent=2)
    print(f"[SSL] 完成！预训练底座已保存至 {os.path.join(args.out, 'backbone_pretrained.pt')}")


if __name__ == "__main__":
    main()

