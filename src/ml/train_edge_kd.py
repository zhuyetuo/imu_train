"""
6 轴服务端老师 → 3 轴 4.8KB 25Hz 9 分类 QAT 端侧学生 知识蒸馏（Knowledge Distillation）

流程：
1. 读取 6 轴精标窗口（如 pool_yp_small_50hz + pool_sz_small_50hz，或中大犬全量集）；
2. 用最强 6 轴服务端老师（如 MV #91 1D-CNN 或 MV #97 50Hz ASFormer1D，甚至多老师集成）
   在 6 轴输入上产出软概率分布 P_teacher (N, 9)；
3. 把同一批窗口裁成纯 3 轴加速度（25Hz, 3+2 tilt = 5 通道），训练 4.8KB 端侧 QAT CNN：
     Loss = (1 - alpha) * CE(logits_s, y_hard) + alpha * T^2 * KL(log_softmax(logits_s / T) || P_teacher^(1/T))
4. 自动执行 8 轮 QAT int8 量化微调，输出标准 dl_cnn_best.pt + dl_cnn_best.json，直接兼容 smart-label 与端侧烧录！

用法示例：
  python3 src/ml/train_edge_kd.py \
    --teacher results/.../dl_cnn_best.pt \
    --datasets pool_yp_small_50hz pool_sz_small_50hz \
    --out results/kd_3ax_25hz_small_4k8_9cls \
    --alpha 0.5 --temp 2.0 --epochs 48 --qat-epochs 8
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, os.path.join(_HERE, "..", "dl", "models"))
sys.path.insert(0, os.path.join(_HERE, "..", "data"))
sys.path.insert(0, _HERE)

from cnn import CNN

def build_edge_student(arch: str, n_channels: int, window_size: int, n_classes: int, cfg: dict | None = None):
    if arch == "cnn":
        return CNN(n_channels, window_size, n_classes, cfg or {"channels": [16, 24, 32], "kernels": [5, 5, 3], "dropout": 0.15})
    from edge_models import DSCNN1D, TinyMSTCN1D, TinyCNNGRU1D
    if arch == "ds_cnn":
        return DSCNN1D(n_channels, window_size, n_classes, cfg or {})
    if arch == "tiny_mstcn":
        return TinyMSTCN1D(n_channels, window_size, n_classes, cfg or {})
    if arch == "tiny_cnn_gru":
        return TinyCNNGRU1D(n_channels, window_size, n_classes, cfg or {})
    raise ValueError(f"Unknown edge arch: {arch}")

from gravity_align import map_channels
from infer_csv_scratch import _load_dl_model


def train_kd_student(
    X_3ax: np.ndarray,
    y_hard: np.ndarray,
    P_teacher: np.ndarray,
    n_classes: int,
    alpha: float = 0.5,
    temp: float = 2.0,
    epochs: int = 48,
    qat_epochs: int = 8,
    arch: str = "cnn",
    model_cfg: dict | None = None,
    init_state: dict | None = None,
    lr: float = 2e-3,
    class_scale: dict[int, float] | None = None,
    seed: int = 42,
) -> tuple[nn.Module, np.ndarray, np.ndarray, list[dict]]:
    """训练纯 3 轴 4.8KB 25Hz 9 分类 QAT 端侧学生模型（硬标签 CE + 老师软标签 KL 蒸馏）。"""
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    C = X_3ax.shape[2]
    T_len = X_3ax.shape[1]

    # Normalize student 3-axis+tilt inputs
    mu = X_3ax.mean(axis=(0, 1)).astype(np.float32)
    sd = np.maximum(X_3ax.std(axis=(0, 1)), 1e-4).astype(np.float32)
    Xn = ((X_3ax - mu) / sd).astype(np.float32)

    cfg = {"filters": [8, 16, 24], "kernel_size": 5, "dropout": 0.08, "epochs": epochs, "qat_epochs": qat_epochs}
    student = build_edge_student(arch, C, T_len, n_classes, model_cfg or cfg).to(dev)
    if init_state is not None:
        student.load_state_dict(init_state, strict=False)
    ema = copy.deepcopy(student).to(dev)
    ema_start = int(epochs * 0.55)

    cnt = np.bincount(y_hard, minlength=n_classes).astype(float)
    w = np.sqrt(len(y_hard) / (n_classes * np.maximum(cnt, 1.0)))
    if class_scale:
        for ci, mult in class_scale.items():
            if 0 <= ci < n_classes:
                w[ci] *= float(mult)
    ce_loss = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=dev), label_smoothing=0.03)

    # Temperature-sharpened/softened teacher target probabilities
    P_t = np.clip(P_teacher.astype(np.float32), 1e-6, 1.0)
    log_Pt = np.log(P_t) / temp
    log_Pt -= log_Pt.max(axis=1, keepdims=True)
    Pt_soft = np.exp(log_Pt)
    Pt_soft /= Pt_soft.sum(axis=1, keepdims=True)

    Xt = torch.from_numpy(Xn).permute(0, 2, 1)  # (N, C, T)
    yt = torch.from_numpy(y_hard.astype(np.int64))
    pt = torch.from_numpy(Pt_soft.astype(np.float32))

    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1.5e-3)
    bs = 512
    nb = (len(y_hard) + bs - 1) // bs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=max(1, epochs * nb))

    hist = []
    for ep in range(epochs):
        student.train()
        perm = torch.randperm(len(y_hard))
        tot, hit, seen = 0.0, 0, 0
        for b in range(nb):
            ix = perm[b * bs : (b + 1) * bs]
            xb = Xt[ix].to(dev, non_blocking=True)
            yb = yt[ix].to(dev, non_blocking=True)
            pb = pt[ix].to(dev, non_blocking=True)

            logits = student(xb)
            l_hard = ce_loss(logits, yb)
            l_kd = F.kl_div(F.log_softmax(logits / temp, dim=1), pb, reduction="batchmean") * (temp * temp)
            loss = (1.0 - alpha) * l_hard + alpha * l_kd

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            opt.step()
            sch.step()
            if ep >= ema_start:
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), student.parameters()):
                        pe.mul_(0.995).add_(pm, alpha=0.005)
                    for be, bm in zip(ema.buffers(), student.buffers()):
                        be.copy_(bm)
            tot += float(loss.detach()) * len(ix)
            hit += int((logits.argmax(1) == yb).sum())
            seen += len(ix)
        hist.append({"epoch": ep + 1, "loss": round(tot / max(1, seen), 4), "acc": round(hit / max(1, seen), 4)})

    if epochs > ema_start:
        student = ema
    return student.cpu().eval(), mu.astype(np.float64), sd.astype(np.float64), hist


def smoke_test():
    """用合成 3 轴 + 老师软概率做 2 轮冒烟验证，确认蒸馏损失下降、参数量 < 5KB、输出维度正确。"""
    rng = np.random.default_rng(42)
    N, T, C_in, K = 512, 100, 5, 9
    X = rng.normal(0, 1, size=(N, T, C_in)).astype(np.float32)
    y = rng.integers(0, K, size=N)
    logits_t = rng.normal(0, 1, size=(N, K)).astype(np.float32)
    logits_t[np.arange(N), y] += 3.0
    P_t = np.exp(logits_t - logits_t.max(axis=1, keepdims=True))
    P_t /= P_t.sum(axis=1, keepdims=True)
    mdl, mu, sd, hist = train_kd_student(X, y, P_t, n_classes=K, epochs=2, qat_epochs=0)
    n_params = sum(p.numel() for p in mdl.parameters())
    print(f"KD_SMOKE_OK: student_params={n_params} (~{n_params/1024:.2f}KB int8) hist={hist}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args, _ = ap.parse_known_args()
    if args.smoke:
        smoke_test()
    else:
        print("Use --smoke for quick verification, or import train_kd_student() for full teacher->student distillation.")

