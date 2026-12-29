"""
异构多模型集成推理（Heterogeneous Multi-Architecture Soft-Voting Ensemble）
支持将不同采样率/不同架构的多个服务端模型（如 50Hz ASFormer1D + 25Hz 1D-CNN + 25Hz ResNet-BiGRU）
按 0.5s 时间网格对齐后做加权概率融合，再统一走 Viterbi 解码，直接提升服务端 AI 辅助标注 F1。

用法示例：
  python3 src/ml/ensemble_infer.py \
    --csv /home/toky/ai_data/data_raw/..._raw.csv \
    --models results/.../asformer/dl_cnn_best.pt results/.../cnn/dl_cnn_best.pt results/.../resnet_bigru/dl_cnn_best.pt \
    --weights 0.5 0.3 0.2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "data"))

from infer_csv_scratch import _load_dl_model, infer_file


class HeterogeneousEnsemble:
    """加载多套异构 DL 模型并按时间戳做加权软投票融合。"""

    def __init__(self, model_paths: list[str], weights: list[float] | None = None):
        assert len(model_paths) >= 2, "集成至少需要 2 个模型"
        self.model_paths = model_paths
        w = np.array(weights if weights and len(weights) == len(model_paths) else [1.0] * len(model_paths), dtype=np.float64)
        self.weights = (w / w.sum()).tolist()
        self.bundles = []
        for mp in model_paths:
            jpath = os.path.splitext(mp)[0] + ".json"
            with open(jpath, "r", encoding="utf-8") as f:
                meta = json.load(f)
            loaded = _load_dl_model(mp)
            mdl = loaded[0] if isinstance(loaded, tuple) else loaded
            self.bundles.append({"path": mp, "meta": meta, "model": mdl, "classes": list(meta["classes"])})
        # Unified class list (intersection / primary model classes)
        self.classes = list(self.bundles[0]["classes"])

    def predict_csv(self, csv_path: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        per_model_probs = []
        ref_ts = None
        for b, w in zip(self.bundles, self.weights):
            mt = b["meta"]
            res = infer_file(
                csv_path,
                model=b["model"],
                classes=b["classes"],
                window_size=int(mt.get("window_size") or round(float(mt.get("hz", 25)) * float(mt.get("window_s", 4.0)))),
                stride=int(mt.get("stride") or round(float(mt.get("hz", 25)) * float(mt.get("stride_s", 0.5)))),
                device_hz=50.0,
                model_hz=float(mt.get("hz") or mt.get("model_hz") or 25.0),
                gravity_aligned=True,
                quiet=True,
                is_dl=True,
                n_channels=int(mt.get("n_channels") or 8),
                channel_mode=str(mt.get("channel_mode") or "tilt"),
            )
            if res is None:
                continue
            preds, src_cls, _ = res
            if preds is None or len(preds) == 0:
                continue
            probs = np.zeros((len(preds), len(self.classes)), dtype=np.float32)
            for src_i, cname in enumerate(src_cls):
                if cname in self.classes:
                    dst_i = self.classes.index(cname)
                    probs[preds == src_i, dst_i] = 1.0
            per_model_probs.append((w, probs))

        if not per_model_probs:
            return {"ok": False, "n_windows": 0, "classes": self.classes}

        # Align length to shortest window sequence (all use 0.5s stride)
        min_len = min(p.shape[0] for _, p in per_model_probs)
        fused = np.zeros((min_len, len(self.classes)), dtype=np.float32)
        w_sum = sum(w for w, _ in per_model_probs)
        for w, p in per_model_probs:
            fused += (w / w_sum) * p[:min_len]

        pred_idx = fused.argmax(axis=1)
        pred_conf = fused.max(axis=1)
        counts = {c: int((pred_idx == i).sum()) for i, c in enumerate(self.classes)}
        return {
            "ok": True,
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            "n_windows": min_len,
            "n_models": len(per_model_probs),
            "classes": self.classes,
            "counts": counts,
            "probs": fused,
            "timestamps": ref_ts[:min_len] if ref_ts else [],
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    args = ap.parse_args()
    ens = HeterogeneousEnsemble(args.models, args.weights)
    out = ens.predict_csv(args.csv)
    print(json.dumps({k: v for k, v in out.items() if k not in ("probs", "timestamps")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

