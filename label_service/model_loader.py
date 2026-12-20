"""
加载模型 + 元数据，逻辑跟 src/infer_csv_scratch.main() 里那段一样（.pt 走 DL、
.pkl 走 joblib，参数从同名 .json 读）。放在 label_service 自己目录里、不去改
src/ 下的原有代码——imu_train 原来的命令行怎么用还怎么用，这个目录纯粹是
新增的。如果以后 main() 那段加载逻辑变了，这里要跟着同步一下。
"""

import json
import os

import joblib

from infer_csv_scratch import _load_dl_model  # src/ 已由 app.py 加进 sys.path


def _hz(v):
    """采样率可以是小数（31.25 / 15.625，QMI8658 的原生档位）。整数还是 int"""
    x = float(v)
    return int(x) if x.is_integer() else x


def load_model_bundle(model_path: str) -> dict:
    """返回 dict: model, classes, is_dl, gravity_aligned, hz, window_s, stride_s, label_mode, n_channels"""
    from label_service.m2m_16s import is_m2m_16s_meta, load_m2m_16s_bundle
    if is_m2m_16s_meta(model_path):
        return load_m2m_16s_bundle(model_path)
    is_dl = model_path.endswith(".pt")
    classes, gravity_aligned, t_hz, t_window_s, t_stride_s = [], True, 16, 2.0, 1.0
    label_mode = "majority"
    channel_mode = "tilt"
    # 这个模型吃几个通道（含姿态角两列：6 轴 → 8，3 轴 → 5）。
    # 老模型的 json 里没有这一项，默认 8 就是原来的行为
    n_channels = 8
    if is_dl:
        model, dl_meta = _load_dl_model(model_path)
        classes         = dl_meta["classes"]
        gravity_aligned = dl_meta["gravity_aligned"]
        t_hz            = _hz(dl_meta["hz"])
        t_window_s      = dl_meta["window_size"] / t_hz
        t_stride_s      = dl_meta["stride"] / t_hz
        label_mode      = dl_meta.get("label_mode", "majority")
        n_channels      = int(dl_meta.get("n_channels", 8))
        channel_mode    = str(dl_meta.get("channel_mode") or "tilt")
    else:
        model = joblib.load(model_path)
        meta_path = model_path.replace(".pkl", ".json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            classes         = meta.get("classes", [])
            gravity_aligned = meta.get("gravity_aligned", True)
            t_hz            = _hz(meta.get("hz", 16))
            t_window_s      = float(meta.get("window_s", 2.0))
            t_stride_s      = float(meta.get("stride_s", 1.0))
            label_mode      = meta.get("label_mode", "majority")
            n_channels      = int(meta.get("n_channels", 8))
            channel_mode    = str(meta.get("channel_mode") or "tilt")
        else:
            classes = list(model.classes_) if hasattr(model, "classes_") else []
    print(f"[模型] 采样率={t_hz}Hz  窗口={t_window_s}s  步长={t_stride_s}s  "
          f"重力对齐={gravity_aligned}  输入通道={channel_mode}  label_mode={label_mode}  "
          f"通道={n_channels}（{'3 轴·只有加速度' if n_channels < 8 else '6 轴·加速度+陀螺仪'}）  类别={classes}")
    return {
        "model": model, "classes": classes, "is_dl": is_dl,
        "gravity_aligned": gravity_aligned, "hz": t_hz,
        "window_s": t_window_s, "stride_s": t_stride_s, "label_mode": label_mode,
        "n_channels": n_channels,
        "axes": 3 if n_channels < 8 else 6,
        "channel_mode": channel_mode,
    }
