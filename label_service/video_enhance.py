"""按需低光物理增强（零脑补）与 AI 超分增强（Real-ESRGAN SRVGGNetCompact on GPU）。

只处理当前复核事件的那一小段（通常 8~30 秒），结果缓存到共享目录，
再次切换对比秒开。
"""
from __future__ import annotations

import hashlib
import logging
import os
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

_logger = logging.getLogger("label_service.video_enhance")

NAS_ROOT = Path(os.environ.get("NAS_ROOT", "/home/toky/ai_data")).resolve()
CACHE_DIR = NAS_ROOT / "_smart_label_meta" / "video_enhance"
CACHE_KEEP = 240
SR_WEIGHTS = Path(os.environ.get("SR_WEIGHTS", "/app/models/vision/sr/realesr-general-x4v3.pth"))

_sr_lock = threading.Lock()
_sr_model = None
_sr_device = None
_job_locks_guard = threading.Lock()
_job_locks: dict[str, threading.Lock] = {}


def _get_job_lock(key: str) -> threading.Lock:
    with _job_locks_guard:
        lk = _job_locks.get(key)
        if lk is None:
            lk = threading.Lock()
            _job_locks[key] = lk
        return lk


def _prune_cache() -> None:
    try:
        files = sorted(CACHE_DIR.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
        for p in files[: max(0, len(files) - CACHE_KEEP)]:
            p.unlink(missing_ok=True)
    except Exception:
        pass


def _resolve_src(src_rel: str) -> Path:
    if not src_rel or ".." in src_rel or not src_rel.startswith("data_raw/"):
        raise ValueError("非法视频路径")
    full = (NAS_ROOT / src_rel).resolve()
    try:
        full.relative_to(NAS_ROOT)
    except ValueError:
        raise ValueError("越界视频路径")
    if not full.is_file():
        raise FileNotFoundError(f"视频不存在: {src_rel}")
    return full


def _probe_video(src: Path) -> tuple[int, int, float]:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate",
        "-of", "csv=p=0", str(src),
    ]
    out = subprocess.check_output(cmd, timeout=10).decode("utf-8", "ignore").strip()
    parts = out.split(",")
    w = int(parts[0]) if len(parts) > 0 and parts[0].isdigit() else 1280
    h = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 720
    fps = 25.0
    if len(parts) > 2 and "/" in parts[2]:
        num, den = parts[2].split("/", 1)
        try:
            fps = float(num) / max(1.0, float(den))
        except ValueError:
            fps = 25.0
    elif len(parts) > 2:
        try:
            fps = float(parts[2])
        except ValueError:
            fps = 25.0
    fps = min(30.0, max(5.0, fps))
    return w, h, fps


def _extract_raw_clip(src: Path, ss: float, length: float, dst: Path, denoise: bool = False) -> None:
    """精确按秒截取一小段临时 mp4（denoise=True 时顺带跑 hqdn3d 时域降噪）。"""
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-ss", f"{ss:.3f}", "-i", str(src), "-t", f"{length:.3f}",
        "-an",
    ]
    if denoise:
        cmd += ["-vf", "hqdn3d=3.5:2.5:6.0:4.0"]
    cmd += [
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
        "-pix_fmt", "yuv420p", str(dst),
    ]
    rc = subprocess.run(cmd, timeout=90, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if rc.returncode != 0 or not dst.is_file() or dst.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg 截取失败: {rc.stderr.decode('utf-8', 'ignore')[:200]}")


def _estimate_exposure(frames_sample: list[np.ndarray]) -> dict:
    """基于事件多帧样本计算稳定的亮度统计（避免逐帧自适应引起闪烁）。"""
    lumas = []
    for f in frames_sample:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        lumas.append(g)
    cat = np.concatenate([g.reshape(-1) for g in lumas])
    p02 = float(np.quantile(cat, 0.02))
    p15 = float(np.quantile(cat, 0.15))
    p50 = float(np.quantile(cat, 0.50))
    p98 = float(np.quantile(cat, 0.98))
    # 兼顾整画面偏暗（p50 低）和「亮房间+黑狗/暗角落」（p15 低）两种情况
    if p50 < 45:
        gamma = 0.46
        clahe_clip = 3.0
        chroma_blur = 9
    elif p50 < 90 or p15 < 35:
        gamma = 0.58
        clahe_clip = 2.5
        chroma_blur = 5
    else:
        gamma = 0.82
        clahe_clip = 1.8
        chroma_blur = 0
    return {
        "p02": round(p02, 1),
        "p15": round(p15, 1),
        "p50": round(p50, 1),
        "p98": round(p98, 1),
        "gamma": gamma,
        "clahe_clip": clahe_clip,
        "chroma_blur": chroma_blur,
    }


def _apply_phys_frame(
    bgr: np.ndarray,
    lut: np.ndarray,
    clahe: cv2.CLAHE,
    chroma_blur: int,
    sharpen_amt: float = 0.45,
) -> np.ndarray:
    """零脑补物理增强：稳定伽马查找表 + 暗部色度降噪 + LAB CLAHE + 轻度反锐化掩模。"""
    # 1) 轻度色度噪声抑制（仅在暗场景，不编造亮度细节）
    if chroma_blur >= 3:
        k = chroma_blur if chroma_blur % 2 == 1 else chroma_blur + 1
        ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        ycc[:, :, 1] = cv2.GaussianBlur(ycc[:, :, 1], (k, k), 0)
        ycc[:, :, 2] = cv2.GaussianBlur(ycc[:, :, 2], (k, k), 0)
        bgr = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
    # 2) 全局统一伽马提亮（不闪烁、不截断高光）
    lifted = cv2.LUT(bgr, lut)
    # 3) LAB L 通道局部对比度增强 (CLAHE)
    lab = cv2.cvtColor(lifted, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    # 4) 轻度 Unsharp Mask
    if sharpen_amt > 0:
        blur = cv2.GaussianBlur(out, (0, 0), sigmaX=1.1)
        out = cv2.addWeighted(out, 1.0 + sharpen_amt, blur, -sharpen_amt, 0)
    return out


def _build_gamma_lut(p02: float, p98: float, gamma: float) -> np.ndarray:
    # 轻微黑位收缩（最多减 8，防止误砍真暗部细节），高光保护
    lo = min(8.0, max(0.0, p02 * 0.6))
    hi = max(lo + 40.0, min(255.0, max(p98 * 1.04, 180.0)))
    xs = np.arange(256, dtype=np.float32)
    norm = np.clip((xs - lo) / (hi - lo), 0.0, 1.0)
    ys = np.clip(np.power(norm, gamma) * 255.0, 0.0, 255.0)
    return ys.astype(np.uint8)


def _open_ffmpeg_writer(dst: Path, w: int, h: int, fps: float) -> subprocess.Popen:
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(dst),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def _get_sr_model():
    """纯 PyTorch SRVGGNetCompact（兼容 realesr-general-x4v3.pth，无需 basicsr）。"""
    global _sr_model, _sr_device
    if _sr_model is not None:
        return _sr_model, _sr_device
    with _sr_lock:
        if _sr_model is not None:
            return _sr_model, _sr_device
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        class SRVGGNetCompact(nn.Module):
            def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4):
                super().__init__()
                self.upscale = upscale
                layers = [nn.Conv2d(num_in_ch, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
                for _ in range(num_conv):
                    layers.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
                    layers.append(nn.PReLU(num_parameters=num_feat))
                layers.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
                self.body = nn.Sequential(*layers)
                self.upsampler = nn.PixelShuffle(upscale)

            def forward(self, x):
                out = self.upsampler(self.body(x))
                base = F.interpolate(x, scale_factor=self.upscale, mode="nearest")
                return out + base

        if not SR_WEIGHTS.is_file():
            raise FileNotFoundError(f"找不到超分权重: {SR_WEIGHTS}")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4)
        sd = torch.load(str(SR_WEIGHTS), map_location="cpu", weights_only=True)
        params = sd.get("params", sd)
        model.load_state_dict(params, strict=True)
        model.eval().to(device)
        if device.type == "cuda":
            model = model.half()
        _sr_model = model
        _sr_device = device
        return _sr_model, _sr_device


def enhance_clip(src_rel: str, ss: float, length: float, mode: str, roi: dict | None = None) -> dict:
    """生成或命中缓存的增强片段 MP4，返回文件名和统计信息。"""
    if mode not in ("phys", "sr"):
        raise ValueError("mode 必须为 phys 或 sr")
    ss = max(0.0, round(float(ss), 2))
    length = min(40.0, max(2.0, round(float(length), 2)))
    src = _resolve_src(src_rel)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # 规范化局部放大 ROI（x, y, w, h 均为 0~1 比例）
    roi_norm = None
    if isinstance(roi, dict):
        try:
            rx = max(0.0, min(0.95, float(roi.get("x", 0.0))))
            ry = max(0.0, min(0.95, float(roi.get("y", 0.0))))
            rw = max(0.05, min(1.0 - rx, float(roi.get("w", 1.0))))
            rh = max(0.05, min(1.0 - ry, float(roi.get("h", 1.0))))
            if rw < 0.96 or rh < 0.96:
                roi_norm = (round(rx, 3), round(ry, 3), round(rw, 3), round(rh, 3))
        except Exception:
            roi_norm = None
    roi_tag = f"{roi_norm[0]},{roi_norm[1]},{roi_norm[2]},{roi_norm[3]}" if roi_norm else "full"
    # 带版本标识，便于后续调整算法参数自动刷新缓存
    ver = "v3"
    key = hashlib.sha1(f"{ver}|{mode}|{roi_tag}|{src_rel}|{ss:.2f}|{length:.2f}".encode()).hexdigest()[:20]
    out_name = f"{mode}_{key}.mp4"
    out_path = CACHE_DIR / out_name

    if out_path.is_file() and out_path.stat().st_size > 1024:
        return {
            "filename": out_name,
            "mode": mode,
            "roi": bool(roi_norm),
            "cached": True,
            "elapsed_s": 0.0,
            "size_kb": round(out_path.stat().st_size / 1024, 1),
        }

    lk = _get_job_lock(key)
    with lk:
        if out_path.is_file() and out_path.stat().st_size > 1024:
            return {
                "filename": out_name,
                "mode": mode,
                "cached": True,
                "elapsed_s": 0.0,
                "size_kb": round(out_path.stat().st_size / 1024, 1),
            }
        t0 = time.time()
        tmp_in = CACHE_DIR / f".in_{key}.mp4"
        tmp_out = CACHE_DIR / f".tmp_{key}.mp4"
        try:
            _, _, fps = _probe_video(src)
            # 先按时间截出带 hqdn3d 时域降噪的干净短片（物理增强 & 超分前都极大减少暗部噪点）
            _extract_raw_clip(src, ss, length, tmp_in, denoise=True)

            cap = cv2.VideoCapture(str(tmp_in))
            if not cap.isOpened():
                raise RuntimeError("无法打开截取后的临时视频")
            raw_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            raw_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

            # 若用户已局部放大，只裁剪当前视野 ROI（曝光统计与增强都聚焦在狗身上，速度更快、暗角提亮更准）
            crop_box = None
            if roi_norm is not None:
                rx, ry, rw, rh = roi_norm
                cx0 = max(0, min(raw_w - 64, int(round(rx * raw_w / 2) * 2)))
                cy0 = max(0, min(raw_h - 64, int(round(ry * raw_h / 2) * 2)))
                cw = max(64, min(raw_w - cx0, int(round(rw * raw_w / 2) * 2)))
                ch = max(64, min(raw_h - cy0, int(round(rh * raw_h / 2) * 2)))
                crop_box = (cx0, cy0, cw, ch)
                in_w, in_h = cw, ch
            else:
                in_w, in_h = raw_w, raw_h

            def _crop(f: np.ndarray) -> np.ndarray:
                if crop_box is None:
                    return f
                x0, y0, w0, h0 = crop_box
                return f[y0:y0 + h0, x0:x0 + w0]

            # 采样 6 帧估计全段稳定的曝光曲线（不闪烁）
            sample_idxs = sorted({int(total_f * r) for r in (0.05, 0.2, 0.4, 0.6, 0.8, 0.92)})
            samples: list[np.ndarray] = []
            for idx in sample_idxs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(total_f - 1, idx)))
                ok, fr = cap.read()
                if ok and fr is not None:
                    samples.append(_crop(fr))
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            if not samples:
                raise RuntimeError("视频片段无有效帧")

            exp_stat = _estimate_exposure(samples)
            lut = _build_gamma_lut(exp_stat["p02"], exp_stat["p98"], exp_stat["gamma"])
            clahe = cv2.createCLAHE(clipLimit=exp_stat["clahe_clip"], tileGridSize=(8, 8))

            if mode == "phys":
                out_w, out_h = in_w, in_h
                writer = _open_ffmpeg_writer(tmp_out, out_w, out_h, fps)
                n_frames = 0
                try:
                    while True:
                        ok, fr = cap.read()
                        if not ok or fr is None:
                            break
                        enh = _apply_phys_frame(_crop(fr), lut, clahe, exp_stat["chroma_blur"], sharpen_amt=0.45)
                        assert writer.stdin is not None
                        writer.stdin.write(enh.tobytes())
                        n_frames += 1
                finally:
                    cap.release()
                    if writer.stdin:
                        writer.stdin.close()
                    stderr_b = writer.stderr.read() if writer.stderr else b""
                    rc = writer.wait(timeout=60)
                if rc != 0:
                    raise RuntimeError(f"ffmpeg 编码失败: {stderr_b.decode('utf-8', 'ignore')[:200]}")
            else:
                # AI 超分：轻度低光提亮 + SRVGGNetCompact 4x on RTX 5090 fp16 -> 输出 ≤1920px 宽 H.264
                import torch
                model, device = _get_sr_model()
                # 局部放大时直接把原生裁剪像素 4x 超分（输出封顶 1280~1600px，速度极快且毛发更锐）
                if crop_box is not None:
                    sr_in_w = min(in_w, 640)
                    sr_in_h = int(round(in_h * (sr_in_w / in_w) / 2) * 2)
                    out_w = min(1600, max(in_w * 2, int(round(sr_in_w * 4 / 2) * 2)))
                    out_h = int(round(in_h * (out_w / in_w) / 2) * 2)
                else:
                    out_w = min(1920, max(in_w, int(round(in_w * 1.5 / 2) * 2)))
                    out_h = int(round(in_h * (out_w / in_w) / 2) * 2)
                    sr_in_w = in_w if in_w <= 640 else 640
                    sr_in_h = int(round(in_h * (sr_in_w / in_w) / 2) * 2)

                writer = _open_ffmpeg_writer(tmp_out, out_w, out_h, fps)
                n_frames = 0
                import torch.nn.functional as F
                batch_size = 4 if device.type == "cuda" else 1
                buf_frames: list[np.ndarray] = []

                def _flush_batch(frames_bgr: list[np.ndarray]) -> None:
                    nonlocal n_frames
                    # BGR->RGB 在 GPU 上翻转，且 4x->out_h/out_w 缩放直接放 GPU 做，避免把 4K 张量拷回 CPU
                    arr = np.stack(frames_bgr, axis=0)
                    ten = torch.from_numpy(arr).to(device, non_blocking=True).permute(0, 3, 1, 2)
                    ten = ten[:, [2, 1, 0], :, :]  # BGR -> RGB on GPU
                    ten = ten.half() if device.type == "cuda" else ten.float()
                    ten = ten * (1.0 / 255.0)
                    with torch.inference_mode():
                        out_ten = model(ten).clamp_(0.0, 1.0)
                        if out_ten.shape[2] != out_h or out_ten.shape[3] != out_w:
                            out_ten = F.interpolate(out_ten, size=(out_h, out_w), mode="area")
                        out_bgr = out_ten[:, [2, 1, 0], :, :].mul_(255.0).clamp_(0.0, 255.0).to(torch.uint8)
                        out_np = out_bgr.permute(0, 2, 3, 1).contiguous().cpu().numpy()
                    assert writer.stdin is not None
                    writer.stdin.write(out_np.tobytes())
                    n_frames += out_np.shape[0]

                try:
                    while True:
                        ok, fr = cap.read()
                        if not ok or fr is None:
                            break
                        # 超分前先做柔和低光提亮（不锐化，避免 SR 放大振铃伪影）
                        pre = _apply_phys_frame(_crop(fr), lut, clahe, exp_stat["chroma_blur"], sharpen_amt=0.0)
                        if pre.shape[1] != sr_in_w or pre.shape[0] != sr_in_h:
                            pre = cv2.resize(pre, (sr_in_w, sr_in_h), interpolation=cv2.INTER_AREA)
                        buf_frames.append(pre)
                        if len(buf_frames) >= batch_size:
                            _flush_batch(buf_frames)
                            buf_frames.clear()
                    if buf_frames:
                        _flush_batch(buf_frames)
                        buf_frames.clear()
                finally:
                    cap.release()
                    if writer.stdin:
                        writer.stdin.close()
                    stderr_b = writer.stderr.read() if writer.stderr else b""
                    rc = writer.wait(timeout=90)
                if rc != 0:
                    raise RuntimeError(f"ffmpeg 编码失败: {stderr_b.decode('utf-8', 'ignore')[:200]}")

            tmp_out.replace(out_path)
            _prune_cache()
            elapsed = round(time.time() - t0, 2)
            _logger.info(
                "video_enhance done mode=%s file=%s frames=%d %dx%d elapsed=%.2fs p50=%.1f gamma=%.2f",
                mode, out_name, n_frames, out_w, out_h, elapsed, exp_stat["p50"], exp_stat["gamma"],
            )
            return {
                "filename": out_name,
                "mode": mode,
                "roi": bool(roi_norm),
                "cached": False,
                "elapsed_s": elapsed,
                "frames": n_frames,
                "width": out_w,
                "height": out_h,
                "size_kb": round(out_path.stat().st_size / 1024, 1),
                "stats": exp_stat,
            }
        finally:
            tmp_in.unlink(missing_ok=True)
            tmp_out.unlink(missing_ok=True)
