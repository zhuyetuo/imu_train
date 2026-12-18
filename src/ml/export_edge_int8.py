"""
Export Tiny-MSTCN (n / s / l) to 100% Full-Int8 (int8 weights + int8 activations + int32 fixed-point requant)
C headers + pure-C inference engine for GR5515 (ARM Cortex-M4F), and verify FP32 vs Full-Int8 accuracy!
"""
from __future__ import annotations
import json, math, os, sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, "/app")
sys.path.insert(0, "/app/src/dl/models")
from edge_models import TinyMSTCN1D

OUT_DIR = "/app/results/gr5515_int8_sdk"
MODELS = [
    ("n", "/app/results/edge_kd_25hz_3ax_tiny_mstcn_n"),
    ("s", "/app/results/edge_kd_25hz_3ax_tiny_mstcn"),
    ("l", "/app/results/edge_kd_25hz_3ax_tiny_mstcn_pro_all"),
    ("s_4cls", "/app/results/edge_kd_25hz_3ax_tiny_mstcn_s_4cls"),
    ("s_4cls_s050", "/app/results/edge_kd_25hz_3ax_tiny_mstcn_s_4cls_s050"),
]

S_IN   = 4.0 / 127.0   # normalized input in [-4, +4] -> int8 [-127, 127]
S_ACT  = 6.0 / 255.0   # ReLU6 activation in [0, 6]  -> uint8 [0, 255] (full 8-bit, 0 zero-point!)
S_PROB = 1.0 / 255.0   # stage1 softmax prob in [0, 1] -> uint8 [0, 255]

def fold_conv_bn(conv: nn.Conv1d, bn: nn.BatchNorm1d | None):
    w = conv.weight.detach().cpu().numpy().astype(np.float64)
    b = conv.bias.detach().cpu().numpy().astype(np.float64) if conv.bias is not None else np.zeros(w.shape[0], dtype=np.float64)
    if bn is not None:
        gamma = bn.weight.detach().cpu().numpy().astype(np.float64)
        beta  = bn.bias.detach().cpu().numpy().astype(np.float64)
        mean  = bn.running_mean.detach().cpu().numpy().astype(np.float64)
        var   = bn.running_var.detach().cpu().numpy().astype(np.float64)
        scale = gamma / np.sqrt(var + bn.eps)
        w = w * scale[:, None, None]
        b = (b - mean) * scale + beta
    return w, b

def to_fixed_mult_shift(real_scale: float) -> tuple[int, int]:
    """Represent real_scale > 0 as (mult_q31, rshift) such that y ≈ (acc * mult_q31 + (1<<(rshift-1))) >> rshift"""
    if real_scale <= 0.0:
        return 0, 31
    # Find rshift in [0, 45] so mult = round(real_scale * 2^rshift) fits in [2^29, 2^30 - 1]
    mant, exp = math.frexp(real_scale)  # real_scale = mant * 2^exp, mant in [0.5, 1.0)
    mult = int(round(mant * (1 << 30)))
    rshift = 30 - exp
    if mult == (1 << 30):
        mult >>= 1
        rshift -= 1
    return mult, rshift

def quantize_conv(w: np.ndarray, b: np.ndarray, s_in: float, s_out: float | None):
    """Per-output-channel symmetric int8 weight quantization + int32 bias + fixed-point requant"""
    oc = w.shape[0]
    w_q = np.zeros_like(w, dtype=np.int8)
    b_q = np.zeros(oc, dtype=np.int32)
    mults = np.zeros(oc, dtype=np.int32)
    rshifts = np.zeros(oc, dtype=np.int8)
    out_scales = np.zeros(oc, dtype=np.float32)

    for c in range(oc):
        amax = float(np.max(np.abs(w[c])))
        s_w = amax / 127.0 if amax > 1e-12 else 1e-6
        w_q[c] = np.clip(np.round(w[c] / s_w), -127, 127).astype(np.int8)
        eff_in = s_in * s_w
        b_q[c] = int(np.clip(np.round(b[c] / eff_in), -2147483647, 2147483647))
        if s_out is not None:
            m, rs = to_fixed_mult_shift(eff_in / s_out)
            mults[c] = m
            rshifts[c] = rs
        out_scales[c] = np.float32(eff_in)
    return w_q, b_q, mults, rshifts, out_scales

def py_requant(acc: np.ndarray, mult: np.ndarray, rshift: np.ndarray) -> np.ndarray:
    """Exact bit-for-bit match of C int64 fixed-point requantization"""
    # acc: (OC, T) int64
    out = np.empty_like(acc, dtype=np.int32)
    for c in range(acc.shape[0]):
        rs = int(rshift[c])
        prod = acc[c].astype(np.int64) * int(mult[c])
        if rs > 0:
            half = 1 << (rs - 1)
            out[c] = ((prod + half) >> rs).astype(np.int32)
        else:
            out[c] = (prod << (-rs)).astype(np.int32)
    return out

def py_conv1d_int8(x_q: np.ndarray, w_q: np.ndarray, b_q: np.ndarray,
                   stride: int = 1, dilation: int = 1, pad_l: int = 0, pad_r: int = 0,
                   depthwise: bool = False) -> np.ndarray:
    ic, T = x_q.shape
    oc, _, k = w_q.shape
    if pad_l > 0 or pad_r > 0:
        xp = np.pad(x_q, ((0, 0), (pad_l, pad_r)), mode="constant", constant_values=0)
    else:
        xp = x_q
    Tp = xp.shape[1]
    T_out = (Tp - dilation * (k - 1) - 1) // stride + 1
    acc = np.zeros((oc, T_out), dtype=np.int64)
    if depthwise:
        for c in range(oc):
            s = np.full(T_out, int(b_q[c]), dtype=np.int64)
            for ki in range(k):
                off = ki * dilation
                s += xp[c, off : off + T_out * stride : stride].astype(np.int64) * int(w_q[c, 0, ki])
            acc[c] = s
    else:
        # Standard / 1x1 conv
        for t in range(T_out):
            t0 = t * stride
            if k == 1:
                acc[:, t] = b_q.astype(np.int64) + (w_q[:, :, 0].astype(np.int64) @ xp[:, t0].astype(np.int64))
            else:
                patch = np.stack([xp[:, t0 + ki * dilation] for ki in range(k)], axis=-1)  # (IC, k)
                acc[:, t] = b_q.astype(np.int64) + np.tensordot(w_q.astype(np.int64), patch.astype(np.int64), axes=([1, 2], [0, 1]))
    return acc

def extract_and_verify(tier: str, model_dir: str, X_val_sample: np.ndarray):
    meta = json.load(open(f"{model_dir}/dl_cnn_best.json", encoding="utf-8"))
    cfg = meta.get("model_cfg") or {}
    classes = meta["classes"]
    K = len(classes)
    mdl = TinyMSTCN1D(n_channels=7, window_size=50, n_classes=K, cfg=cfg)
    mdl.load_state_dict(torch.load(f"{model_dir}/dl_cnn_best.pt", map_location="cpu"))
    mdl.eval()

    # Fold BN & quantize every layer
    q = {"tier": tier, "d1": int(cfg.get("d_stage1", 32)), "d2": int(cfg.get("d_stage2", 24)),
         "dil1": list(cfg.get("dilations_stage1") or [1, 2, 4, 8]),
         "dil2": list(cfg.get("dilations_stage2") or [1, 2, 4]),
         "n_classes": K, "ch_mean": np.array(meta["ch_mean"], dtype=np.float32),
         "ch_std": np.array(meta["ch_std"], dtype=np.float32)}

    # Tail-focus weights (T2=25)
    idx = np.linspace(0.0, 1.0, 25, dtype=np.float64)
    fw = np.exp(-0.5 * ((idx - 0.85) / 0.28) ** 2)
    fw = (fw / fw.sum()).astype(np.float32)
    q["focus_w"] = fw

    q["stem"] = quantize_conv(*fold_conv_bn(mdl.stem[0], mdl.stem[1]), S_IN, S_ACT)

    for st_name, stage, s_in_stage in [("s1", mdl.stage1, S_ACT), ("s2", mdl.stage2, S_PROB)]:
        q[f"{st_name}_proj"] = quantize_conv(*fold_conv_bn(stage.proj_in[0], stage.proj_in[1]), s_in_stage, S_ACT)
        layers = []
        for blk in stage.layers:
            dw_q = quantize_conv(*fold_conv_bn(blk.dw, blk.bn1), S_ACT, S_ACT)
            pw_q = quantize_conv(*fold_conv_bn(blk.pw, blk.bn2), S_ACT, S_ACT)
            layers.append((blk.pad, blk.dw.dilation[0], dw_q, pw_q))
        q[f"{st_name}_layers"] = layers
        q[f"{st_name}_head"] = quantize_conv(*fold_conv_bn(stage.head, None), S_ACT, None)

    def run_int8_one(x_raw_50x7: np.ndarray) -> np.ndarray:
        xn = (x_raw_50x7 - q["ch_mean"]) / q["ch_std"]  # (50, 7)
        xq = np.clip(np.round(xn.T / S_IN), -127, 127).astype(np.int8)  # (7, 50)

        # stem: k=3, stride=2, pad=1
        wq, bq, mu, rs, _ = q["stem"]
        acc = py_conv1d_int8(xq, wq, bq, stride=2, pad_l=1, pad_r=1)
        h = np.clip(py_requant(acc, mu, rs), 0, 255).astype(np.uint8)  # (d1, 25)

        def run_stage(h_in, st_name):
            wq, bq, mu, rs, _ = q[f"{st_name}_proj"]
            hs = np.clip(py_requant(py_conv1d_int8(h_in, wq, bq), mu, rs), 0, 255).astype(np.uint8)
            for pad, dil, dw_q, pw_q in q[f"{st_name}_layers"]:
                dw_w, dw_b, dw_m, dw_r, _ = dw_q
                hd = np.clip(py_requant(py_conv1d_int8(hs, dw_w, dw_b, dilation=dil, pad_l=pad, depthwise=True), dw_m, dw_r), 0, 255).astype(np.uint8)
                pw_w, pw_b, pw_m, pw_r, _ = pw_q
                hp = py_requant(py_conv1d_int8(hd, pw_w, pw_b), pw_m, pw_r)
                # Residual add in exact same S_ACT scale, then ReLU6 clamp [0, 127]!
                hs = np.clip(hp + hs.astype(np.int32), 0, 255).astype(np.uint8)
            hw, hb, _, _, hsc = q[f"{st_name}_head"]
            l_int = py_conv1d_int8(hs, hw, hb)
            return (l_int.astype(np.float32) * hsc[:, None])  # (K, 25)

        l1 = run_stage(h, "s1")
        # Softmax along class axis -> quantize to int8 [0, 127]
        l1m = l1 - l1.max(axis=0, keepdims=True)
        p1 = np.exp(l1m); p1 /= p1.sum(axis=0, keepdims=True)
        p1_q = np.clip(np.round(p1 / S_PROB), 0, 255).astype(np.uint8)

        l2 = run_stage(p1_q, "s2") + l1
        return (l2 * q["focus_w"][None, :]).sum(axis=1)  # (K,)

    # Verify FP32 vs Full-Int8 on X_val_sample
    Xn = (X_val_sample - q["ch_mean"]) / q["ch_std"]
    with torch.no_grad():
        fp_logits = mdl(torch.from_numpy(Xn).permute(0, 2, 1)).numpy()
    q_logits = np.stack([run_int8_one(X_val_sample[i]) for i in range(len(X_val_sample))], axis=0)

    fp_pred = fp_logits.argmax(axis=1)
    q_pred  = q_logits.argmax(axis=1)
    agree = (fp_pred == q_pred).mean() * 100.0
    sc_i = classes.index("抓挠")
    fp_p = np.exp(fp_logits - fp_logits.max(1, keepdims=True)); fp_p /= fp_p.sum(1, keepdims=True)
    q_p  = np.exp(q_logits  - q_logits.max(1, keepdims=True));  q_p  /= q_p.sum(1, keepdims=True)
    sc_mae = np.abs(fp_p[:, sc_i] - q_p[:, sc_i]).mean()

    # Exact Flash bytes (int8 weights + int32 biases + int32 mults + int8 rshifts)
    def count_bytes(layer_tuple):
        wq, bq, mu, rs, _ = layer_tuple
        return wq.size + bq.size * 4 + mu.size * 4 + rs.size
    flash_b = count_bytes(q["stem"])
    for st in ("s1", "s2"):
        flash_b += count_bytes(q[f"{st}_proj"])
        for _, _, dw_q, pw_q in q[f"{st}_layers"]:
            flash_b += count_bytes(dw_q) + count_bytes(pw_q)
        hw, hb, _, _, hsc = q[f"{st}_head"]
        flash_b += hw.size + hb.size * 4 + hsc.size * 4

    print(f"  [Tiny-MSTCN-{tier}] Flash(incl. bias/requant)={flash_b/1024:.1f} KB | FP32-vs-FullInt8 argmax agree={agree:.2f}% | scratch prob MAE={sc_mae:.4f}", flush=True)
    return q, flash_b, fp_logits[:5], q_logits[:5]

def fmt_arr(arr: np.ndarray, ctype: str, name: str, per_line: int = 16) -> str:
    flat = arr.reshape(-1)
    lines = [f"static const {ctype} {name}[{len(flat)}] = {{"]
    for i in range(0, len(flat), per_line):
        chunk = flat[i:i+per_line]
        if ctype == "float":
            s = ", ".join(f"{float(v):.7g}f" for v in chunk)
        else:
            s = ", ".join(str(int(v)) for v in chunk)
        lines.append("  " + s + ("," if i + per_line < len(flat) else ""))
    lines.append("};")
    return "\n".join(lines)

def write_weight_header(q: dict, out_path: str):
    t = q["tier"]
    P = f"MSTCN_{t.upper()}"
    parts = [
        f"#ifndef WEIGHTS_TINY_MSTCN_{t.upper()}_H",
        f"#define WEIGHTS_TINY_MSTCN_{t.upper()}_H",
        "#include <stdint.h>",
        '#include "tiny_mstcn_int8.h"',
        "",
        fmt_arr(q["ch_mean"], "float", f"{P}_CH_MEAN", 7),
        fmt_arr(q["ch_std"],  "float", f"{P}_CH_STD",  7),
        fmt_arr(q["focus_w"], "float", f"{P}_FOCUS_W", 10),
        "",
    ]

    def emit_conv(tag, tup, is_head=False):
        wq, bq, mu, rs, osc = tup
        parts.append(fmt_arr(wq, "int8_t",  f"{P}_{tag}_W"))
        parts.append(fmt_arr(bq, "int32_t", f"{P}_{tag}_B"))
        if is_head:
            parts.append(fmt_arr(osc, "float", f"{P}_{tag}_SCALE", 9))
        else:
            parts.append(fmt_arr(mu, "int32_t", f"{P}_{tag}_M"))
            parts.append(fmt_arr(rs, "int8_t",  f"{P}_{tag}_R"))

    emit_conv("STEM", q["stem"])
    for st in ("s1", "s2"):
        ST = st.upper()
        emit_conv(f"{ST}_PROJ", q[f"{st}_proj"])
        for li, (pad, dil, dw_q, pw_q) in enumerate(q[f"{st}_layers"]):
            emit_conv(f"{ST}_L{li}_DW", dw_q)
            emit_conv(f"{ST}_L{li}_PW", pw_q)
        emit_conv(f"{ST}_HEAD", q[f"{st}_head"], is_head=True)

        # Layer descriptor array
        parts.append(f"static const mstcn_ds_block_t {P}_{ST}_BLOCKS[{len(q[f'{st}_layers'])}] = {{")
        for li, (pad, dil, _, _) in enumerate(q[f"{st}_layers"]):
            parts.append(
                f"  {{ {dil}, {pad}, {P}_{ST}_L{li}_DW_W, {P}_{ST}_L{li}_DW_B, {P}_{ST}_L{li}_DW_M, {P}_{ST}_L{li}_DW_R,"
                f" {P}_{ST}_L{li}_PW_W, {P}_{ST}_L{li}_PW_B, {P}_{ST}_L{li}_PW_M, {P}_{ST}_L{li}_PW_R }},"
            )
        parts.append("};")

    parts.append(f"""
static const mstcn_model_t TINY_MSTCN_{t.upper()}_MODEL = {{
  .d1 = {q['d1']}, .d2 = {q['d2']}, .n_classes = {q['n_classes']},
  .n_layers1 = {len(q['s1_layers'])}, .n_layers2 = {len(q['s2_layers'])},
  .ch_mean = {P}_CH_MEAN, .ch_std = {P}_CH_STD, .focus_w = {P}_FOCUS_W,
  .stem_w = {P}_STEM_W, .stem_b = {P}_STEM_B, .stem_m = {P}_STEM_M, .stem_r = {P}_STEM_R,
  .s1_proj_w = {P}_S1_PROJ_W, .s1_proj_b = {P}_S1_PROJ_B, .s1_proj_m = {P}_S1_PROJ_M, .s1_proj_r = {P}_S1_PROJ_R,
  .s1_blocks = {P}_S1_BLOCKS,
  .s1_head_w = {P}_S1_HEAD_W, .s1_head_b = {P}_S1_HEAD_B, .s1_head_scale = {P}_S1_HEAD_SCALE,
  .s2_proj_w = {P}_S2_PROJ_W, .s2_proj_b = {P}_S2_PROJ_B, .s2_proj_m = {P}_S2_PROJ_M, .s2_proj_r = {P}_S2_PROJ_R,
  .s2_blocks = {P}_S2_BLOCKS,
  .s2_head_w = {P}_S2_HEAD_W, .s2_head_b = {P}_S2_HEAD_B, .s2_head_scale = {P}_S2_HEAD_SCALE,
}};
#endif
""")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    # Load 500 real 25Hz 3-axis validation windows from cache for verification
    X_mm = np.load("/app/tmp/win_cache/d698fde767e65c8834c1bec51b386292/X.npy", mmap_mode="r")
    rng = np.random.default_rng(123)
    ix = np.sort(rng.choice(len(X_mm), size=500, replace=False))
    blk = np.asarray(X_mm[ix], dtype=np.float32)
    w = blk[:, 50:150:2, :][:, :, [0, 1, 2, 6, 7, 8, 9]].copy()
    dv = np.diff(w[:, :, 0], axis=1); dh = np.diff(w[:, :, 1], axis=1)
    w[:, 0, 4] = 0.0; w[:, 1:, 4] = np.sqrt(dv * dv + dh * dh)

    print("=== Exporting & Verifying Full-Int8 Tiny-MSTCN (n / s / l) ===", flush=True)
    test_vectors = {}
    for tier, mdir in MODELS:
        q, fb, fp5, q5 = extract_and_verify(tier, mdir, w)
        write_weight_header(q, f"{OUT_DIR}/weights_tiny_mstcn_{tier}.h")
        test_vectors[tier] = {"q_logits": q5.tolist(), "fp_logits": fp5.tolist()}

    # Save 5 sample windows for C binary bit-exactness self-test
    np.save(f"{OUT_DIR}/test_x5.npy", w[:5])
    json.dump(test_vectors, open(f"{OUT_DIR}/test_ref.json", "w"), indent=2)
    print(f"Exported weight headers to {OUT_DIR}", flush=True)

if __name__ == "__main__":
    main()
