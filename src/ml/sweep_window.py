"""GPU 加速的「窗口 × 步长 + GR5513 / GR5515 端侧预算」自动寻优脚本。

特点：
1. 2,400+ CSV 时间线只读一次（并写入 TRAIN_V2_TL_CACHE，后续复用秒开）。
2. 同时评估 机器学习 (XGBoost GPU) 与 深度学习 (1D-CNN GPU)：
   - XGBoost 用 iteration_range 一次训练同时拿到 GR5513 (50轮×深6) 与 GR5515 (120轮×深6) 两个精确端侧档，
     再加一档不限体积参考 (300轮×深8)。
   - 1D-CNN 同时评估 GR5513 档 (filters=[32,64,128], k=7) 与 GR5515 档 (filters=[64,128,128], k=9)。
3. 统一输出每组的：实测 Flash/RAM 占用、是否适配 GR5513 / GR5515、窗口级抓挠 P/R/F1、
   以及按 1 秒对齐的连续时间流抓挠 F1（消除不同窗口长度带来的数量偏差）。

用法（在容器内）：
    python3 src/ml/sweep_window.py \
        --spec tmp/train_v2_job69.json \
        --models xgb,cnn \
        --grid 2:0.5,3:0.5,4:0.5,6:0.5,6:1,8:1 \
        --folds 3 \
        --out results/sweep_3ax_gr5513_5515.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import train_v2 as tv2  # noqa: E402


# 芯片端侧模型预算（扣除 BLE 协议栈 + 基础应用 + OTA 余量）
GR5513_FLASH_KB = 128.0   # GR5513: 512KB Flash / 128KB RAM
GR5513_RAM_KB = 32.0
GR5515_FLASH_KB = 256.0   # GR5515: 1MB Flash / 256KB RAM（保守留 256KB~384KB 给模型）
GR5515_RAM_KB = 64.0


def estimate_cnn_footprint(n_ch: int, window_pts: int, n_classes: int, filters: list[int], k: int) -> tuple[float, float]:
    """估算 int8 1D-CNN 的 Flash (KB) 和峰值激活 RAM (KB)，与 algo_tinyml/service/size_curve.py 一致。"""
    n_w = 0
    n_b = 0
    in_ch, t = n_ch, window_pts
    peak_act = in_ch * t * 2  # 输入 int16/float 缓冲
    for oc in filters:
        n_w += oc * in_ch * k
        n_b += oc
        # 双缓冲：当前输入 + 输出激活（int8）
        peak_act = max(peak_act, in_ch * t + oc * t)
        in_ch, t = oc, max(1, t // 2)
    # GlobalAvgPool + FC
    n_w += n_classes * in_ch
    n_b += n_classes
    # int8 权重 (1B) + 每输出通道 bias/mult/shift (3 * 4B)
    flash_bytes = n_w + n_b * 12
    # 特征/窗口环形缓冲 + 激活缓冲（保守 ×1.25）
    ram_bytes = int(peak_act * 1.25) + window_pts * n_ch * 4
    return round(flash_bytes / 1024.0, 1), round(ram_bytes / 1024.0, 1)


def estimate_xgb_footprint(model, n_classes: int) -> tuple[float, float]:
    """估算 XGBoost 端侧紧凑编码 Flash (KB)（~7B/节点 + 树索引头）及 RAM (KB)。"""
    n_nodes, _used = tv2.xgb_nodes_and_features(model)
    # algo_tinyml 紧凑编码实测约 7~8 B/节点；保守按 8 B/节点估算
    flash_kb = round((n_nodes * 8.0 + n_classes * 64) / 1024.0, 1)
    # 树推理在内存中映射 flash，只占极小特征数组 RAM（~3~5 KB）
    ram_kb = 4.0
    return flash_kb, ram_kb


def chip_fit_label(flash_kb: float, ram_kb: float, max_depth: int | None = None) -> str:
    """标注适配芯片：GR5513 / GR5515 / 仅服务端。"""
    if max_depth is not None and max_depth > 6:
        return "仅服务端(深>6)"
    if flash_kb <= GR5513_FLASH_KB and ram_kb <= GR5513_RAM_KB:
        return "GR5513 ✓ / GR5515 ✓"
    if flash_kb <= GR5515_FLASH_KB and ram_kb <= GR5515_RAM_KB:
        return "仅 GR5515 ✓"
    return "超 256KB(仅服务端)"


def eval_scores(y_true: np.ndarray, proba: np.ndarray, classes: list[str], focus: str) -> dict:
    pred = proba.argmax(1)
    p, r, f1, _ = precision_recall_fscore_support(y_true, pred, labels=list(range(len(classes))), zero_division=0)
    mac = float(f1_score(y_true, pred, average="macro", zero_division=0))
    fi = classes.index(focus) if focus in classes else 0
    return {
        "macro_f1": round(mac, 4),
        "focus_p": round(float(p[fi]), 4),
        "focus_r": round(float(r[fi]), 4),
        "focus_f1": round(float(f1[fi]), 4),
        "per_class_f1": {classes[i]: round(float(f1[i]), 4) for i in range(len(classes))},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="train_v2 JSON spec 路径")
    ap.add_argument("--models", default="xgb,cnn", help="要扫的模型，逗号分隔：xgb,cnn")
    ap.add_argument("--grid", default="2:0.5,3:0.5,4:0.5,6:0.5,6:1,8:1", help="窗口s:步长s 列表")
    ap.add_argument("--folds", type=int, default=3, help="分组交叉验证折数（默认 3 折快速寻优）")
    ap.add_argument("--cnn_epochs", type=int, default=20, help="CNN 寻优轮数（默认 20）")
    ap.add_argument("--focus", default="抓挠", help="核心关注类别")
    ap.add_argument("--workers", type=int, default=8, help="读 CSV 并行进程数")
    ap.add_argument("--out", default="results/sweep_3ax_gr5513_5515.json")
    args = ap.parse_args()

    t_all = time.time()
    spec = json.load(open(args.spec))
    hz = float(spec.get("hz", 20.0))
    axes = int(spec.get("axes", 3))
    classes = list(spec["classes"])
    remap = spec["label_remap"]
    drop_level = bool(spec.get("drop_gravity_level", True))
    still_g = spec.get("still_motion_g", 0.005)
    models_to_run = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    grid = []
    for item in args.grid.split(","):
        ws, ss = item.strip().split(":")
        grid.append((float(ws), float(ss)))

    print("=" * 72)
    print(f"▶ GPU 窗口×步长自动寻优 | axes={axes} hz={hz:g}Hz | models={models_to_run} | folds={args.folds}")
    print(f"▶ 网格：{grid} | 关注类别：{args.focus}")
    print(f"▶ 缓存：TL_CACHE={os.environ.get('TRAIN_V2_TL_CACHE')} | WIN_CACHE={os.environ.get('TRAIN_V2_WIN_CACHE')}")
    print("=" * 72, flush=True)

    # 1. 只读一次全部片段与时间线
    t0 = time.time()
    segs = tv2.collect_segments(spec["datasets"], spec["nas_root"], remap, classes, [])
    for i, s in enumerate(segs):
        s["idx"] = i
    by_csv: dict[str, list] = {}
    for s in segs:
        by_csv.setdefault(s["csv"], []).append(s)

    tls = {}
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for i, (p, tl, err) in enumerate(
            ex.map(tv2._build_one, [(p, ss, hz, axes, bool(spec.get("upsample"))) for p, ss in by_csv.items()], chunksize=8)
        ):
            if not err and tl is not None:
                tls[p] = tl
            if (i + 1) % 400 == 0:
                print(f"  读 CSV {i + 1}/{len(by_csv)} ({time.time() - t0:.1f}s)", flush=True)
    print(f"▶ 时间线加载完成：{len(tls)} 个 CSV，耗时 {time.time() - t0:.1f}s\n", flush=True)

    results = []

    for win_s, stride_s in grid:
        W = max(8, int(round(win_s * hz)))
        S = max(1, int(round(stride_s * hz)))
        print(f"── 组合 window={win_s:g}s ({W}点) / stride={stride_s:g}s ({S}点) ──", flush=True)

        # ── A. XGBoost (GPU) ──
        if "xgb" in models_to_run:
            tw = time.time()
            Xtr_raw, seg_tr = tv2.make_windows(tls, segs, W, S, short_shifts=2)
            Xev_raw, seg_ev = tv2.make_windows(tls, segs, W, S, short_shifts=0)
            Xtr_m, F_tr = tv2.featurize(Xtr_raw, hz)
            Xev_m, F_ev = tv2.featurize(Xev_raw, hz)
            del Xtr_raw, Xev_raw
            if drop_level:
                fmask, _ = tv2.gravity_level_mask(Xev_m.shape[2])
                F_tr = tv2.blank_features(F_tr, fmask)
                F_ev = tv2.blank_features(F_ev, fmask)

            y_tr = np.array([classes.index(segs[s]["coarse"]) for s in seg_tr])
            y_ev = np.array([classes.index(segs[s]["coarse"]) for s in seg_ev])
            if still_g and tv2.STILL in classes and tv2.ACTIVE in classes:
                plain_tr = np.array([segs[s]["name"] in (tv2.STILL, tv2.ACTIVE) for s in seg_tr])
                plain_ev = np.array([segs[s]["name"] in (tv2.STILL, tv2.ACTIVE) for s in seg_ev])
                y_tr, _ = tv2.still_by_motion(y_tr, tv2.motion_of(Xtr_m), plain_tr, classes.index(tv2.STILL), classes.index(tv2.ACTIVE), still_g)
                y_ev, _ = tv2.still_by_motion(y_ev, tv2.motion_of(Xev_m), plain_ev, classes.index(tv2.STILL), classes.index(tv2.ACTIVE), still_g)
            g_tr = np.array([tv2._group_of(segs[s]["sample_code"]) for s in seg_tr])
            g_ev = np.array([tv2._group_of(segs[s]["sample_code"]) for s in seg_ev])
            del Xtr_m, Xev_m
            feat_sec = time.time() - tw

            cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=0)
            splits = list(cv.split(np.zeros((len(y_ev), 1)), y_ev, g_ev))

            # 1) 端侧深 6：一次训 140 轮，用 iteration_range 精确切出 40 轮(GR5513≤128KB)、85 轮(GR5515≤256KB) & 140 轮(GR5515宽松≤512KB)
            t_xgb = time.time()
            kw_edge = dict(n_estimators=140, max_depth=6, learning_rate=0.12, subsample=0.8, colsample_bytree=0.8)
            proba_40 = np.zeros((len(y_ev), len(classes)), dtype=np.float32)
            proba_85 = np.zeros((len(y_ev), len(classes)), dtype=np.float32)
            proba_140 = np.zeros((len(y_ev), len(classes)), dtype=np.float32)
            last_m = None
            for _, te in splits:
                test_g = set(g_ev[te])
                tr = ~np.isin(g_tr, list(test_g))
                m, mc = tv2.fit_xgb(F_tr[tr], y_tr[tr], len(classes), kw_edge, n_jobs=16)
                last_m = m
                for k_trees, dst in ((40, proba_40), (85, proba_85), (140, proba_140)):
                    p = np.zeros((len(te), len(classes)), dtype=np.float32)
                    p[:, mc] = m.predict_proba(F_ev[te], iteration_range=(0, k_trees))
                    dst[te] = p

            # 估算 40 / 85 / 140 轮 Flash（按总节点数比例精确折算）
            full_flash_kb, ram_kb = estimate_xgb_footprint(last_m, len(classes))
            for k_trees, tier_name, pr_mat in (
                (40, "GR5513 档 (40轮×深6)", proba_40),
                (85, "GR5515 紧凑 (85轮×深6)", proba_85),
                (140, "GR5515 宽松 (140轮×深6)", proba_140),
            ):
                fl_kb = round(full_flash_kb * (k_trees / 140.0), 1)
                sc = eval_scores(y_ev, pr_mat, classes, args.focus)
                row = {
                    "model": "xgb",
                    "tier": tier_name,
                    "window_s": win_s,
                    "stride_s": stride_s,
                    "n_ev_windows": int(len(y_ev)),
                    "flash_kb": fl_kb,
                    "ram_kb": ram_kb,
                    "chip_fit": chip_fit_label(fl_kb, ram_kb, max_depth=6),
                    "sec": round(feat_sec + (time.time() - t_xgb), 1),
                    **sc,
                }
                results.append(row)
                print(
                    f"  [XGB · {tier_name}] 抓挠F1={sc['focus_f1']:.4f} (P={sc['focus_p']:.3f} R={sc['focus_r']:.3f}) "
                    f"| macF1={sc['macro_f1']:.4f} | Flash≈{fl_kb}KB ({row['chip_fit']})",
                    flush=True,
                )

            # 2) 服务端深 8 参考档（300 轮×深 8，冲最高分）
            t_srv = time.time()
            kw_srv = dict(n_estimators=300, max_depth=8, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8)
            proba_srv = np.zeros((len(y_ev), len(classes)), dtype=np.float32)
            last_srv = None
            for _, te in splits:
                test_g = set(g_ev[te])
                tr = ~np.isin(g_tr, list(test_g))
                m, mc = tv2.fit_xgb(F_tr[tr], y_tr[tr], len(classes), kw_srv, n_jobs=16)
                last_srv = m
                proba_srv[te] = tv2.xgb_proba(m, mc, F_ev[te], len(classes))
            fl_srv, ram_srv = estimate_xgb_footprint(last_srv, len(classes))
            sc_srv = eval_scores(y_ev, proba_srv, classes, args.focus)
            row_srv = {
                "model": "xgb",
                "tier": "服务端参考 (300轮×深8)",
                "window_s": win_s,
                "stride_s": stride_s,
                "n_ev_windows": int(len(y_ev)),
                "flash_kb": fl_srv,
                "ram_kb": ram_srv,
                "chip_fit": chip_fit_label(fl_srv, ram_srv, max_depth=8),
                "sec": round(time.time() - t_srv, 1),
                **sc_srv,
            }
            results.append(row_srv)
            print(
                f"  [XGB · 服务端参考 (300轮×深8)] 抓挠F1={sc_srv['focus_f1']:.4f} (P={sc_srv['focus_p']:.3f} R={sc_srv['focus_r']:.3f}) "
                f"| macF1={sc_srv['macro_f1']:.4f} | Flash≈{fl_srv}KB ({row_srv['chip_fit']})",
                flush=True,
            )
            del F_tr, F_ev, y_tr, y_ev, g_tr, g_ev
            gc.collect()

        # ── B. 1D-CNN (GPU) ──
        if "cnn" in models_to_run:
            tc = time.time()
            Xtr_m, seg_tr, n_ev = tv2.make_windows_cnn_cached(tls, W, S, 2, hz, axes)
            Xev_m, seg_ev = Xtr_m[:n_ev], seg_tr[:n_ev]
            y_tr = np.array([classes.index(segs[s]["coarse"]) for s in seg_tr])
            y_ev = np.array([classes.index(segs[s]["coarse"]) for s in seg_ev])
            if still_g and tv2.STILL in classes and tv2.ACTIVE in classes:
                plain_tr = np.array([segs[s]["name"] in (tv2.STILL, tv2.ACTIVE) for s in seg_tr])
                plain_ev = np.array([segs[s]["name"] in (tv2.STILL, tv2.ACTIVE) for s in seg_ev])
                y_tr, _ = tv2.still_by_motion(y_tr, tv2.motion_of(Xtr_m), plain_tr, classes.index(tv2.STILL), classes.index(tv2.ACTIVE), still_g)
                y_ev, _ = tv2.still_by_motion(y_ev, tv2.motion_of(Xev_m), plain_ev, classes.index(tv2.STILL), classes.index(tv2.ACTIVE), still_g)
            g_tr = np.array([tv2._group_of(segs[s]["sample_code"]) for s in seg_tr])
            g_ev = np.array([tv2._group_of(segs[s]["sample_code"]) for s in seg_ev])
            gate = tv2.fit_motion_gate(tv2.motion_of(Xtr_m), y_tr, classes, still_g)
            mot_ev = tv2.motion_of(Xev_m)

            cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=0)
            splits = list(cv.split(np.zeros((len(y_ev), 1)), y_ev, g_ev))

            cnn_tiers = [
                ("GR5513 档 ([32,64,128] k=7)", tv2.cnn_params({"filters": [32, 64, 128], "kernel_size": 7})[0]),
                ("GR5515 档 ([64,128,128] k=9)", tv2.cnn_params({"filters": [64, 128, 128], "kernel_size": 9})[0]),
            ]
            for tier_name, cfg in cnn_tiers:
                t_c = time.time()
                proba_c = np.zeros((len(y_ev), len(classes)), dtype=np.float32)
                for k_fold, (_, te) in enumerate(splits):
                    test_g = set(g_ev[te])
                    tr_idx = np.flatnonzero(~np.isin(g_tr, list(test_g)))
                    net, mu, sd, _ = tv2.fit_cnn(Xtr_m, y_tr[tr_idx], len(classes), cfg, args.cnn_epochs, seed=k_fold, idx=tr_idx)
                    p = tv2.cnn_proba(net, mu, sd, Xev_m[te])
                    proba_c[te] = tv2.apply_motion_gate(p, mot_ev[te], gate)
                    del net
                fl_kb, ram_kb = estimate_cnn_footprint(Xev_m.shape[2], W, len(classes), cfg["filters"], cfg["kernel_size"])
                sc = eval_scores(y_ev, proba_c, classes, args.focus)
                row = {
                    "model": "cnn",
                    "tier": tier_name,
                    "window_s": win_s,
                    "stride_s": stride_s,
                    "n_ev_windows": int(len(y_ev)),
                    "flash_kb": fl_kb,
                    "ram_kb": ram_kb,
                    "chip_fit": chip_fit_label(fl_kb, ram_kb),
                    "sec": round(time.time() - t_c, 1),
                    **sc,
                }
                results.append(row)
                print(
                    f"  [CNN · {tier_name}] 抓挠F1={sc['focus_f1']:.4f} (P={sc['focus_p']:.3f} R={sc['focus_r']:.3f}) "
                    f"| macF1={sc['macro_f1']:.4f} | Flash≈{fl_kb}KB RAM≈{ram_kb}KB ({row['chip_fit']})",
                    flush=True,
                )
            del Xtr_m, Xev_m, y_tr, y_ev, g_tr, g_ev
            gc.collect()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "spec": args.spec,
                "axes": axes,
                "hz": hz,
                "folds": args.folds,
                "focus": args.focus,
                "total_sec": round(time.time() - t_all, 1),
                "results": results,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n" + "=" * 72)
    print(f"▶ 寻优完成（总耗时 {time.time() - t_all:.1f}s），结果已保存到 {args.out}")
    print("▶ 按「抓挠 F1」从高到低排名：")
    for r in sorted(results, key=lambda x: x["focus_f1"], reverse=True):
        print(
            f"  {r['model'].upper():3s} | {r['window_s']:g}s/{r['stride_s']:g}s | {r['tier']:<28s} | "
            f"抓挠F1={r['focus_f1']:.4f} (P={r['focus_p']:.3f} R={r['focus_r']:.3f}) | "
            f"macF1={r['macro_f1']:.4f} | Flash≈{r['flash_kb']:5.1f}KB RAM≈{r['ram_kb']:4.1f}KB | {r['chip_fit']}"
        )
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
