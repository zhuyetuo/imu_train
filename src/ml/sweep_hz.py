"""GPU 加速的「3 轴采样频率 16~30Hz」自动寻优脚本。

固定窗口时长 4.0s、步长 0.5s、4 分类（未佩戴/静止·休息/活动/抓挠）与 #72 同架构 1D-CNN ([40,80,128], k=9)，
扫描 hz ∈ [16, 18, 20, 22, 25, 28, 30]，在 RTX 5090 上用 3 折分组交叉验证对比：
1. 全部可用 CSV（16Hz 会纳入 16Hz 老数据，>16Hz 自动跳过）；
2. 共同高采样率子集（仅统计在 30Hz 下也可用的样本，剔除样本量差异，纯看采样率本身的影响）；
3. 端侧 int8 Flash / RAM 精确估算（含 3×MaxPool + Flatten FC 随窗口点数变化）。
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


def estimate_cnn_flatten_footprint(n_ch: int, window_pts: int, n_classes: int, filters: list[int], k: int) -> tuple[float, float]:
    """估算 algo_tinyml 实际导出的 int8 1D-CNN（3×MaxPool(2) + Flatten + Dense）Flash 与 RAM (KB)。"""
    n_w = 0
    n_b = 0
    in_ch, t = n_ch, window_pts
    peak_act = in_ch * t * 2
    for oc in filters:
        n_w += oc * in_ch * k
        n_b += oc
        peak_act = max(peak_act, in_ch * t + oc * t)
        in_ch, t = oc, max(1, t // 2)
    # algo_tinyml 导出是 Flatten + Dense（非 GAP）
    n_w += n_classes * (in_ch * t)
    n_b += n_classes
    flash_bytes = n_w + n_b * 12 + 7000  # + ~7KB runtime
    ram_bytes = peak_act + window_pts * n_ch * 4 + 4800  # + window buf + 4.8KB post_state
    return round(flash_bytes / 1024.0, 1), round(ram_bytes / 1024.0, 1)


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
    ap.add_argument("--spec", default="tmp/train_v2_job72.json")
    ap.add_argument("--hz_list", default="16,18,20,22,25,28,30")
    ap.add_argument("--window_s", type=float, default=4.0)
    ap.add_argument("--stride_s", type=float, default=0.5)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--focus", default="抓挠")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="results/sweep_hz_3ax_16_30.json")
    args = ap.parse_args()

    t_all = time.time()
    spec = json.load(open(args.spec))
    axes = int(spec.get("axes", 3))
    classes = list(spec["classes"])
    remap = spec["label_remap"]
    still_g = spec.get("still_motion_g", 0.005)
    hz_list = [float(x.strip()) for x in args.hz_list.split(",") if x.strip()]
    cfg = tv2.cnn_params({"filters": [40, 80, 128], "kernel_size": 9})[0]

    print("=" * 76)
    print(f"▶ GPU 采样频率寻优 | axes={axes} | 4类={classes} | CNN=[40,80,128] k=9")
    print(f"▶ 频率列表: {hz_list} Hz | 窗口={args.window_s}s 步长={args.stride_s}s | folds={args.folds} epochs={args.epochs}")
    print("=" * 76, flush=True)

    segs = tv2.collect_segments(spec["datasets"], spec["nas_root"], remap, classes, [])
    for i, s in enumerate(segs):
        s["idx"] = i
    by_csv: dict[str, list] = {}
    for s in segs:
        by_csv.setdefault(s["csv"], []).append(s)

    # 先按最高频 (30Hz) 找出共同高采样率 CSV 集合，用于公平对照
    max_hz = max(hz_list)
    print(f"▶ 扫描共同高采样率 CSV 集合（按 {max_hz:g}Hz 校验）...", flush=True)
    common_csvs: set[str] = set()
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for p, tl, err in ex.map(
            tv2._build_one,
            [(p, ss, max_hz, axes, False) for p, ss in by_csv.items()],
            chunksize=16,
        ):
            if not err and tl is not None:
                common_csvs.add(p)
    print(f"  30Hz 可用共同 CSV: {len(common_csvs)} / {len(by_csv)} ({time.time() - t0:.1f}s)\n", flush=True)

    results = []
    for hz in hz_list:
        t_hz = time.time()
        W = max(16, int(round(args.window_s * hz)))
        S = max(4, int(round(args.stride_s * hz)))
        print(f"──▶ 测试 {hz:g}Hz (W={W}点 / S={S}点) ──────────────────────────", flush=True)

        t_load = time.time()
        tls = {}
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
            for p, tl, err in ex.map(
                tv2._build_one,
                [(p, ss, hz, axes, False) for p, ss in by_csv.items()],
                chunksize=16,
            ):
                if not err and tl is not None:
                    tls[p] = tl
        load_s = time.time() - t_load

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

        proba_c = np.zeros((len(y_ev), len(classes)), dtype=np.float32)
        for k_fold, (_, te) in enumerate(splits):
            test_g = set(g_ev[te])
            tr_idx = np.flatnonzero(~np.isin(g_tr, list(test_g)))
            net, mu, sd, _ = tv2.fit_cnn(Xtr_m, y_tr[tr_idx], len(classes), cfg, args.epochs, seed=k_fold, idx=tr_idx)
            p = tv2.cnn_proba(net, mu, sd, Xev_m[te])
            proba_c[te] = tv2.apply_motion_gate(p, mot_ev[te], gate)
            del net

        sc_all = eval_scores(y_ev, proba_c, classes, args.focus)
        common_mask = np.array([segs[s]["csv"] in common_csvs for s in seg_ev], dtype=bool)
        sc_common = eval_scores(y_ev[common_mask], proba_c[common_mask], classes, args.focus) if common_mask.any() else sc_all

        fl_kb, ram_kb = estimate_cnn_flatten_footprint(Xev_m.shape[2], W, len(classes), cfg["filters"], cfg["kernel_size"])
        row = {
            "hz": hz,
            "window_pts": W,
            "stride_pts": S,
            "n_csv": len(tls),
            "n_ev_windows": int(len(y_ev)),
            "n_common_windows": int(common_mask.sum()),
            "flash_kb": fl_kb,
            "ram_kb": ram_kb,
            "load_sec": round(load_s, 1),
            "total_sec": round(time.time() - t_hz, 1),
            "all": sc_all,
            "common": sc_common,
        }
        results.append(row)
        print(
            f"  [{hz:g}Hz] CSV={len(tls)} | 全部: macF1={sc_all['macro_f1']:.4f} 抓挠F1={sc_all['focus_f1']:.4f} "
            f"(P={sc_all['focus_p']:.3f} R={sc_all['focus_r']:.3f}) | "
            f"共同子集: macF1={sc_common['macro_f1']:.4f} 抓挠F1={sc_common['focus_f1']:.4f} | "
            f"Flash≈{fl_kb}KB RAM≈{ram_kb}KB | {row['total_sec']}s",
            flush=True,
        )

        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"spec": args.spec, "axes": axes, "classes": classes, "results": results}, f, ensure_ascii=False, indent=2)

        del tls, Xtr_m, Xev_m, proba_c
        gc.collect()

    print("\n" + "=" * 76)
    print(f"✓ 全部完成，总耗时 {time.time() - t_all:.1f}s，结果已保存：{args.out}")
    best_all = max(results, key=lambda r: r["all"]["focus_f1"])
    best_com = max(results, key=lambda r: r["common"]["focus_f1"])
    print(f"★ 全部样本最优抓挠 F1: {best_all['hz']:g}Hz -> 抓挠F1={best_all['all']['focus_f1']:.4f}, macF1={best_all['all']['macro_f1']:.4f}")
    print(f"★ 共同子集最优抓挠 F1: {best_com['hz']:g}Hz -> 抓挠F1={best_com['common']['focus_f1']:.4f}, macF1={best_com['common']['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
