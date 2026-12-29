"""GPU 加速两阶段自动超参寻优（采样率 × 窗口 × 步长），供 label_service 训练任务按需调用。

阶段 1：固定默认窗口/步长，扫描候选采样率 hz → 选出最优 hz；
阶段 2：固定最优 hz，扫描候选 (window_s, stride_s) → 选出最优窗口几何（已跑过的组合自动复用不重复算）。
支持 cnn (RTX 5090 PyTorch GPU)、xgb (XGBoost CUDA GPU)、rf (多核 CPU)。
"""

from __future__ import annotations

import argparse
import gc
import json
import math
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


def _est_cnn_kb(n_ch: int, window_pts: int, n_classes: int, filters: list[int], k: int) -> tuple[float, float]:
    n_w, n_b, in_ch, t = 0, 0, n_ch, window_pts
    peak_act = in_ch * t * 2
    for oc in filters:
        n_w += oc * in_ch * k
        n_b += oc
        peak_act = max(peak_act, in_ch * t + oc * t)
        in_ch, t = oc, max(1, t // 2)
    n_w += n_classes * (in_ch * t)
    n_b += n_classes
    flash_kb = round((n_w + n_b * 12 + 7000) / 1024.0, 1)
    ram_kb = round((peak_act + window_pts * n_ch * 4 + 4800) / 1024.0, 1)
    return flash_kb, ram_kb


def _eval_scores(y_true: np.ndarray, proba: np.ndarray, classes: list[str], focus: str) -> dict:
    pred = proba.argmax(1)
    p, r, f1, _ = precision_recall_fscore_support(y_true, pred, labels=list(range(len(classes))), zero_division=0)
    mac = float(f1_score(y_true, pred, average="macro", zero_division=0))
    fi = classes.index(focus) if focus in classes else 0
    return {
        "macro_f1": round(mac, 4),
        "focus_p": round(float(p[fi]), 4),
        "focus_r": round(float(r[fi]), 4),
        "focus_f1": round(float(f1[fi]), 4),
    }


def _load_tls(by_csv: dict, hz: float, axes: int, workers: int) -> dict:
    tls = {}
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        for p, tl, err in ex.map(
            tv2._build_one,
            [(p, ss, hz, axes, False) for p, ss in by_csv.items()],
            chunksize=16,
        ):
            if not err and tl is not None:
                tls[p] = tl
    return tls


def _run_trial(
    tls: dict,
    segs: list[dict],
    spec: dict,
    hz: float,
    win_s: float,
    stride_s: float,
    folds: int,
    cnn_epochs: int,
    focus: str,
    n_jobs: int,
) -> dict:
    t0 = time.time()
    axes = int(spec.get("axes", 3))
    classes = list(spec["classes"])
    still_g = spec.get("still_motion_g")
    model_type = str(spec.get("model", "cnn")).lower()
    W = min(128, max(16, int(math.floor(win_s * hz + 1e-9))))
    S = max(4, int(round(stride_s * hz)))

    if model_type == "cnn":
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

        mp = dict(spec.get("model_params") or {})
        cfg = tv2.cnn_params(mp)[0]
        cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=0)
        proba = np.zeros((len(y_ev), len(classes)), dtype=np.float32)
        for kf, (_, te) in enumerate(cv.split(np.zeros((len(y_ev), 1)), y_ev, g_ev)):
            test_g = set(g_ev[te])
            tr_idx = np.flatnonzero(~np.isin(g_tr, list(test_g)))
            net, mu, sd, _ = tv2.fit_cnn(Xtr_m, y_tr[tr_idx], len(classes), cfg, cnn_epochs, seed=kf, idx=tr_idx)
            p = tv2.cnn_proba(net, mu, sd, Xev_m[te])
            proba[te] = tv2.apply_motion_gate(p, mot_ev[te], gate)
            del net
        sc = _eval_scores(y_ev, proba, classes, focus)
        fl_kb, ram_kb = _est_cnn_kb(Xev_m.shape[2], W, len(classes), cfg["filters"], cfg["kernel_size"])
        n_ev_win = int(len(y_ev))
        del Xtr_m, Xev_m, proba
    else:
        F_tr, seg_tr, F_ev, seg_ev = tv2.make_windows(
            tls, W, S, hz, axes, bool(spec.get("drop_gravity_level")), n_jobs=n_jobs
        )
        y_tr = np.array([classes.index(segs[s]["coarse"]) for s in seg_tr])
        y_ev = np.array([classes.index(segs[s]["coarse"]) for s in seg_ev])
        g_tr = np.array([tv2._group_of(segs[s]["sample_code"]) for s in seg_tr])
        g_ev = np.array([tv2._group_of(segs[s]["sample_code"]) for s in seg_ev])
        cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=0)
        proba = np.zeros((len(y_ev), len(classes)), dtype=np.float32)
        mp = dict(spec.get("model_params") or {})
        last_m = None
        for _, te in cv.split(np.zeros((len(y_ev), 1)), y_ev, g_ev):
            test_g = set(g_ev[te])
            tr = ~np.isin(g_tr, list(test_g))
            if model_type == "xgb":
                m, mc = tv2.fit_xgb(F_tr[tr], y_tr[tr], len(classes), mp, n_jobs=n_jobs)
                proba[te] = tv2.xgb_proba(m, mc, F_ev[te], len(classes))
                last_m = m
            else:
                m = tv2.fit_rf(F_tr[tr], y_tr[tr], mp, n_jobs=n_jobs)
                proba[te] = tv2.rf_proba(m, F_ev[te], len(classes))
                last_m = m
        sc = _eval_scores(y_ev, proba, classes, focus)
        if model_type == "xgb" and last_m is not None:
            n_nodes, _ = tv2.xgb_nodes_and_features(last_m)
            fl_kb = round((n_nodes * 8.0 + len(classes) * 64) / 1024.0, 1)
            ram_kb = 4.0
        else:
            fl_kb, ram_kb = 0.0, 4.0
        n_ev_win = int(len(y_ev))
        del F_tr, F_ev, proba

    gc.collect()
    return {
        "hz": hz,
        "window_s": win_s,
        "stride_s": stride_s,
        "window_pts": W,
        "stride_pts": S,
        "n_csv": len(tls),
        "n_ev_windows": n_ev_win,
        "flash_kb": fl_kb,
        "ram_kb": ram_kb,
        "sec": round(time.time() - t0, 1),
        **sc,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--n_jobs", type=int, default=16)
    args = ap.parse_args()

    t_all = time.time()
    spec = json.load(open(args.spec, encoding="utf-8"))
    at = spec.get("auto_tune") or {}
    hz_list = [float(x) for x in (at.get("hz_list") or [spec.get("hz", 20.0)])]
    raw_ws = at.get("win_stride_list") or [[round(spec.get("window", 80) / float(spec.get("hz", 20.0)), 2), float(spec.get("stride_s", 0.5))]]
    ws_list = [(float(a), float(b)) for a, b in raw_ws]
    metric = str(at.get("metric") or "focus_f1")
    focus = str(at.get("focus") or "抓挠")
    folds = int(at.get("folds") or 3)
    cnn_epochs = int(at.get("epochs") or 20)
    axes = int(spec.get("axes", 3))
    classes = list(spec["classes"])
    remap = spec["label_remap"]

    print(f"▶ GPU 自动寻优开始 | 模型={spec.get('model')} | {axes}轴 | 指标={metric}({focus}) | 频点={hz_list} | 窗口×步长={ws_list}", flush=True)

    segs = tv2.collect_segments(spec["datasets"], spec["nas_root"], remap, classes, [])
    for i, s in enumerate(segs):
        s["idx"] = i
    by_csv: dict[str, list] = {}
    for s in segs:
        by_csv.setdefault(s["csv"], []).append(s)

    trials: list[dict] = []
    seen: dict[tuple[float, float, float], dict] = {}
    tl_cache_mem: dict[float, dict] = {}

    def _get_tls(h: float) -> dict:
        if h not in tl_cache_mem:
            tl_cache_mem.clear()
            gc.collect()
            tl_cache_mem[h] = _load_tls(by_csv, h, axes, args.workers)
        return tl_cache_mem[h]

    # 阶段 1：固定参考窗口/步长，扫采样率
    ref_w, ref_s = ws_list[0]
    for w0, s0 in ws_list:
        if abs(w0 - 4.0) < 0.1 and abs(s0 - 0.5) < 0.1:
            ref_w, ref_s = w0, s0
            break

    if len(hz_list) > 1:
        print(f"▶ 自动寻优 · 阶段 1/2：固定 {ref_w:g}s/{ref_s:g}s，扫描采样率 {hz_list}", flush=True)
        for h in hz_list:
            r = _run_trial(_get_tls(h), segs, spec, h, ref_w, ref_s, folds, cnn_epochs, focus, args.n_jobs)
            r["stage"] = "hz"
            trials.append(r)
            seen[(h, ref_w, ref_s)] = r
            print(f"  [寻优·频点 {h:g}Hz | {ref_w:g}s/{ref_s:g}s] 抓挠F1={r['focus_f1']:.4f} (P={r['focus_p']:.3f} R={r['focus_r']:.3f}) | MacroF1={r['macro_f1']:.4f} | Flash≈{r['flash_kb']}KB | {r['sec']}s", flush=True)
        best_hz = max(trials, key=lambda x: x.get(metric, 0.0))["hz"]
        print(f"  ★ 阶段 1 胜出采样率：{best_hz:g}Hz", flush=True)
    else:
        best_hz = hz_list[0]

    # 阶段 2：固定最优采样率，扫窗口 × 步长
    if len(ws_list) > 1 or not trials:
        print(f"▶ 自动寻优 · 阶段 2/2：固定 {best_hz:g}Hz，扫描窗口×步长 {ws_list}", flush=True)
        tls_best = _get_tls(best_hz)
        for w0, s0 in ws_list:
            if (best_hz, w0, s0) in seen:
                continue
            r = _run_trial(tls_best, segs, spec, best_hz, w0, s0, folds, cnn_epochs, focus, args.n_jobs)
            r["stage"] = "window"
            trials.append(r)
            seen[(best_hz, w0, s0)] = r
            print(f"  [寻优·窗口 {best_hz:g}Hz | {w0:g}s/{s0:g}s] 抓挠F1={r['focus_f1']:.4f} (P={r['focus_p']:.3f} R={r['focus_r']:.3f}) | MacroF1={r['macro_f1']:.4f} | Flash≈{r['flash_kb']}KB | {r['sec']}s", flush=True)

    trials.sort(key=lambda x: x.get(metric, 0.0), reverse=True)
    best = trials[0]
    report = {
        "enabled": True,
        "model": spec.get("model"),
        "axes": axes,
        "metric": metric,
        "focus": focus,
        "best": best,
        "trials": trials,
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(
        f"▶ GPU 自动寻优完成（{report['elapsed_sec']}s）| 最优组合：{best['hz']:g}Hz · {best['window_s']:g}s/{best['stride_s']:g}s "
        f"(抓挠F1={best['focus_f1']:.4f}, MacroF1={best['macro_f1']:.4f}, Flash≈{best['flash_kb']}KB)\n",
        flush=True,
    )


if __name__ == "__main__":
    main()
