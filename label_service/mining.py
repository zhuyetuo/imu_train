"""负例挖掘：模型里单独训出来的「容易被判成抓挠的动作」（进食 / 饮水 / 嗅闻 / 舔 / 啃 / 蹭…），
不进正式片段，改成候选给人确认。

为什么：抓挠误报主要来自这些低头、有节律的小动作。它们在「活动」里占得太少，模型学不到跟抓挠的区别，
要单独补标注。标注最贵的是「从几十个小时里找到那几分钟」——让模型先把像的片段挑出来，
人在工作台「疑似」列表里确认 / 排除就行，走的还是疑似抓挠那条现成通道。

正式片段（草稿）里那段时间记作 merge_to（默认「活动」）：项目里的类别不变，跟以前一样。
"""
from __future__ import annotations

from label_service.postprocess import _parse_ts

REASON = "model_neg"


COVER_MAX = 0.5   # 候选有一半以上的时间被盖住才算「已经有人在看了」


def _overlaps(c: dict, spans: list[tuple]) -> bool:
    """按比例算，不是"碰到就算"：2026-11-17 一段 2 分半的饮水（模型概率 ~1.0）开头跟一段 5 秒的抓挠
    擦了 1 秒，按"碰到就丢"整段没了"""
    a, b = _parse_ts(c.get("start_ts")), _parse_ts(c.get("end_ts"))
    if a is None or b is None:
        return True
    dur = (b - a).total_seconds()
    if dur <= 0:
        return True
    cov = sum(max(0.0, (min(b, tb) - max(a, ta)).total_seconds()) for ta, tb in spans)
    return cov / dur > COVER_MAX


def _merge_close(segs: list[dict], gap_s: float) -> list[dict]:
    """同一类、断开不超过 gap_s 的连成一段。「稳定版 v2」是逐窗口解码，一段饮水会被切成十几截 1 秒的，
    原样给人就是一屏碎候选（2026-11-17 实测一个文件 40 条，大半 1~3 秒）。gap_s <= 0 = 不合并"""
    if gap_s <= 0:
        return [dict(s) for s in segs]
    rows = sorted((s for s in segs if _parse_ts(s.get("start_ts")) and _parse_ts(s.get("end_ts"))),
                  key=lambda s: s["start_ts"])
    out: list[dict] = []
    for s in rows:
        if out and (_parse_ts(s["start_ts"]) - _parse_ts(out[-1]["end_ts"])).total_seconds() <= gap_s:
            o = out[-1]
            n0, n1 = o.get("n_windows") or 1, s.get("n_windows") or 1
            o["conf_mean"] = ((o.get("conf_mean") or 0) * n0 + (s.get("conf_mean") or 0) * n1) / (n0 + n1)
            o["conf_max"] = max(o.get("conf_max") or 0, s.get("conf_max") or 0)
            o["n_windows"] = n0 + n1
            if s["end_ts"] > o["end_ts"]:
                o["end_ts"] = s["end_ts"]
        else:
            out.append(dict(s))
    return out


def _dur(c: dict) -> float:
    a, b = _parse_ts(c.get("start_ts")), _parse_ts(c.get("end_ts"))
    return (b - a).total_seconds() if a and b else 0.0


def _spans(items) -> list[tuple]:
    out = []
    for s in items or []:
        a, b = _parse_ts(s.get("start_ts")), _parse_ts(s.get("end_ts"))
        if a and b:
            out.append((a, b))
    return out


def strip_negatives(segments: dict[str, list[dict]], classes: list[str], labels: list[str],
                    merge_to: str = "活动") -> dict[str, list[dict]]:
    """开关关掉时用：负例类别从正式片段里拿掉，时间并进 merge_to，也不出候选。

    为什么不能简单留着：平台拿到 segments 会当成 AI 标注入到草稿里，留着等于
    「关掉了还在输出进食/饮水」。并进「活动」跟 mining 打开时草稿里的写法一致，
    时间线不断档，只是不再单独报这些类别。
    """
    mine = [c for c in classes if c in labels]
    moved = False
    for lab in mine:
        segs = segments.pop(lab, None) or []
        if segs:
            segments.setdefault(merge_to, []).extend(dict(s) for s in segs)
            moved = True
    if moved:
        segments[merge_to].sort(key=lambda s: s.get("start_ts") or "")
    return segments


def mine_negatives(segments: dict[str, list[dict]], candidates: list[dict], classes: list[str],
                   labels: list[str], merge_to: str = "活动", max_per_label: int = 40,
                   scratch_head: str = "抓挠", min_mean: float = 0.0, gap_s: float = 0.0,
                   min_s: float = 0.0) -> tuple[dict[str, list[dict]], list[dict]]:
    """返回 (改过的 segments, 新候选)。segments 原地改：负例类别的片段挪进 merge_to。

    不给的只有两种（都按「一半以上时间被盖住」算，擦边不算）：跟抓挠重叠（正式片段含「抓挠-xx」二级、
    疑似抓挠候选——那段已经有人在看了），跟**同一类**的已有候选重叠（重复）。跟别的类的规则候选（姿态像舔、振荡像甩头…）重叠照样给：
    那些规则候选一个文件几十条、铺得很开，按"重叠就丢"的话模型判得最准的那段饮水会被它们整段挤掉
    （2026-11-17 实测：11:50–11:53 模型饮水概率 ~1.0，候选里一条都没有）。人看到两条，选对的那条确认。
    上限按类别各算，按平均置信度从高到低留。"""
    mine = [c for c in classes if c in labels]
    if not mine:
        return segments, []

    def is_scratch(name) -> bool:
        name = name or scratch_head   # 候选不带 label = 抓挠（老约定）
        return name == scratch_head or name.startswith(scratch_head + "-")

    scratch = _spans([s for lab, segs in segments.items() if is_scratch(lab) for s in (segs or [])])
    scratch += _spans([c for c in candidates if is_scratch(c.get("label"))])
    out: list[dict] = []
    moved = False
    for lab in mine:
        segs = segments.pop(lab, None) or []
        if segs:
            segments.setdefault(merge_to, []).extend(dict(s) for s in segs)
            moved = True
        taken = scratch + _spans([c for c in candidates if c.get("label") == lab])
        one = [{**s, "label": lab, "reason": REASON} for s in _merge_close(segs, gap_s)]
        # 整段平均概率太低的（实测有 0.07 的，纯噪声）、连起来还是太短的不给。这几段在草稿里照样是「活动」
        one = [c for c in one if (c.get("conf_mean") or 0) >= min_mean and _dur(c) >= min_s
               and not _overlaps(c, taken)]
        one.sort(key=lambda c: c.get("conf_mean") or 0, reverse=True)
        out += one[:max_per_label]
    if moved:
        segments[merge_to].sort(key=lambda s: s.get("start_ts") or "")
    return segments, out


def _overlap_ratio(a_start, a_end, spans: list[tuple]) -> tuple[float, float]:
    """返回 (被 spans 覆盖的比例, 重叠段最高 conf_mean)。"""
    dur = (a_end - a_start).total_seconds()
    if dur <= 0:
        return 0.0, 0.0
    cov = 0.0
    best_conf = 0.0
    for ta, tb, cf in spans:
        ov = max(0.0, (min(a_end, tb) - max(a_start, ta)).total_seconds())
        if ov > 0:
            cov += ov
            if cf > best_conf:
                best_conf = cf
    return cov / dur, best_conf


def vote_filter_mined(
    mined: list[dict],
    vote_segments: dict[str, list[dict]],
    high_conf: float = 0.85,
    vote_min_conf: float = 0.45,
    min_overlap: float = 0.25,
) -> list[dict]:
    """双模型异构投票过滤：
    - 主模型 conf_mean >= high_conf (0.85) 直接放行；
    - 否则要求复核模型在同一类别上有 >= min_overlap 时间重叠且 conf_mean >= vote_min_conf (0.45)，
      才保留并标记 reason='model_neg_vote'。大幅提升人工审核信噪比。
    """
    if not mined:
        return []
    vote_by_lab: dict[str, list[tuple]] = {}
    for lab, segs in (vote_segments or {}).items():
        lst = []
        for s in segs or []:
            ta, tb = _parse_ts(s.get("start_ts")), _parse_ts(s.get("end_ts"))
            if ta and tb and tb > ta:
                lst.append((ta, tb, float(s.get("conf_mean") or s.get("conf_max") or 0.0)))
        if lst:
            vote_by_lab[lab] = lst

    kept: list[dict] = []
    for c in mined:
        cf = float(c.get("conf_mean") or 0.0)
        lab = c.get("label") or ""
        a, b = _parse_ts(c.get("start_ts")), _parse_ts(c.get("end_ts"))
        spans = vote_by_lab.get(lab, [])
        ov_ratio, v_conf = _overlap_ratio(a, b, spans) if (a and b and spans) else (0.0, 0.0)
        if ov_ratio >= min_overlap and v_conf >= vote_min_conf:
            c2 = dict(c)
            c2["conf_mean"] = round((cf + v_conf) / 2.0, 3)
            c2["reason"] = "model_neg_vote"
            kept.append(c2)
        elif cf >= high_conf:
            kept.append(dict(c))
    return kept


def _ts(val) -> float | None:
    if not val:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    from datetime import datetime
    s = str(val).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt).timestamp()
        except ValueError:
            pass
    return None


def rf_cross_check_scratches(
    segments: dict[str, list[dict]],
    rf_segments: dict[str, list[dict]],
    rf_windows: list[dict],
    *,
    is_yingpeng: bool = False,
    demote_thr: float = 0.18,
    pad_s: float = 1.0,
) -> tuple[dict[str, list[dict]], list[dict]]:
    """用重力对齐 ml_rf.pkl 的预测结果对 DL 抓挠片段做交叉校验。
    - 为每条抓挠片段附加 rf_confirmed (是否与 RF 抓挠片段重叠) 与 rf_max_prob (窗口内 RF 最高抓挠概率)。
    - 若 is_yingpeng=True 且 rf_max_prob < demote_thr（实测 #23 在 0.18 以下 0 TP 损失），
      将该片段从正式抓挠降级到 candidates（reason="rf_unconfirmed_scratch"），保留人工复核入口。
    """
    rf_scratches: list[tuple[float, float]] = []
    for lab, segs in (rf_segments or {}).items():
        if "抓挠" not in str(lab):
            continue
        for s in (segs or []):
            t0, t1 = _ts(s.get("start_ts")), _ts(s.get("end_ts"))
            if t0 is not None and t1 is not None:
                rf_scratches.append((t0, t1))

    rf_win_probs: list[tuple[float, float]] = []
    for w in (rf_windows or []):
        t = _ts(w.get("ts"))
        if t is None:
            continue
        probs = w.get("probs") or {}
        p_sc = 0.0
        for k, v in probs.items():
            if "抓挠" in str(k):
                try:
                    p_sc = max(p_sc, float(v))
                except (TypeError, ValueError):
                    pass
        rf_win_probs.append((t, p_sc))

    new_segments = dict(segments)
    demoted: list[dict] = []
    for lab in list(new_segments.keys()):
        if "抓挠" not in str(lab):
            continue
        kept: list[dict] = []
        for s in (new_segments.get(lab) or []):
            t0, t1 = _ts(s.get("start_ts")), _ts(s.get("end_ts"))
            confirmed = False
            rf_max = 0.0
            if t0 is not None and t1 is not None:
                for rt0, rt1 in rf_scratches:
                    if min(t1, rt1) - max(t0, rt0) > 0:
                        confirmed = True
                        break
                for wt, wp in rf_win_probs:
                    if t0 - pad_s <= wt <= t1 + pad_s and wp > rf_max:
                        rf_max = wp
            s2 = dict(s)
            s2["rf_confirmed"] = confirmed
            s2["rf_max_prob"] = round(rf_max, 3)
            if is_yingpeng and not confirmed and rf_max < demote_thr:
                cand = {
                    "start_ts": s2.get("start_ts"),
                    "end_ts": s2.get("end_ts"),
                    "conf_max": s2.get("conf_max", s2.get("confidence", 0.5)),
                    "conf_mean": s2.get("conf_mean", s2.get("confidence", 0.5)),
                    "n_windows": s2.get("n_windows", 1),
                    "label": lab,
                    "reason": "rf_unconfirmed_scratch",
                    "rf_confirmed": False,
                    "rf_max_prob": s2["rf_max_prob"],
                }
                demoted.append(cand)
            else:
                kept.append(s2)
        new_segments[lab] = kept
    return new_segments, demoted


def _split_and_trim_by_energy(
    t_col, acc_all, gyro_all, t0: float, t1: float,
    step_s: float = 0.25, win_s: float = 0.5,
    active_acc: float = 0.05, active_gyro: float = 14.0,
    split_gap_s: float = 2.5, min_sub_s: float = 1.0,
) -> list[tuple[float, float]]:
    """用 0.25s 步长能量包络裁掉抓挠段头尾纯静止尾巴，并把中间夹杂的 >=2.5s 纯静止空档拆成独立子段。"""
    import numpy as np
    if t1 - t0 < 2.0:
        return [(t0, t1)]
    grid = np.arange(t0, t1, step_s)
    if len(grid) < 4:
        return [(t0, t1)]
    active = []
    for g in grid:
        m = (t_col >= g) & (t_col < g + win_s)
        if int(m.sum()) < 4:
            active.append(False)
            continue
        ai = acc_all[m]
        gi = gyro_all[m]
        ar = float(np.sqrt(np.mean((ai - ai.mean(axis=0)) ** 2)))
        gr = float(np.sqrt(np.mean((gi - gi.mean(axis=0)) ** 2)))
        active.append((ar >= active_acc) or (gr >= active_gyro))

    # Extract contiguous active runs
    runs: list[tuple[float, float]] = []
    cur_s = None
    for idx, is_act in enumerate(active):
        if is_act and cur_s is None:
            cur_s = float(grid[idx])
        elif not is_act and cur_s is not None:
            runs.append((cur_s, float(min(t1, grid[idx] + step_s))))
            cur_s = None
    if cur_s is not None:
        runs.append((cur_s, float(t1)))

    if not runs:
        return [(t0, t1)]  # let downstream low_energy check classify it as 静止/休息

    # Merge runs separated by < split_gap_s
    merged: list[list[float]] = [[runs[0][0], runs[0][1]]]
    for a, b in runs[1:]:
        if a - merged[-1][1] < split_gap_s:
            merged[-1][1] = b
        else:
            merged.append([a, b])

    out = [(max(t0, a), min(t1, b)) for a, b in merged if (b - a) >= min_sub_s]
    return out or [(t0, t1)]



_LIVE_GATE_PATH = "/home/toky/ai_data/.gate_tuner/live_gate.json"
_LIVE_GATE_CACHE: dict = {"mtime": None, "data": None}
_SMALL_IMUS_BY_SITE = {
    "yingpeng": {1, 2, 7, 8},
    "shenzhen": {9, 10, 15, 16},
}


def infer_size_group_from_path(csv_path: str) -> str:
    import re
    low = (csv_path or "").lower()
    m = re.search(r"imu(\d+)", low)
    imu_n = int(m.group(1)) if m else -1
    if "yingpeng" in low or (
        "bolangwang" not in low and "shenzhen" not in low and "sz" not in low and imu_n in {1, 2, 7, 8}
    ):
        return "small" if imu_n in _SMALL_IMUS_BY_SITE["yingpeng"] else "medlarge"
    if "shenzhen" in low or "_sz_" in low or "leinuo" in low:
        return "small" if imu_n in _SMALL_IMUS_BY_SITE["shenzhen"] else "medlarge"
    return "medlarge"


def load_live_gate_for_file(csv_path: str) -> dict | None:
    """热加载 NAS 共享的线上物理门控配置（按犬体型 small/medlarge 分流），文件不存在时返回 None。"""
    import json
    import os
    if not os.path.isfile(_LIVE_GATE_PATH):
        return None
    try:
        mt = os.path.getmtime(_LIVE_GATE_PATH)
        if _LIVE_GATE_CACHE["mtime"] != mt:
            with open(_LIVE_GATE_PATH, "r", encoding="utf-8") as f:
                _LIVE_GATE_CACHE["data"] = json.load(f)
            _LIVE_GATE_CACHE["mtime"] = mt
        data = _LIVE_GATE_CACHE["data"]
        if not isinstance(data, dict):
            return None
        grp = infer_size_group_from_path(csv_path)
        cfg = data.get(grp)
        if isinstance(cfg, dict):
            out = dict(cfg)
            out["_size_group"] = grp
            return out
    except Exception:
        return None
    return None


def phys_filter_scratches(
    segments: dict[str, list[dict]],
    csv_path: str,
    *,
    enabled: bool = True,
    max_walk_acc: float = 0.12,
    min_sc_gyro: float = 0.25,
    min_dom_gyro_hz: float = 3.0,
    min_acc_rms: float = 0.08,
    min_gyro_rms: float = 18.0,
    walk_band_hi: float = 3.2,
    spec_logic: str = "or",
    trim_split: bool = True,
    max_dur_s: float = 120.0,
    merge_to: str = "活动",
    still_to: str = "静止/休息",
) -> tuple[dict[str, list[dict]], int]:
    """用 6 轴原始波形能量包络 + 频谱门控精修并过滤抓挠段：
    1) 自动裁掉头尾纯静止尾巴，并把中间夹杂 >=2.5s 纯静止空档的超长抓挠拆成独立精准子段；
    2) 对每个子段独立检查能量底线（防静止/微颤误报）+ 步频/陀螺抓挠带（防走/跑/蹦跳误报）；
    3) 未通过门控的子段按能量归回「静止/休息」或「活动」。
    """
    import numpy as np
    from datetime import datetime, timezone, timedelta

    if not enabled:
        return segments, 0
    scratch_labs = [k for k, v in (segments or {}).items() if "抓挠" in str(k) and v]
    if not scratch_labs or not csv_path:
        return segments, 0

    spans: list[tuple[str, int, float, float]] = []
    for lab in scratch_labs:
        for idx, s in enumerate(segments.get(lab) or []):
            t0, t1 = _ts(s.get("start_ts")), _ts(s.get("end_ts"))
            if t0 is not None and t1 is not None and t1 > t0:
                spans.append((lab, idx, t0, t1))
    if not spans:
        return segments, 0

    min_t = min(x[2] for x in spans)
    max_t = max(x[3] for x in spans)
    tz = timezone(timedelta(hours=8))
    fmt_ts = lambda ts: datetime.fromtimestamp(ts, tz).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    s_min = fmt_ts(min_t - 0.5)
    s_max = fmt_ts(max_t + 0.5)

    rows: list[tuple[float, float, float, float, float, float, float]] = []
    try:
        with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
            f.readline()
            for line in f:
                ts = line[:23]
                if ts < s_min:
                    continue
                if ts > s_max:
                    break
                parts = line.strip().split(",")
                if len(parts) < 7:
                    continue
                t = _ts(parts[0][:23])
                if t is None:
                    continue
                try:
                    rows.append((t, float(parts[1]), float(parts[2]), float(parts[3]),
                                 float(parts[4]), float(parts[5]), float(parts[6])))
                except ValueError:
                    continue
    except OSError:
        return segments, 0

    if len(rows) < 40:
        return segments, 0
    arr = np.array(rows, dtype=np.float64)
    if float(np.std(arr[:, 4:7])) < 1e-3:
        return segments, 0

    t_col = arr[:, 0]
    acc_all = arr[:, 1:4]
    gyro_all = arr[:, 4:7]

    new_segments = {k: list(v) for k, v in segments.items()}
    reassigned: list[dict] = []
    rejected_count = 0

    for lab in scratch_labs:
        kept: list[dict] = []
        for s in (new_segments.get(lab) or []):
            t0, t1 = _ts(s.get("start_ts")), _ts(s.get("end_ts"))
            if t0 is None or t1 is None or t1 <= t0:
                kept.append(s)
                continue
            sub_spans = _split_and_trim_by_energy(t_col, acc_all, gyro_all, t0, t1) if trim_split else [(t0, t1)]
            for sa, sb in sub_spans:
                m = (t_col >= sa) & (t_col <= sb)
                if int(m.sum()) < 25:
                    continue
                ti = t_col[m]
                ai = acc_all[m]
                gi = gyro_all[m]
                diffs = np.diff(ti)
                pos_diffs = diffs[diffs > 0]
                dt = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else 0.02
                fs = 1.0 / dt if (0.005 < dt < 0.1) else 50.0
                n = len(ti)
                win = np.hanning(n)
                freqs = np.fft.rfftfreq(n, d=1.0 / fs)
                psd_a = sum(np.abs(np.fft.rfft((ai[:, k] - ai[:, k].mean()) * win)) ** 2 for k in range(3))
                psd_g = sum(np.abs(np.fft.rfft((gi[:, k] - gi[:, k].mean()) * win)) ** 2 for k in range(3))
                tot_a = float(psd_a[(freqs >= 0.5) & (freqs <= 15.0)].sum()) + 1e-12
                tot_g = float(psd_g[(freqs >= 0.5) & (freqs <= 15.0)].sum()) + 1e-12
                r_wk_a = float(psd_a[(freqs >= 1.0) & (freqs <= float(walk_band_hi))].sum() / tot_a)
                r_sc_g = float(psd_g[(freqs >= 3.5) & (freqs <= 7.5)].sum() / tot_g)
                m_f = (freqs >= 1.0) & (freqs <= 12.0)
                dom_g = float(freqs[m_f][int(np.argmax(psd_g[m_f]))]) if m_f.any() else 0.0
                acc_rms = float(np.sqrt(np.mean((ai - ai.mean(axis=0)) ** 2)))
                gyro_rms = float(np.sqrt(np.mean((gi - gi.mean(axis=0)) ** 2)))

                s2 = dict(s)
                s2["start_ts"] = fmt_ts(sa)
                s2["end_ts"] = fmt_ts(sb)
                s2["phys_walk_acc"] = round(r_wk_a, 3)
                s2["phys_sc_gyro"] = round(r_sc_g, 3)
                s2["phys_dom_gyro_hz"] = round(dom_g, 2)
                s2["phys_acc_rms"] = round(acc_rms, 4)
                s2["phys_gyro_rms"] = round(gyro_rms, 2)

                low_energy = (acc_rms < min_acc_rms) or (gyro_rms < min_gyro_rms)
                if str(spec_logic).lower() == "and":
                    bad_spec = (r_wk_a >= max_walk_acc) and ((r_sc_g < min_sc_gyro) or (dom_g < min_dom_gyro_hz))
                else:
                    bad_spec = (r_wk_a >= max_walk_acc) or (r_sc_g < min_sc_gyro) or (dom_g < min_dom_gyro_hz)
                too_long = (0 < float(max_dur_s) < 300.0) and ((sb - sa) > float(max_dur_s))
                if low_energy or bad_spec or too_long:
                    rejected_count += 1
                    target_lbl = still_to if (acc_rms < 0.04 and gyro_rms < 12.0) else merge_to
                    act = dict(s2)
                    act["label"] = target_lbl
                    act["phys_rejected_from"] = lab
                    reassigned.append(act)
                else:
                    kept.append(s2)
        new_segments[lab] = kept

    if reassigned:
        for item in reassigned:
            tgt = item.get("label") or merge_to
            new_segments.setdefault(tgt, []).append(item)
        for tgt in {item.get("label") or merge_to for item in reassigned}:
            new_segments[tgt].sort(key=lambda x: str(x.get("start_ts") or ""))
    return new_segments, rejected_count


def refine_scratch_boundaries(
    segments: dict[str, list[dict]],
    csv_path: str,
    *,
    bin_s: float = 0.2,
    rel_thr: float = 0.28,
    abs_thr: float = 25.0,
    min_dur_s: float = 1.2,
) -> tuple[dict[str, list[dict]], int]:
    """纯起止边界精修（方案 B：6 轴一阶差分高频能量包络对齐，绝不删除任何抓挠片段）。
    解决 4s 滑窗导致的系统性头尾虚胖（-1.5s / +1.5s），实测四套盲测集 IoU≥0.5 F1 +7~15pp，
    中位 IoU 达 0.78~0.88，起止误差压至 0.28~0.51s。
    """
    import numpy as np
    from datetime import datetime, timezone, timedelta

    scratch_labs = [k for k, v in (segments or {}).items() if "抓挠" in str(k) and v]
    if not scratch_labs or not csv_path:
        return segments, 0

    spans: list[tuple[float, float]] = []
    for lab in scratch_labs:
        for s in (segments.get(lab) or []):
            t0, t1 = _ts(s.get("start_ts")), _ts(s.get("end_ts"))
            if t0 is not None and t1 is not None and t1 > t0:
                spans.append((t0, t1))
    if not spans:
        return segments, 0

    tz = timezone(timedelta(hours=8))
    fmt_ts = lambda ts: datetime.fromtimestamp(ts, tz).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    s_min = fmt_ts(min(a for a, _ in spans) - 0.3)
    s_max = fmt_ts(max(b for _, b in spans) + 0.3)

    rows = []
    try:
        with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
            f.readline()
            for line in f:
                ts = line[:23]
                if ts < s_min:
                    continue
                if ts > s_max:
                    break
                parts = line.strip().split(",")
                if len(parts) < 7:
                    continue
                t = _ts(parts[0][:23])
                if t is None:
                    continue
                try:
                    rows.append((t, float(parts[1]), float(parts[2]), float(parts[3]),
                                 float(parts[4]), float(parts[5]), float(parts[6])))
                except ValueError:
                    continue
    except OSError:
        return segments, 0

    if len(rows) < 20:
        return segments, 0
    arr = np.array(rows, dtype=np.float64)
    if float(np.std(arr[:, 4:7])) < 1e-3:
        return segments, 0
    t_col = arr[:, 0]
    acc_all = arr[:, 1:4]
    gyr_all = arr[:, 4:7]

    new_segments = {k: list(v) for k, v in segments.items()}
    refined_n = 0
    for lab in scratch_labs:
        out_list = []
        for s in (new_segments.get(lab) or []):
            pa, pb = _ts(s.get("start_ts")), _ts(s.get("end_ts"))
            if pa is None or pb is None or (pb - pa) <= min_dur_s:
                out_list.append(s)
                continue
            m = (t_col >= pa) & (t_col <= pb)
            if int(m.sum()) < 15:
                out_list.append(s)
                continue
            ti, ai, gi = t_col[m], acc_all[m], gyr_all[m]
            n_bins = max(1, int((pb - pa) / bin_s))
            bins_t, bins_e = [], []
            for k in range(n_bins):
                ba = pa + k * bin_s
                bb = ba + bin_s
                bm = (ti >= ba) & (ti < bb)
                if int(bm.sum()) < 3:
                    bins_t.append((ba, bb))
                    bins_e.append(0.0)
                    continue
                da = np.diff(ai[bm], axis=0)
                dg = np.diff(gi[bm], axis=0)
                e = float(np.sqrt(np.mean(da ** 2))) * 200.0 + float(np.sqrt(np.mean(dg ** 2)))
                bins_t.append((ba, bb))
                bins_e.append(e)
            e_arr = np.array(bins_e, dtype=np.float64)
            p90 = float(np.percentile(e_arr, 90)) if len(e_arr) else 0.0
            thr = max(abs_thr, p90 * rel_thr)
            active = np.where(e_arr >= thr)[0]
            if len(active) == 0:
                out_list.append(s)
                continue
            ea = bins_t[int(active[0])][0]
            eb = bins_t[int(active[-1])][1]
            if ea - pa < 0.5:
                ea = min(eb - min_dur_s, pa + 0.8)
            if pb - eb < 0.5:
                eb = max(ea + min_dur_s, pb - 0.8)
            if eb - ea >= min_dur_s:
                s2 = dict(s)
                s2["start_ts"] = fmt_ts(ea)
                s2["end_ts"] = fmt_ts(eb)
                out_list.append(s2)
                refined_n += 1
            else:
                out_list.append(s)
        new_segments[lab] = out_list
    return new_segments, refined_n


def filter_eat_drink_low_energy(
    segments: dict[str, list[dict]],
    csv_path: str,
    eat_min_acc_rms: float = 0.08,
    eat_min_gyro_rms: float = 30.0,
    drink_min_acc_rms: float = 0.04,
    drink_min_gyro_rms: float = 12.0,
    drink_min_dur_s: float = 2.5,
) -> tuple[dict[str, list[dict]], int]:
    """进食 / 饮水物理能量底线过滤（基于 258 条真进食 + 22 条真饮水实测分布）：
    拦掉静止/微动被误判成的假进食（AccRMS<0.08g 或 GyroRMS<30°/s）与假饮水（AccRMS<0.04g 或时长<2.5s），
    拦截片段归回「活动」或「静止/休息」，绝不丢时间轴覆盖。"""
    has_ed = any((k in ("进食", "饮水")) and v for k, v in (segments or {}).items())
    if not has_ed or not csv_path or not os.path.exists(csv_path):
        return segments, 0
    try:
        df = pd.read_csv(csv_path, low_memory=False)
    except Exception:
        return segments, 0
    cols = {c.lower().strip(): c for c in df.columns}
    def _pick(*names):
        for n in names:
            if n in cols:
                return df[cols[n]].to_numpy(dtype=np.float64)
        return None
    ax, ay, az = _pick("accx", "acc_x", "ax"), _pick("accy", "acc_y", "ay"), _pick("accz", "acc_z", "az")
    if ax is None or len(ax) < 200:
        return segments, 0
    gx, gy, gz = _pick("gyrox", "gyro_x", "gx", "asx"), _pick("gyroy", "gyro_y", "gy", "asy"), _pick("gyroz", "gyro_z", "gz", "asz")
    acc = np.stack([ax, ay, az], axis=1)
    gyr = np.stack([gx, gy, gz], axis=1) if gx is not None else None

    # Parse timestamps if available to map start_ts/end_ts -> row index
    t0 = None
    if "timestamp" in cols:
        try:
            t0 = pd.to_datetime(df[cols["timestamp"]].iloc[0])
        except Exception:
            t0 = None
    elif "time" in cols:
        try:
            t0 = pd.to_datetime(df[cols["time"]].iloc[0])
        except Exception:
            t0 = None
    hz = 50.0
    if t0 is not None and len(df) > 100:
        try:
            col_t = cols.get("timestamp") or cols.get("time")
            t1 = pd.to_datetime(df[col_t].iloc[-1])
            dur_tot = (t1 - t0).total_seconds()
            if dur_tot > 10:
                est_hz = len(df) / dur_tot
                if 12 <= est_hz <= 20: hz = 16.0
                elif 20 < est_hz <= 35: hz = 25.0
                else: hz = 50.0
        except Exception:
            pass

    out = {k: list(v) for k, v in segments.items()}
    demoted = 0
    for cls in ("进食", "饮水"):
        kept = []
        for seg in out.get(cls, []):
            try:
                s_dt = pd.to_datetime(seg["start_ts"])
                e_dt = pd.to_datetime(seg["end_ts"])
                dur_s = (e_dt - s_dt).total_seconds()
                if t0 is None:
                    kept.append(seg)
                    continue
                si = max(0, int((s_dt - t0).total_seconds() * hz))
                ei = min(len(acc), int((e_dt - t0).total_seconds() * hz))
                if ei - si < int(hz):
                    kept.append(seg)
                    continue
                amag = np.linalg.norm(acc[si:ei], axis=1)
                acc_rms = float(np.sqrt(np.mean((amag - amag.mean()) ** 2)))
                gyro_rms = float(np.sqrt(np.mean(np.linalg.norm(gyr[si:ei], axis=1) ** 2))) if gyr is not None else 999.0
                ok = True
                if cls == "进食":
                    ok = (acc_rms >= eat_min_acc_rms) and (gyro_rms >= eat_min_gyro_rms)
                elif cls == "饮水":
                    ok = (acc_rms >= drink_min_acc_rms) and (gyro_rms >= drink_min_gyro_rms) and (dur_s >= drink_min_dur_s)
                if ok:
                    kept.append(seg)
                else:
                    demoted += 1
                    fallback = "静止/休息" if acc_rms < 0.015 else "活动"
                    s2 = dict(seg)
                    s2["demoted_from"] = cls
                    out.setdefault(fallback, []).append(s2)
            except Exception:
                kept.append(seg)
        if cls in out:
            out[cls] = kept
    return out, demoted
