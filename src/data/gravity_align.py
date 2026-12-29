"""
Per-window gravity alignment.

Estimates the gravity vector as the mean of the accelerometer signal over
the window (low-frequency ≈ gravity), then rotates the entire window so
gravity points along +Z. The same rotation is applied to the gyroscope.

This makes features rotation-invariant around the yaw axis (up/down
direction remains fixed), which handles collars mounted at different angles
while preserving the directional information needed to distinguish lying
vs standing vs trotting.
"""

import numpy as np


def gravity_align(window: np.ndarray) -> np.ndarray:
    """
    Args:
        window: (T, C) array where first 3 cols are acc, next 3 are gyr.
                Extra channels beyond 6 are passed through unchanged.
    Returns:
        (T, C) array with acc and gyr rotated so gravity → +Z.
    """
    acc = window[:, :3]
    gyr = window[:, 3:6] if window.shape[1] >= 6 else None

    g_est = acc.mean(axis=0)
    g_norm = np.linalg.norm(g_est)
    if g_norm < 1e-6:
        return window  # no gravity signal, skip

    g_unit = g_est / g_norm
    ref = np.array([0.0, 0.0, 1.0])

    dot = float(np.clip(np.dot(g_unit, ref), -1.0, 1.0))

    if dot > 0.9999:
        return window  # already aligned

    if dot < -0.9999:
        # 180° flip around X axis
        R = np.diag(np.array([1.0, -1.0, -1.0]))
    else:
        axis = np.cross(g_unit, ref)
        axis /= np.linalg.norm(axis)
        angle = np.arccos(dot)
        # Rodrigues' rotation formula
        K = np.array([
            [0.0,      -axis[2],  axis[1]],
            [axis[2],   0.0,     -axis[0]],
            [-axis[1],  axis[0],  0.0    ],
        ])
        R = np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)

    out = window.copy()
    out[:, :3] = (R @ acc.T).T
    if gyr is not None:
        out[:, 3:6] = (R @ gyr.T).T
    return out


def gravity_align_batch(X: np.ndarray) -> np.ndarray:
    """Apply gravity_align to every window in X (N, T, C)."""
    if len(X) == 0:
        return X
    return np.stack([gravity_align(w) for w in X])


def raw_tilt(acc: np.ndarray) -> np.ndarray:
    """
    Per-sample pitch/roll (radians) from RAW, un-rotated accelerometer.

    Must be computed BEFORE gravity_align: that function rotates each
    window so its mean acc vector points to +Z, which forces every
    window's average tilt to ~0 and destroys absolute-posture information
    (lying vs sitting vs standing). This function is meant to be called
    on the original per-window acc slice, with the result concatenated
    as extra channels alongside the (separately) gravity-aligned acc/gyro.

    Args:
        acc: (T, 3) raw accelerometer.
    Returns:
        (T, 2) float32 array of [pitch, roll].
    """
    ax, ay, az = acc[:, 0], acc[:, 1], acc[:, 2]
    pitch = np.arctan2(-ax, np.sqrt(ay ** 2 + az ** 2))
    roll  = np.arctan2(ay, az)
    return np.stack([pitch, roll], axis=1).astype(np.float32)


def append_raw_tilt_batch(X: np.ndarray) -> np.ndarray:
    """X: (N, T, C>=3) raw (pre-alignment) window batch, acc in cols 0:3.
    Returns X with 2 extra trailing channels [pitch, roll] appended."""
    if len(X) == 0:
        n_ch = X.shape[2] if X.ndim == 3 else 6
        return np.empty((0, X.shape[1] if X.ndim == 3 else 0, n_ch + 2), dtype=np.float32)
    tilt = np.stack([raw_tilt(w[:, :3]) for w in X], axis=0)
    return np.concatenate([X, tilt], axis=2).astype(np.float32)


# ── 方向无关通道（channel_mode="inv"）────────────────────────────────────────
# 上面那套（channel_mode="tilt"）只对一半：重力对齐消掉了「哪个轴朝下」，但
#   · 绕重力轴转了多少（扣环在左还是右）没消掉，对齐后的 x/y 跟着佩戴方向变；
#   · pitch/roll 是对齐**前**按原始轴算的，佩戴方向一变整个变，倒着戴时 roll 停在
#     ±180° 附近，Y 轴一抖就在 +π/−π 之间跳，特征上像剧烈运动。
# 用户怎么戴都不限制，所以输入里只留跟佩戴方向无关的量。g = 窗口内加速度均值（重力方向），
# u = g/|g|。下面每一路对设备的任意固定旋转都**严格不变**（u 跟着设备一起转，点积/模长不变）：
#   v     = a·u                  竖直分量（含 1g 重力）
#   h     = |a − v·u|            水平分量的模
#   |a|   = 加速度模
#   [gyro] ωv = ω·u、ωh = |ω − ωv·u|、|ω|
#   θ     = atan2(h, v)          偏离平均重力方向的角度（替代 pitch/roll，不会在 ±π 跳）
#   jerk  = |a_t − a_{t−1}|      第一个样本记 0
# 通道数和排布跟 tilt 一样（3 轴 5 路、6 轴 8 路，前面是「传感器」通道、最后两路是角度类），
# 特征提取（时域全部通道 / 频域前 n_sensor 路）一行不用改；端侧 C 见 algo_tinyml core/tm_imu.c。
CHANNEL_MODES = ("tilt", "inv", "inv_pose", "inv_pose_rhythm9")


def invariant_channels(window: np.ndarray) -> np.ndarray:
    """window: (T, C>=3) 原始 acc(+gyro)。返回 (T, n_sensor+2) float32，见上面。"""
    acc = window[:, :3].astype(np.float64)
    g = acc.mean(axis=0)
    gn = np.linalg.norm(g)
    u = g / gn if gn >= 1e-6 else np.array([0.0, 0.0, 1.0])

    def split(x):
        vert = x @ u
        mag = np.sqrt(np.sum(x * x, axis=1))
        hor = np.sqrt(np.maximum(mag * mag - vert * vert, 0.0))
        return vert, hor, mag

    v, h, m = split(acc)
    cols = [v, h, m]
    if window.shape[1] >= 6:
        cols += list(split(window[:, 3:6].astype(np.float64)))
    theta = np.arctan2(h, v)
    jerk = np.zeros(len(acc))
    if len(acc) > 1:
        jerk[1:] = np.sqrt(np.sum(np.diff(acc, axis=0) ** 2, axis=1))
    cols += [theta, jerk]
    return np.stack(cols, axis=1).astype(np.float32)




def compute_session_pose_channels(
    acc: np.ndarray,
    hz: float = 50.0,
    good_mask: np.ndarray | None = None,
) -> np.ndarray:
    """计算相对整段记录基线重力的 2 路方向无关姿态通道（纯 3 轴加速度计即可算，端侧/服务端通用）：
      ch0: tilt_rel = arccos(clip(u_1s(t) · g_base, -1, 1)) / pi  ∈ [0, 1]（低头倾角，进食≈0.20, 饮水≈0.33, 普通活动≈0.11）
      ch1: tilt_std = 局部 2s 倾角标准差（饮水≈0.008 极稳, 进食≈0.030 稳低头, 走动/嗅闻高抖动）
    对项圈任意 3D 固定佩戴旋转严格不变（u_1s 与 g_base 同步旋转，点积不变）。
    """
    n = len(acc)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)
    a = np.asarray(acc[:, :3], dtype=np.float64)
    if good_mask is not None and len(good_mask) == n and np.any(good_mask):
        valid = a[good_mask]
    else:
        valid = a
    step = max(1, len(valid) // 10000)
    vs = valid[::step]
    vn = np.linalg.norm(vs, axis=1, keepdims=True)
    vu = vs[vn[:, 0] >= 1e-6] / vn[vn[:, 0] >= 1e-6]
    if len(vu) == 0:
        g_base = np.array([0.0, 0.0, 1.0])
    else:
        # 两步球面截尾均值：抗离群值且严格满足 SO(3) 3D 旋转等变性
        g0 = vu.mean(axis=0)
        g0n = float(np.linalg.norm(g0))
        g0 = g0 / g0n if g0n >= 1e-6 else np.array([0.0, 0.0, 1.0])
        dots0 = vu @ g0
        thr = float(np.percentile(dots0, 30))
        inl = vu[dots0 >= thr]
        g1 = inl.mean(axis=0) if len(inl) else g0
        g1n = float(np.linalg.norm(g1))
        g_base = g1 / g1n if g1n >= 1e-6 else g0

    # 1s 滑动平均估计瞬时重力向量（O(N) cumsum）
    w1 = max(1, int(round(hz * 1.0)))
    pad_l = w1 // 2
    pad_r = w1 - 1 - pad_l
    ap = np.pad(a, ((pad_l, pad_r), (0, 0)), mode="edge")
    cs = np.vstack([np.zeros((1, 3), dtype=np.float64), np.cumsum(ap, axis=0)])
    g_1s = (cs[w1:] - cs[:-w1]) / float(w1)
    g_1s_n = np.linalg.norm(g_1s, axis=1, keepdims=True)
    u_1s = g_1s / np.maximum(g_1s_n, 1e-6)
    dots = np.clip(u_1s @ g_base, -1.0, 1.0)
    tilt_rel = np.arccos(dots) / np.pi  # [0, 1]

    # 2s 局部倾角标准差（O(N) cumsum）
    w2 = max(2, int(round(hz * 2.0)))
    p2_l = w2 // 2
    p2_r = w2 - 1 - p2_l
    tp = np.pad(tilt_rel, (p2_l, p2_r), mode="edge")
    cs1 = np.concatenate([[0.0], np.cumsum(tp)])
    cs2 = np.concatenate([[0.0], np.cumsum(tp * tp)])
    m1 = (cs1[w2:] - cs1[:-w2]) / float(w2)
    m2 = (cs2[w2:] - cs2[:-w2]) / float(w2)
    tilt_std = np.sqrt(np.maximum(m2 - m1 * m1, 0.0))

    return np.stack([tilt_rel, tilt_std], axis=1).astype(np.float32)


def map_channels(X: np.ndarray, channel_mode: str = "tilt", use_gravity_align: bool = True, pose_windows: np.ndarray | None = None) -> np.ndarray:
    """原始窗口 (N, T, C) → 模型输入 (N, T, n_sensor+2)。训练、推理、端侧对照都走这一个函数，
    别在调用处自己拼（以前每处各拼一遍，3 轴时有两处取错了列）。"""
    if channel_mode not in CHANNEL_MODES:
        raise ValueError(f"channel_mode 只能是 {CHANNEL_MODES}，收到 {channel_mode!r}")
    if X.ndim != 3:
        return X
    if channel_mode == "inv_pose_rhythm9":
        base7 = map_channels(X, "inv_pose", use_gravity_align, pose_windows=pose_windows)
        if len(X) == 0:
            return np.empty((0, X.shape[1], base7.shape[2] + 2), dtype=np.float32)
        from scipy.signal import butter, lfilter
        bp_b, bp_a = butter(2, [3.0 / 12.5, 8.0 / 12.5], btype="bandpass")
        N, T, _ = base7.shape
        am = base7[:, :, 2]
        ac = am - am.mean(axis=1, keepdims=True)
        bp = lfilter(bp_b, bp_a, ac, axis=1).astype(np.float32)
        env = np.abs(bp)
        pad = np.pad(env, ((0, 0), (2, 2)), mode="edge")
        env_sm = (pad[:, 0:T] + pad[:, 1:T+1] + pad[:, 2:T+2] + pad[:, 3:T+3] + pad[:, 4:T+4]) * 0.2
        bp_z = bp - bp.mean(axis=1, keepdims=True)
        ac_max = np.zeros(N, dtype=np.float32)
        for lag in range(3, 9):
            a = bp_z[:, lag:]; b = bp_z[:, :-lag]
            num = np.sum(a * b, axis=1)
            d_lag = np.sqrt((np.sum(a * a, axis=1) + 1e-6) * (np.sum(b * b, axis=1) + 1e-6))
            ac_max = np.maximum(ac_max, np.clip(num / d_lag, 0.0, 1.0))
        tot_e = np.sum(ac * ac, axis=1) + 1e-6
        bp_ratio = np.clip(np.sum(bp * bp, axis=1) / tot_e, 0.0, 1.0)
        rhythm_score = (ac_max * np.sqrt(bp_ratio))[:, None] * np.ones((1, T), dtype=np.float32)
        out9 = np.empty((N, T, base7.shape[2] + 2), dtype=np.float32)
        out9[:, :, :base7.shape[2]] = base7
        out9[:, :, base7.shape[2]] = env_sm
        out9[:, :, base7.shape[2] + 1] = rhythm_score
        return out9
    if channel_mode == "inv_pose":
        base = map_channels(X, "inv", use_gravity_align)
        if len(X) == 0:
            return np.empty((0, X.shape[1], base.shape[2] + 2), dtype=np.float32)
        if pose_windows is not None and len(pose_windows) == len(X):
            pw = np.asarray(pose_windows, dtype=np.float32)
        else:
            # 兜底：若未传整段姿态窗口，用本批中位重力估计相对倾角
            g_all = X[:, :, :3].reshape(-1, 3)
            g_med = np.median(g_all[::max(1, len(g_all) // 5000)], axis=0)
            gn = float(np.linalg.norm(g_med))
            gb = g_med / gn if gn >= 1e-6 else np.array([0.0, 0.0, 1.0])
            pw = np.zeros((len(X), X.shape[1], 2), dtype=np.float32)
            for i in range(len(X)):
                a = X[i, :, :3].astype(np.float64)
                un = np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-6)
                tr = np.arccos(np.clip((a / un) @ gb, -1.0, 1.0)) / np.pi
                pw[i, :, 0] = tr
                pw[i, :, 1] = float(np.std(tr))
        return np.concatenate([base, pw], axis=2).astype(np.float32)
    if channel_mode == "inv":
        n_out = (6 if X.shape[2] >= 6 else 3) + 2
        if len(X) == 0:
            return np.empty((0, X.shape[1], n_out), dtype=np.float32)
        return np.stack([invariant_channels(w) for w in X]).astype(np.float32)
    tilt = append_raw_tilt_batch(X)[:, :, -2:]   # 原始（未对齐）姿态角，须在重力对齐前算
    if use_gravity_align:
        X = gravity_align_batch(X)
    return np.concatenate([X, tilt], axis=2).astype(np.float32)


def channel_mode_of(meta: dict) -> str:
    """模型 / 预处理 meta 里的 channel_mode；老模型没有这一项，就是 tilt。"""
    m = str((meta or {}).get("channel_mode") or "tilt")
    return m if m in CHANNEL_MODES else "tilt"


# ── 旋转增强 ─────────────────────────────────────────────────────────────────
def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    """均匀分布的 3D 旋转（随机单位四元数）。"""
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _axis_angle(axis: np.ndarray, ang: float) -> np.ndarray:
    k = axis / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)


def rotation_augment(X: np.ndarray, y: np.ndarray, copies: int, seed: int = 0,
                     drift_deg: float = 15.0, y_seq: np.ndarray | None = None):
    """训练集旋转增强：每个原始窗口再出 copies 份，每份
      1. 整体乘一个均匀随机的 3D 旋转（模拟任意佩戴方向）；
      2. 再叠一个窗口内缓慢变化的小旋转（0 → ±drift_deg，模拟项圈在脖子上滑动）。
    acc 和 gyro 用同一个旋转。只给训练集用——验证/测试集保持原样，指标才跟别的版本可比。
    返回 (X_aug, y_aug, y_seq_aug)，原始窗口在前。"""
    if copies <= 0 or len(X) == 0 or X.ndim != 3:
        return X, y, y_seq
    rng = np.random.default_rng(seed)
    n, t, c = X.shape
    outs = [X.astype(np.float32)]
    frac = np.linspace(0.0, 1.0, t)
    for _ in range(copies):
        Xa = np.empty_like(X, dtype=np.float32)
        for i in range(n):
            R0 = _random_rotation(rng)
            axis = rng.normal(size=3)
            amax = np.deg2rad(rng.uniform(-drift_deg, drift_deg))
            w = X[i].astype(np.float64)
            out = np.empty((t, c))
            out[:, 3:] = w[:, 3:] if c > 3 else 0
            for k in range(t):
                R = _axis_angle(axis, amax * frac[k]) @ R0
                out[k, :3] = R @ w[k, :3]
                if c >= 6:
                    out[k, 3:6] = R @ w[k, 3:6]
            Xa[i] = out
        outs.append(Xa)
    X_out = np.concatenate(outs)
    y_out = np.concatenate([y] * (copies + 1))
    ys_out = np.concatenate([y_seq] * (copies + 1)) if y_seq is not None and len(y_seq) else y_seq
    return X_out, y_out, ys_out
