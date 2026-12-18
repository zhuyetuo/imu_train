# GR5515 全 int8 端侧行为识别 SDK（Tiny-MSTCN 家族）

## 1. 文件清单
- `tiny_mstcn_int8.h` / `tiny_mstcn_int8.c`：零依赖纯 C 全 8-bit 定点推理引擎（编译代码体积仅 **3.3 KB**，无 `malloc`，静态工作区 `mstcn_arena_t` 仅 **6.2 KB RAM**）
- **`weights_tiny_mstcn_s_4cls.h`（🏆 量产新冠军 · 默认 scale=0.35）**：`Tiny-MSTCN-s-4cls` 4 类抓挠专精全 int8 权重（**12.6 KB Flash**，含引擎共 **15.9 KB**，~14 ms，FP32 一致率 **98.0%**，C 误差 `0.0000005`）— 盲测 `IoU≥0.3 F1 77.0%`（FP 仅 35），全面反超现网 `v11_micro_kd61_b045`（75.0%）！
- **`weights_tiny_mstcn_s_4cls_s050.h`（🏆 最佳起止档 · scale=0.50）**：同结构平衡起止权重（**12.6 KB Flash**，C 误差 `0.0000002`）— 盲测 `IoU≥0.3 F1 76.4% / IoU≥0.5 F1 69.2%`，起止误差仅 `0.38s / 0.34s`。
- `weights_tiny_mstcn_n.h`：`Tiny-MSTCN-n` 全 int8 权重（**8.2 KB Flash**，~8 ms）— 推荐作常驻哨兵
- `weights_tiny_mstcn_s.h`：`Tiny-MSTCN-s` 全 int8 权重（**13.1 KB Flash**，~14 ms）— 推荐作极简单模
- `weights_tiny_mstcn_l.h`：`Tiny-MSTCN-l` 全 int8 权重（**67.9 KB Flash**，~88 ms）— 顶配复核（盲测 `F1 73.2% / IoU≥0.5 68.0%`）
- `test_main.c`：自测程序（已用 `gcc -O2 -Wall -Wextra` 实测通过，C 与 Python 定点仿真误差 `0.000001`）

## 2. 硬件资源实测汇总（GR5515 Cortex-M4F @ 64MHz，上限：250KB Flash / 50KB RAM / 200ms）
| 部署方案 | 总 Flash (含代码+bias) | 静态 RAM (`arena`) | 单次推理峰值 | 配合静止门限日均 AI 功耗 | 盲测抓挠 F1 |
|---|---:|---:|---:|---:|---:|
| 🏆 **单模 `Tiny-MSTCN-s-4cls` (量产首选)** | **15.9 KB** (6.4%) | **6.2 KB** (12.4%) | **~14 ms** | **~0.81 mAh/天** | **77.0% / 69.2%** |
| 单模 `Tiny-MSTCN-s` (9类) | **16.4 KB** (6.6%) | **6.2 KB** (12.4%) | **~14 ms** | **~0.81 mAh/天** | 71.6% |
| 两级级联 `n + l` ⭐ | **79.4 KB** (31.8%) | **6.2 KB** (12.4%) | **~88 ms** | **~0.72 mAh/天** | **73.2% / 68.0%** |

## 3. 输入特征（2.0s @ 25Hz，`float[50 * 7]`）
每 0.5s 滑窗取最近 50 帧 3 轴加速度 `(ax, ay, az)`（单位 `g`），按以下顺序生成 7 通道 `inv_pose` 旋转无关特征：
0. `a_vert`：沿窗内局部重力方向的投影加速度
1. `a_horiz`：垂直于局部重力的水平分量模长
2. `a_mag`：三轴合加速度模长 `sqrt(ax^2+ay^2+az^2)`
3. `a_horiz / max(a_mag, 1e-6)`：水平能量占比
4. `jerk`：相邻帧差分 `sqrt((a_vert[t]-a_vert[t-1])^2 + (a_horiz[t]-a_horiz[t-1])^2)`（首帧为 0）
5. `tilt_rel`：当前瞬时重力方向与近 10 分钟基线重力方向的夹角 `/ π`（`[0, 1]`）
6. `tilt_std`：窗内 `tilt_rel` 的标准差

## 4. 类别顺序（9 类，已内置最优先验校准）
`0:未佩戴, 1:静止/休息, 2:活动, 3:抓挠, 4:甩头/抖身, 5:进食, 6:饮水, 7:舔, 8:啃`

## 5. 推荐调度链路
1. **静止门限**：`acc_std < 0.015g` 直接判 `静止/休息`，跳过 AI（省掉 65% 电量）；
2. **两级级联**：先跑 `TINY_MSTCN_N_MODEL`（8 ms），仅当 `probs[3] >= 0.25` 时再调用 `TINY_MSTCN_L_MODEL`（88 ms）复核；
3. **BLE 批量上报**：仅在行为事件结束时写入 16 字节事件记录，凑满 10~15 条或每 10 分钟打包发 1 次（约 200B），蓝牙日耗电 `< 0.05 mAh/天`。

## 6. 板端 4 状态流式 Viterbi 后处理（`mstcn_postproc_step`）
- 仅占 **`sizeof(mstcn_postproc_t)` ≈ 60 字节 RAM**，零堆内存分配，防 30 天长跑浮点漂移；
- 推荐量产唯一组合：**`weights_tiny_mstcn_s_4cls_s050.h`**（12.6 KB 权重，盲测 `IoU≥0.3 F1 76.4% / IoU≥0.5 F1 69.2% / 起止误差 0.38s`）+ `mstcn_postproc_step()`；
- 每次推理得到 `probs[4]` 后喂给 `mstcn_postproc_step(&pp, ts_ms, probs, &ev)`，当返回 `1` 时直接将 16 字节 `mstcn_event_t` 写入 BLE 批量上报队列。
