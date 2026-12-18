"""
label_service 的配置——全部走环境变量，跟 run_review_bins_all_days.sh 用的
那套变量名尽量对齐，命令行怎么配、服务就怎么配，两边一致：

  LABEL_MODEL       模型路径，支持通配符（跟 run_review_bins_all_days.sh 的 MODEL 一样），
                    默认是当前在用的 drop_window rf 模型，换模型改这里或者传环境变量
  DEVICE_HZ         样本 CSV 的采样率（默认 50）
  RESAMPLE_METHOD   降采样算法 poly / training_match（默认 training_match）
  TARGET_LABELS     逗号分隔。**留空（默认）= 跟着当前模型自己的类别走**，
                    换了模型不用改这里。写死一串的话，模型输出「抓挠-头颈耳」
                    这种新类别时一个片段都不会出来
  NAS_ROOT          NAS 根目录，/infer 里的 path 是相对它的相对路径（默认 /home/toky/ai_data）
  LABEL_SERVICE_PORT  监听端口（默认 8383）
  LABEL_JOBS_DIR    训练任务状态/日志落盘目录（默认 label_service/jobs，gitignore）
  LABEL_LOG_DIR     日志目录（默认 label_service/logs，按天切、留 14 天，见 logging_setup.py）
  MATERIAL_ROOT     算法任务素材库 NAS 挂载点（默认 /home/toky/alg_material），牙齿照片在它的
                    口腔验证/ 子目录下；/tooth/detect 里的 path 可以相对它，也可以相对 NAS_ROOT
  TOOTH_WEIGHTS     牙齿 YOLO 权重（默认 tooth_health/data/runs/tooth_detect/weights/best.pt，不在仓库里）
  TOOTH_CONF / TOOTH_IMGSZ  检测阈值 0.5 / 输入尺寸 960，跟 tooth_health/code/web_app.py 默认一致
  EDGE_SERVICE_URL  端侧服务地址（默认 http://127.0.0.1:8900；compose 里是 http://edge-service:8900）
  ALGO_TINYML_DIR   algo_tinyml 仓库路径（默认 ~/algo_tinyml），「导出到端侧」要用它的导出脚本
  LABEL_INFER_WORKERS  推理进程数（默认 CPU 核数-2，跟 run_review_bins_all_days.sh 的 WORKERS=-1 一个意思）
"""

import glob
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


MODEL_GLOB       = _env("LABEL_MODEL", "results/processed_2026_8_11-2026_8_27_raw_missing_drop_window/16hz_remap_custom_3class/rf/*.pkl")
# 额外挂几个模型给平台做对比，`标签=路径` 逗号分隔，路径支持通配符。
# 不配 = 只有 LABEL_MODEL 那一个，跟以前完全一样。见 registry.py。
#   LABEL_MODELS='acc3=results_acc3/*_acc3/16hz_remap_custom_3class/rf/ml_rf.pkl'
# 找不到文件的条目**跳过不报错**（实验模型在别的机器上可能没训），
# 但启动日志里会吵一句——线上标注不能因为一个实验模型没训就起不来。
EXTRA_MODELS     = _env("LABEL_MODELS", "")
DEVICE_HZ        = int(_env("DEVICE_HZ", "50"))
RESAMPLE_METHOD  = _env("RESAMPLE_METHOD", "training_match")
# 空列表 = 跟着模型的 classes 走（见 pool.py）。**不再写死**：写死的那串里
# 「甩身体」当前模型根本不会输出（等于白列），而模型真能输出的新类别
# （抓挠-头颈耳这种拆了二级的）反倒不在里面，一个片段都出不来
TARGET_LABELS    = [t.strip() for t in _env("TARGET_LABELS", "").split(",") if t.strip()]
NAS_ROOT         = _env("NAS_ROOT", "/home/toky/ai_data")
PORT             = int(_env("LABEL_SERVICE_PORT", "8383"))
JOBS_DIR         = _env("LABEL_JOBS_DIR", os.path.join(REPO_ROOT, "label_service", "jobs"))
LOG_DIR          = _env("LABEL_LOG_DIR", os.path.join(REPO_ROOT, "label_service", "logs"))
MATERIAL_ROOT    = _env("MATERIAL_ROOT", "/home/toky/alg_material")
TOOTH_WEIGHTS    = _env("TOOTH_WEIGHTS", os.path.join(REPO_ROOT, "tooth_health", "data", "runs", "tooth_detect", "weights", "best.pt"))
TOOTH_CONF       = float(_env("TOOTH_CONF", "0.5"))
TOOTH_IMGSZ      = int(_env("TOOTH_IMGSZ", "960"))
# 端侧那套（algo_tinyml 仓库）在哪。训练记录「导出到端侧」调它的 service/export_train.py
ALGO_TINYML_DIR  = os.path.expanduser(_env("ALGO_TINYML_DIR", "~/algo_tinyml"))
# 端侧服务（docker-compose 里的 edge-service）。导出到端侧之后让它重新加载
EDGE_SERVICE_URL = _env("EDGE_SERVICE_URL", "http://127.0.0.1:8900").rstrip("/")
INFER_WORKERS    = int(_env("LABEL_INFER_WORKERS", "0")) or max(1, (os.cpu_count() or 2) - 2)
# 给交互式推理（工作台点「AI预标注」）留几个槽位，批量预标注最多占 INFER_WORKERS - 这个数，
# 免得标注员点一下要排在几十个批量文件后面
INFER_RESERVE    = int(_env("LABEL_INFER_RESERVE", "2"))
# 额外模型（训练出来的各版、对比用的）的进程池：每个池按 INFER_WORKERS 起一排进程、各自加载一份模型，
# 以前用过一次就一直挂着，版本用得多了几十个池、上千个进程、二十几 GB 内存（2026-11-12 线上 7622 个线程 / 22GB）。
# 现在：同时最多留 MAX_LOADED_MODELS 个额外模型的池（最久没用的先关）；空闲超过 MODEL_IDLE_S 秒的也关掉。
# 关掉的下次用到会自动重新加载（多等几秒）。默认模型的池不受影响
MAX_LOADED_MODELS = int(_env("LABEL_MAX_LOADED_MODELS", "2"))
MODEL_IDLE_S      = float(_env("LABEL_MODEL_IDLE_S", "300"))
# 训练给机器上别的服务（标注平台的 api / 数据库 / 这里的推理接口）留几个核。
# 以前 RF 是 n_jobs=-1，训练一跑把核全占满，平台接口 15 秒超时、页面像挂了一样
TRAIN_RESERVE_CPUS = int(_env("TRAIN_RESERVE_CPUS", "2"))
# 训练进程的 nice 值（0~19，越大越让着别人）。CPU 空着时照样跑满，有人要用时先让
TRAIN_NICE         = int(_env("TRAIN_NICE", "15"))

# 稳定版后处理参数（见 postprocess.py）。调试版 = 模型逐窗口原始输出，不受这些影响
STABLE_EVENT_LABELS      = [t.strip() for t in _env("STABLE_EVENT_LABELS", "抓挠,甩身体").split(",") if t.strip()]
STABLE_SMOOTH_WINDOWS    = int(_env("STABLE_SMOOTH_WINDOWS", "7"))
STABLE_MIN_STATE_S       = float(_env("STABLE_MIN_STATE_S", "10"))
STABLE_EVENT_ENTER       = float(_env("STABLE_EVENT_ENTER", "0.5"))    # 滞回：进入事件的概率
STABLE_EVENT_STAY        = float(_env("STABLE_EVENT_STAY", "0.25"))    # 滞回：维持在同一段的概率
STABLE_EVENT_GAP_S       = float(_env("STABLE_EVENT_GAP_S", "4"))
STABLE_SHAKE_ABSORB_S    = float(_env("STABLE_SHAKE_ABSORB_S", "3"))   # 抓挠前后多少秒内的甩身体并入抓挠
STABLE_EVENT_MIN_WINDOWS = int(_env("STABLE_EVENT_MIN_WINDOWS", "2"))
STABLE_EVENT_MIN_MEAN    = float(_env("STABLE_EVENT_MIN_MEAN", "0.45"))
STABLE_EVENT_SINGLE_CONF = float(_env("STABLE_EVENT_SINGLE_CONF", "0.85"))
# 抓挠 bout 陀螺仪 4–8 Hz 能量占比下限（0 = 不启用）。每个片段都带 spec 字段，先看
# 一批真/假抓挠的分布再定阈值，经验上真抓挠 > 0.3、误报 < 0.15
STABLE_SPECTRAL_MIN      = float(_env("STABLE_SPECTRAL_MIN", "0"))
# 「真的在挠」的物理证据门限：CNN 只看三轴加速度，设备没戴/躺着被碰/信号掉点时
# 加速度也会抖，容易被判成抓挠。实测误报段陀螺仪 std≈0.8°/s、34% 的行是 0、
# 模长 0.64g；真实抓挠分别是 50–360°/s、0%、1.1–2.5g。
STABLE_GYRO_STD_MIN      = float(_env("STABLE_GYRO_STD_MIN", "5"))
STABLE_MISSING_MAX       = float(_env("STABLE_MISSING_MAX", "0.1"))
STABLE_AMAG_MIN          = float(_env("STABLE_AMAG_MIN", "0.8"))
# 中大型犬剧烈抓挠时 4 秒窗模长均值可达 3.1–4.5g（如 2026-09-08/17 lulu 均因 >3.0g 被误杀），
# 上限放宽到 8.0g，既覆盖大犬剧烈抓挠，又能挡住传感器卡死/满量程 16g 异常
STABLE_AMAG_MAX          = float(_env("STABLE_AMAG_MAX", "8.0"))
# 加速度模长 2–10 Hz 能量占比下限：抓挠是节律性高频往复（真抓挠 0.37–0.93），
# 信号不好/设备被碰的波动集中在 1 Hz 以下（误报 0.16）
STABLE_ACC_RHYTHM_MIN    = float(_env("STABLE_ACC_RHYTHM_MIN", "0.25"))
# 严格版（viterbi_strict，「稳定版v2·抓挠严格」）的抓挠门槛，见 postprocess.StableParams.strict_*
STABLE_STRICT_SCRATCH_MIN_MEAN = float(_env("STABLE_STRICT_SCRATCH_MIN_MEAN", "0.7"))
# 下面两个默认 0 = 沿用 STABLE_GYRO_STD_MIN / STABLE_ACC_RHYTHM_MIN（原因见 postprocess.StableParams.strict_*）
STABLE_STRICT_GYRO_STD_MIN     = float(_env("STABLE_STRICT_GYRO_STD_MIN", "0"))
STABLE_STRICT_ACC_RHYTHM_MIN   = float(_env("STABLE_STRICT_ACC_RHYTHM_MIN", "0"))
# viterbi（稳定版 v2）切换类别的代价，对数单位；越大越不爱切换
STABLE_VITERBI_SWITCH    = float(_env("STABLE_VITERBI_SWITCH", "3.0"))
# 短于这么多秒、挨着静止的「未佩戴」并回静止（睡着时模型偶尔冒出的碎片；真摘下来充电都很长）。0 = 不启用
STABLE_NOTWORN_MIN_S     = float(_env("STABLE_NOTWORN_MIN_S", "300"))
# 疑似抓挠候选（低门槛，给人工找漏检）与边界微调
# 门槛太松会失去意义：0.2 进入时一小时能抽出三百多条、绝大多数是 20~30% 的噪声，
# 人审不过来，真正值得看的那几条反而被淹掉。目标是"一小时能看完的清单"
CAND_ENTER               = float(_env("CAND_ENTER", "0.3"))
CAND_STAY                = float(_env("CAND_STAY", "0.25"))  # 低于背景噪声上沿会把边界拖长、稀释置信度
CAND_MIN_WINDOWS         = int(_env("CAND_MIN_WINDOWS", "2"))
CAND_MIN_MEAN            = float(_env("CAND_MIN_MEAN", "0.3"))   # 整段平均概率下限
# 只靠频谱拎候选：默认 0 = 关掉。实测这批设备本底在 4–8 Hz 就偏高，抽出来的几百条
# 里绝大多数模型置信度是 0%、频谱却有 0.5~0.68，阈值定在哪都是噪声。spec 照常算、
# 照常显示，只是不再单独作为候选来源；换设备想试再设成 >0
CAND_SPEC_MIN            = float(_env("CAND_SPEC_MIN", "0"))
CAND_MAX                 = int(_env("CAND_MAX", "40"))           # 每个文件最多给几条
# 一个窗口里"六轴全 0 / MISSING"的样本点占比超过这个数，就当这段没有数据：
# 预测结果里抠掉、不算有效佩戴、不进训练集。半个窗口都是空的就已经没法判了
# 疑似舔/啃候选（只靠加速度姿态，不靠模型；见 grooming.py）。跟疑似抓挠走同一条
# 确认/排除通道，label_name 是 GROOM_LABEL。目的是给「舔/啃哪个部位」攒标注：
# 人只看候选那几段，不用翻 24 小时视频。
GROOM_ENABLED            = _env("GROOM_ENABLED", "1") == "1"
GROOM_LABEL              = _env("GROOM_LABEL", "舔身体")
GROOM_MAX                = int(_env("GROOM_MAX", "6"))            # 每个文件每类最多几条规则候选（宁缺毋滥）
# 负例挖掘（label_service/mining.py）：模型里单独训出来的这些类别不进正式片段（草稿里那段记作
# MINE_MERGE_TO），改成候选给人确认，用来快速补「容易被判成抓挠」的负例标注。模型没有这些类别就什么都不变
MINE_LABELS              = [t.strip() for t in _env("MINE_LABELS", "进食,饮水,嗅闻,舔,啃,蹭,舔身体,啃身体,蹭擦身体").split(",") if t.strip()]
MINE_MERGE_TO            = _env("MINE_MERGE_TO", "活动")
MINE_MAX                 = int(_env("MINE_MAX", "8"))            # 每个文件每类最多推 Top-8 高置信负例
MINE_MIN_MEAN            = float(_env("MINE_MIN_MEAN", "0.65"))  # 整段平均概率低于 0.65 不给（砍掉低置信噪声）
MINE_GAP_S               = float(_env("MINE_GAP_S", "3"))       # 同类断开不超过 3s 连成一段
MINE_MIN_S               = float(_env("MINE_MIN_S", "4"))       # 连完短于 4s 的瞬时毛刺不给
MINE_HIGH_CONF           = float(_env("MINE_HIGH_CONF", "0.85")) # 主模型极高置信直接放行阈值
MINE_VOTE_MODEL          = _env("MINE_VOTE_MODEL", "train91")  # 双架构投票复核模型
MINE_VOTE_MIN_CONF       = float(_env("MINE_VOTE_MIN_CONF", "0.45"))  # 复核模型赞成票最低概率
GROOM_TILT_MIN_DEG       = float(_env("GROOM_TILT_MIN_DEG", "25"))  # 头偏离平时姿态多少度起算
GROOM_MOTION_MIN         = float(_env("GROOM_MOTION_MIN", "0.03"))  # 动作量下限（低于 = 趴着不动）
GROOM_MOTION_MAX         = float(_env("GROOM_MOTION_MAX", "0.35"))  # 动作量上限（高于 = 走/跑）
GROOM_MIN_S              = float(_env("GROOM_MIN_S", "3"))          # 短于这个的不要
GROOM_GAP_S              = float(_env("GROOM_GAP_S", "2"))          # 断开不超过这么久算同一段
# 姿态段按节律再分：规整的 3–5Hz → 饮水，0.7–3Hz 且够长 → 进食，其余还是舔（见 behaviors.py）。
# 段不增不减，只是类别猜得更像；关掉就全叫 GROOM_LABEL。名字跟「犬行为全量」模板对齐
GROOM_SPLIT_ENABLED      = _env("GROOM_SPLIT_ENABLED", "1") == "1"
EAT_LABEL                = _env("EAT_LABEL", "进食")
DRINK_LABEL              = _env("DRINK_LABEL", "饮水")
# 疑似吠叫：加速度上一串孤立的尖脉冲（见 behaviors.py）
BARK_ENABLED             = _env("BARK_ENABLED", "1") == "1"
BARK_LABEL               = _env("BARK_LABEL", "吠叫")
BARK_PEAK_MIN_G          = float(_env("BARK_PEAK_MIN_G", "0.12"))  # 峰至少多高（g）
BARK_PEAK_K              = float(_env("BARK_PEAK_K", "6"))          # 至少是底噪的几倍
BARK_MIN_N               = int(_env("BARK_MIN_N", "3"))             # 一串至少几声
# 疑似甩头/抖身：短促、大幅、规整的 3–9 Hz 振荡（见 behaviors.py）
SHAKE_ENABLED            = _env("SHAKE_ENABLED", "1") == "1"
SHAKE_LABEL              = _env("SHAKE_LABEL", "甩头/抖身")
SHAKE_RMS_MIN_G          = float(_env("SHAKE_RMS_MIN_G", "0.35"))  # 三轴高通 RMS 下限（g）
# 疑似如厕：走 → 停下换姿势不动 4–90 秒 → 又走。判据弱、误报多，靠人排（见 behaviors.py）
TOILET_ENABLED           = _env("TOILET_ENABLED", "1") == "1"
TOILET_URINE_LABEL       = _env("TOILET_URINE_LABEL", "疑似如厕-排尿")
TOILET_FECES_LABEL       = _env("TOILET_FECES_LABEL", "疑似如厕-排便")
MISSING_MIN_RATIO        = float(_env("MISSING_MIN_RATIO", "0.5"))
REFINE_MARGIN_S          = float(_env("REFINE_MARGIN_S", "1.0"))
REFINE_RATIO             = float(_env("REFINE_RATIO", "0.3"))
REFINE_ENABLED           = _env("REFINE_ENABLED", "1") == "1"


def resolve_model_path() -> str:
    """跟 run_review_bins_all_days.sh 里 MODEL 通配符的规则一样：
    必须恰好匹配一个文件，0 个或多个都报错，不猜。"""
    pattern = MODEL_GLOB if os.path.isabs(MODEL_GLOB) else os.path.join(REPO_ROOT, MODEL_GLOB)
    matches = sorted(glob.glob(pattern))
    if len(matches) == 0:
        raise RuntimeError(f"LABEL_MODEL 通配符 {pattern} 没有匹配到任何文件")
    if len(matches) > 1:
        raise RuntimeError(f"LABEL_MODEL 通配符 {pattern} 匹配到多个文件，请写具体一点: {matches}")
    return matches[0]


def target_labels_for(classes) -> list[str]:
    """这个模型要输出哪些类别的片段。**所有地方都必须走这一个函数。**

    TARGET_LABELS 留空 = 跟着模型自己的类别走。这个"留空就用模型类别"的规矩
    以前是在用到的地方各写一遍——推理池那里写了，稳定版后处理那里漏了，于是
    后处理拿到一个空列表、一个片段都不出：**所有「稳定版 / 稳定版 v2」的预标注
    都写不出片段**，只有走另一条路的「疑似抓挠」候选还在（2026-09-23）。
    """
    return list(TARGET_LABELS) or list(classes or [])

# 抓挠双模参考（ml_rf.pkl 重力对齐 RF 交叉校验）：
# 为 DL 模型预测的抓挠片段附加 rf_confirmed / rf_max_prob；影棚文件若 rf_max_prob < SCRATCH_RF_DEMOTE_THR 则降级到待审候选
SCRATCH_RF_CHECK      = _env("SCRATCH_RF_CHECK", "1").lower() not in ("0", "false", "no", "off")
SCRATCH_RF_DEMOTE_THR = float(_env("SCRATCH_RF_DEMOTE_THR", "0.18"))

# 6 轴物理步频+陀螺抓挠门控（仅对 6 轴服务端模型生效）：
# 过滤行走/快走/跑/蹦跳造成的抓挠误报（1.0-3.2Hz 步频占比过高 或 陀螺仪抓挠带纯度/主频过低）
SCRATCH_PHYS_GATE       = _env("SCRATCH_PHYS_GATE", "1").lower() not in ("0", "false", "no", "off")
SCRATCH_MAX_WALK_ACC    = float(_env("SCRATCH_MAX_WALK_ACC", "0.12"))
SCRATCH_MIN_SC_GYRO     = float(_env("SCRATCH_MIN_SC_GYRO", "0.25"))
SCRATCH_MIN_DOM_GYRO_HZ = float(_env("SCRATCH_MIN_DOM_GYRO_HZ", "3.0"))
SCRATCH_MIN_ACC_RMS     = float(_env("SCRATCH_MIN_ACC_RMS", "0.08"))
SCRATCH_MIN_GYRO_RMS    = float(_env("SCRATCH_MIN_GYRO_RMS", "18.0"))

# 抓挠纯起止精修（6轴高频能量包络对齐，绝不删除任何抓挠，只修 4s 滑窗头尾虚胖）
SCRATCH_BOUNDARY_REFINE = os.getenv("SCRATCH_BOUNDARY_REFINE", "1").lower() in ("1", "true", "yes")
EAT_DRINK_ENERGY_FLOOR: bool = os.environ.get("EAT_DRINK_ENERGY_FLOOR", "1").strip().lower() not in ("0", "false", "no")
