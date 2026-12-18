"""
训练任务：/train 提交后立刻返回 job_id，后台起子进程跑仓库根目录的
train_custom.sh（跟命令行手动跑完全是同一个脚本、同一套参数），状态存成
JOBS_DIR/{job_id}.json，stdout/stderr 落 JOBS_DIR/{job_id}.log，方便出问题时
直接看日志。没有用数据库——这个服务就是给标注平台调的单机工具，文件够用，
也方便命令行 cat 一眼看到。

训练完不会自动把新模型切成 /infer 正在用的那个：LABEL_MODEL 是启动时定的，
要换模型改环境变量重启服务，训练和"上线"分开。
"""

import asyncio
import json
import logging
import math
import os
import re
import time

from label_service import config

log = logging.getLogger("label_service.jobs")

STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_FAILED = "failed"

# train_custom.sh 跑完会自己打印"模型路径:"下面的"纯标注: xxx.pkl"/"带合成: xxx.pkl"，
# 从这里解析比自己重新拼一遍 DATASET_TAG/HZ/MODEL_TYPE 的目录规则可靠
_MODEL_PATH_RE = re.compile(r"^\s*(纯标注|带合成):\s*(\S+\.(?:pkl|pt))\s*$", re.MULTILINE)


def _job_path(job_id: int) -> str:
    return os.path.join(config.JOBS_DIR, f"{job_id}.json")


def _log_path(job_id: int) -> str:
    return os.path.join(config.JOBS_DIR, f"{job_id}.log")


def _save(job: dict) -> None:
    os.makedirs(config.JOBS_DIR, exist_ok=True)
    tmp = _job_path(job["job_id"]) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(job, f, ensure_ascii=False, indent=2)
    os.replace(tmp, _job_path(job["job_id"]))


def get_job(job_id: int) -> dict | None:
    p = _job_path(job_id)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _next_job_id() -> int:
    """下一个任务号。**只增不减**，删掉的号永远不再用。

    以前是"现有最大号 + 1"：旧任务一删光就从 1 重来，删掉最新那个也会被下一个
    复用（2026-09-23：平台上第 4 版，算法这边却是 job1）。平台记录里存的就是这个
    号，复用了的话，一条没删干净的旧记录会指到一个毫不相干的新任务上，日志、
    状态、模型全是别人的；它的工作目录（<数据集>__job<N>）也可能撞上残留。

    计数器存在一个小文件里；文件丢了就退回"现有最大号 + 1"，至少不会比现在差。
    服务是单进程的，这一段中间没有 await，不会两个提交抢到同一个号。
    """
    os.makedirs(config.JOBS_DIR, exist_ok=True)
    ids = [int(n[:-5]) for n in os.listdir(config.JOBS_DIR) if n.endswith(".json") and n[:-5].isdigit()]
    counter_path = os.path.join(config.JOBS_DIR, ".next_id")
    try:
        with open(counter_path, encoding="utf-8") as f:
            counter = int(f.read().strip() or 0)
    except (OSError, ValueError):
        counter = 0
    nid = max(counter, (max(ids) + 1) if ids else 1)
    with open(counter_path, "w", encoding="utf-8") as f:
        f.write(str(nid + 1))
    return nid


def train_n_jobs() -> int:
    """训练能用几个核：全部减去给别的服务留的。"""
    return max(1, (os.cpu_count() or 2) - max(0, config.TRAIN_RESERVE_CPUS))


def train_env() -> dict[str, str]:
    """限制训练的并行度。各个库各认各的变量，都得设：
    IMU_TRAIN_N_JOBS 给 src/ml/train.py（RF 的 n_jobs），OMP/MKL/OpenBLAS 给 numpy
    和 torch，LOKY_MAX_CPU_COUNT 给 joblib（n_jobs=-1 时按它算）。"""
    n = str(train_n_jobs())
    return {
        "IMU_TRAIN_N_JOBS": n,
        "OMP_NUM_THREADS": n,
        "MKL_NUM_THREADS": n,
        "OPENBLAS_NUM_THREADS": n,
        "LOKY_MAX_CPU_COUNT": n,
    }


def _lower_priority() -> None:
    """在训练子进程里跑（fork 之后、exec 之前），孩子们都继承：

    - nice：CPU 紧张时先让平台的接口和数据库跑，空闲时训练照样吃满
    - oom_score_adj=1000：内存真不够时，系统先杀训练，别去杀数据库 / api
      （训练挂了重跑就行，数据库被杀了整个平台都没了）
    """
    try:
        os.nice(max(0, min(19, config.TRAIN_NICE)))
    except OSError:
        pass
    try:
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("1000")
    except OSError:
        pass


def apply_label_remap(tasks: list, remap: dict) -> int:
    """按 {原名: 新名} 改写标注的类别名，返回改了多少段。

    ## 为什么要有这一步

    训练那边取的是整条链的**第 0 个**（labels[0]，见
    src/data/labelstudio_to_custom.py），所以「抓挠-肩胸」进训练时本来就是
    「抓挠」。但人想做的归并不止这一种：

      - 某个细类太少（肩胸 1 段 9 秒）→ 并进兄弟类别里
      - 某个大类不是要训的目标（舔、甩头/抖身）→ 折进「活动」当负样本

    第二种尤其要紧：configs/remap_custom_3class.yaml 用的还是旧模板的名字
    （舔身体 / 甩身体 / 蹭擦身体），现在模板发出来的是「舔」「甩头/抖身」
    「蹭」——对不上，apply_remap() 就把这些样本**静默丢掉**了。

    ## 为什么放在训练时、不放在导出时

    导出时改的话，那份数据集就永远是改过的，想换一种归并得重导一遍；而归并
    方案是要反复试的（这次把舔当负样本，下次单独训它）。放这里，同一份数据集
    能喂给不同的归并跑。

    ## 匹配规则：先叶子后根

    一段的链是 [抓挠, 抓挠-躯干]。先拿最后一级去查表（能精确到细类），查不到
    再拿第一级（整个大类一起搬）。命中就把整条链换成 [新名]——留着旧的父级
    没有意义，训练只看第 0 个。

    链已经正好是 [新名] 才算没事干；只比第 0 个是不够的，那样「抓挠-头颈耳
    → 抓挠」会被当成没变，二级标签留在链上不收。
    """
    if not remap:
        return 0
    n = 0
    for t in tasks:
        for ann in t.get("annotations") or []:
            for seg in ann.get("result") or []:
                v = seg.get("value") or {}
                labels = v.get("timeserieslabels") or []
                if not labels:
                    continue
                target = remap.get(labels[-1]) or remap.get(labels[0])
                # 已经正好就是这一个名字才算没事干。**不能只比第 0 个**：
                # 把「抓挠-头颈耳」并成「抓挠」时第 0 个本来就是抓挠，那样判
                # 就会跳过，二级标签留在链上没被收掉，人在界面上明明选了合并
                if not target or labels == [target]:
                    continue
                # 原名留一份：短促动作补齐要认原来的类别（甩头/抖身 并进「活动」当负样本时，
                # 改名之后就认不出它是短促动作了）
                v.setdefault("orig_labels", list(labels))
                v["timeserieslabels"] = [target]
                n += 1
    return n


def run_date(date: str, job_id: int | None) -> str:
    """这个任务在 data/raw_custom、data/processed_*、results/ 底下用的名字。

    **每个任务一份，互不相干。** 以前直接用数据集名，于是：
      - 同一份数据集再训一次，train_custom.sh 的 --clean 先 rm -rf 掉上一版
        的模型——训出来的每一版都只活到下一次提交为止
      - 提交训练是并发跑的，两次用不同归并表的训练同时整理同一份数据集，
        后一个会在前一个读到一半时把 merged_tmp.json 改写掉
    带上任务号之后这两件事都不会发生，删某一版也只删它自己那一摊。

    job_id 为 None（命令行手动跑、老调用方）时就是原来的数据集名。
    """
    return f"{date}__job{job_id}" if job_id is not None else date


def run_dates_of(job: dict) -> list[str]:
    """这个任务用到的 data/raw_custom/ 目录名（主 + 一起训练的）。"""
    spec = job.get("dataset_spec") or {}
    jid = job["job_id"] if job.get("run_date") else None
    out = [run_date(spec["date"], jid)]
    out += [run_date(ex["date"], jid) for ex in spec.get("extra_datasets") or [] if ex.get("date")]
    return out


def prepare_export(dataset_spec: dict, job_id: int | None = None) -> None:
    """把 label_infra 导出的数据集整理成 train_custom.sh 认的样子。

    NAS 上是一份 Label Studio 格式 JSON，csv 字段是 NAS_ROOT 下的相对路径。
    train_custom.sh 只认 data/raw_custom/<date>/merged_tmp.json + 固定的
    data/raw_wit/ 当 CSV 目录（按文件名找），所以这里把 JSON 抄过去、csv 改成
    文件名，并把 NAS 上的 CSV 软链进 data/raw_wit/（文件名带日期时间，不会撞）。

    **主数据集和一起训练的那几份走同一条路。** 以前只整理主的，额外批次得事先
    自己躺在 data/raw_custom/ 下——界面上根本没法选，多数据集训练等于用不了。
    """
    _prepare_one(dataset_spec.get("export_json"), run_date(dataset_spec["date"], job_id),
                 dataset_spec.get("label_remap") or {})
    for extra in dataset_spec.get("extra_datasets") or []:
        # 一起训练的那几份也要按任务隔离：归并表是按任务给的，同一份老数据集
        # 被两个任务用不同的归并表同时整理，会互相改写
        _prepare_one(extra.get("export_json"), run_date(extra["date"], job_id),
                     dataset_spec.get("label_remap") or {})


def _prepare_one(export_json: str | None, date: str, label_remap: dict) -> None:
    if not export_json:
        return
    src = os.path.join(config.NAS_ROOT, export_json)
    if not os.path.isfile(src):
        raise RuntimeError(f"导出的数据集 JSON 不存在: {src}")
    with open(src, encoding="utf-8") as f:
        tasks = json.load(f)
    csv_dir = os.path.join(config.REPO_ROOT, "data", "raw_wit")
    os.makedirs(csv_dir, exist_ok=True)
    for t in tasks:
        rel = (t.get("data") or {}).get("csv")
        if not rel:
            continue
        full = rel if os.path.isabs(rel) else os.path.join(config.NAS_ROOT, rel)
        if not os.path.isfile(full):
            raise RuntimeError(f"CSV 不存在: {full}")
        link = os.path.join(csv_dir, os.path.basename(full))
        if os.path.islink(link):
            if os.readlink(link) != full:
                os.remove(link)
                os.symlink(full, link)
        elif not os.path.exists(link):
            os.symlink(full, link)
        t["data"]["csv"] = os.path.basename(full)
    n_remapped = apply_label_remap(tasks, label_remap)
    data_dir = os.path.join(config.REPO_ROOT, "data", "raw_custom", date)
    os.makedirs(data_dir, exist_ok=True)
    with open(os.path.join(data_dir, "merged_tmp.json"), "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False)
    log.info("数据集 %s 已整理: %d 个任务 → %s%s", date, len(tasks), data_dir,
             f"（按类别映射改写了 {n_remapped} 段）" if n_remapped else "")


def write_runtime_remap(dataset_spec: dict, job_id: int | None = None) -> str | None:
    """把界面那张归并表落成一份 remap 配置，返回相对仓库根的路径。没有就 None。

    ## 为什么这一步是"能不能识别二级标签"的关键

    训练取的是链的第 0 个（labels[0]）。想让「抓挠-头颈耳」成为一个独立类别，
    光在 apply_label_remap 里把链收成 ["抓挠-头颈耳"] 还不够——train.py 后面
    还要过一张 remap 表，表里没有这个名字的样本会被**直接丢掉**。

    所以训练类别就是**归并表里那些目标名**：映射到自己 = 自成一类，映射到
    「活动」= 折进活动当负样本。表由界面给，这里落成文件传给 --remap。

    只按用到的目标建类，不并进默认那张表：并进去会多出几个一个样本都没有的
    类别（比如把抓挠全拆成部位之后，「抓挠」自己就空了），指标上看着莫名其妙。

    文件名带数据集名，这样 results/ 下的目录名能对上是哪一次训的
    （train.py 的输出目录是 {hz}hz_{remap文件名}）。
    """
    remap = dataset_spec.get("label_remap") or {}
    if not remap:
        return None
    classes = list(dict.fromkeys(remap.values()))
    if not classes:
        return None
    # 按任务号起名：每一版模型都能对回当初用的是哪张表，而不是"每次提交都
    # 覆盖同一个文件"——那样训完第二版，第一版用的归并表就再也找不回来了
    safe = re.sub(r"[^0-9A-Za-z_.-]", "_", str(job_id) if job_id is not None else dataset_spec["date"])[:60]
    rel = os.path.join("configs", f"remap_ui_job{safe}.yaml" if job_id is not None else f"remap_ui_{safe}.yaml")
    path = os.path.join(config.REPO_ROOT, rel)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# 由标注平台「提交训练」里的归并表生成。\n")
        if job_id is not None:
            f.write(f"# 训练任务 #{job_id}\n")
        f.write(f"# 数据集: {dataset_spec['date']}\n")
        f.write("# 左边是归并之后的类别名，右边是训练类别——映射到自己就是自成一类。\n")
        for c in classes:
            f.write(f"{c}: {c}\n")
    log.info("归并表已写入 %s：%d 个训练类别 %s", rel, len(classes), classes)
    return rel


def write_edge_config(dataset_spec: dict, model_type: str, job_id: int | None) -> str | None:
    """「端侧尺寸」里人填了具体规格（rf 的棵数/深度、cnn 的 filters）就落成一份
    本任务专用的超参文件，返回相对仓库根的路径；没填就 None（用默认那份）。

    体积曲线那页点「按这个规格重训」就是走这里：曲线给的是剪枝估的点，真正
    上线的要按那个规格重训一遍（分裂点会重新选，比剪枝准）。
    """
    import yaml

    safe = job_id if job_id is not None else "manual"
    if model_type == "cnn":
        filters = dataset_spec.get("edge_filters")
        if not filters:
            return None
        base = os.path.join(config.REPO_ROOT, "configs", "dl_edge.yaml")
        with open(base, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        cfg["cnn"]["filters"] = [int(x) for x in filters]
        rel = os.path.join("configs", f"dl_edge_job{safe}.yaml")
    else:
        trees, depth = dataset_spec.get("edge_trees"), dataset_spec.get("edge_depth")
        if not trees and not depth:
            return None
        base = os.path.join(config.REPO_ROOT, "configs", "ml_edge_rf_d10.yaml")
        with open(base, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        # 树模型都有 n_estimators / max_depth 这两个键（rf/extratrees/xgb/lgbm 都认）
        for sect in cfg.values():
            if isinstance(sect, dict):
                if trees and "n_estimators" in sect:
                    sect["n_estimators"] = int(trees)
                if depth and "max_depth" in sect:
                    sect["max_depth"] = int(depth)
        rel = os.path.join("configs", f"ml_edge_job{safe}.yaml")
    with open(os.path.join(config.REPO_ROOT, rel), "w", encoding="utf-8") as f:
        f.write(f"# 训练任务 #{safe} 的端侧规格（界面上填的），由 label_service 生成\n")
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    log.info("端侧规格已写入 %s", rel)
    return rel


_MODEL_SECTION = {"rf": "random_forest", "xgb": "xgboost", "lgbm": "lightgbm", "catboost": "catboost",
                  "extratrees": "extra_trees", "histgb": "histgb"}
_MODEL_KEYS = ("n_estimators", "max_depth", "min_samples_leaf", "max_features")


def write_model_config(params: dict, model_type: str, job_id: int | None, base_rel: str | None = None) -> str | None:
    """界面上填的超参落成本任务专用的配置（在 base_rel 或 configs/ml.yaml 上改那一个模型的那一节）。
    只认几个常用键；空 / 0 / 不认识的不动"""
    import yaml

    sect_key = _MODEL_SECTION.get(model_type)
    clean = {}
    for k in _MODEL_KEYS:
        v = (params or {}).get(k)
        if v in (None, "", 0):
            continue
        if k == "max_features":
            clean[k] = v if v in ("sqrt", "log2") else float(v)
        else:
            clean[k] = int(v)
    if not sect_key or not clean:
        return None
    base = os.path.join(config.REPO_ROOT, base_rel or os.path.join("configs", "ml.yaml"))
    with open(base, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault(sect_key, {}).update(clean)
    safe = job_id if job_id is not None else "manual"
    rel = os.path.join("configs", f"ml_job{safe}.yaml")
    with open(os.path.join(config.REPO_ROOT, rel), "w", encoding="utf-8") as f:
        f.write(f"# 训练任务 #{safe} 的模型超参（界面上填的，在 {base_rel or 'configs/ml.yaml'} 上改），由 label_service 生成\n")
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    return rel


def _hz_str(v) -> str:
    """采样率写进命令行：16.0 → "16"、31.25 → "31.25"。接口收的是 float，直接 str 会变成 "16.0"，
    train_custom.sh 拼出来的目录名就成了 16.0hz，跟预处理写的 16hz 对不上"""
    return f"{float(v):g}"


def window_args(dataset_spec: dict) -> list[str]:
    """窗口 / 步长（秒）。界面给了就用；没给时按采样率挑整数点数：
    默认 2 秒 / 1 秒，但 31.25 Hz（QMI8658 原生档位）下那是 62.5 / 31.25 点，不是整数——
    改用 64 点 / 32 点 = 2.048 秒 / 1.024 秒（2 的幂，板上 FFT 也顺手）。15.625 Hz 同理 32 / 16 点。
    训练和板上只要点数一致就行，是不是整秒无所谓。"""
    out: list[str] = []
    w, st = dataset_spec.get("window_s"), dataset_spec.get("stride_s")
    hz = float(dataset_spec.get("hz") or 0)
    if not w and hz and not float(2.0 * hz).is_integer():
        w = round(2 ** round(math.log2(2.0 * hz)) / hz, 6)
    if not st and hz and not float(1.0 * hz).is_integer():
        st = round(2 ** round(math.log2(1.0 * hz)) / hz, 6)
    if w:
        out += ["--window_s", f"{float(w):g}"]
    if st:
        out += ["--stride_s", f"{float(st):g}"]
    return out


# 新版训练流程（src/ml/train_v2.py）：窗口上限 64 点是板上特征缓冲的上限（core/tm_features.h TM_FEAT_MAX_T）
# 默认 20Hz：#27 的数据上 15.625 / 16 / 20 / 25Hz（都配 4 秒窗口）差别在误差内，20Hz 抓挠按次数最好、
# 留得住 10Hz 以内的动作节奏，点数也不多；16Hz 的老批次不往上插（插上去实测每次都变差），会被跳过。
# 窗口上限 256 点（20Hz 下 12.8 s）：CNN 吃原始窗口，板上缓冲跟着模型走；RF/GBDT 要上板时板上特征缓冲（-DTM_FEAT_MAX_T）得 ≥ 窗口点数
V2_DEFAULT_HZ = 20.0
V2_MAX_WINDOW = 256


def v2_spec(dataset_spec: dict, job_id: int | None, model_type: str = "rf") -> dict:
    """平台的 dataset_spec → train_v2.py 的输入。主数据集和一起训练的那几份都直接读 NAS 上的导出 JSON
    （不读 prepare_export 改写过的那份：那份已经按归并表改过类别名，细分训练要的「进食 / 饮水」就没了）"""
    hz = float(dataset_spec.get("hz") or V2_DEFAULT_HZ)
    win_s = float(dataset_spec.get("window_s") or 4.0)
    window = min(V2_MAX_WINDOW, max(8, int(math.floor(win_s * hz + 1e-9))))  # 4s × 15.625Hz = 62.5 → 62（跟实验、平台显示一致）
    remap = dataset_spec.get("label_remap") or {}
    classes = list(dict.fromkeys(remap.values())) or ["未佩戴", "静止/休息", "活动", "抓挠", "甩头/抖身"]
    datasets = []
    main_hz = dataset_spec.get("source_hz")
    if dataset_spec.get("export_json"):
        datasets.append({"name": dataset_spec["date"], "export_json": os.path.join(config.NAS_ROOT, dataset_spec["export_json"]),
                         "source_hz": main_hz})
    for x in dataset_spec.get("extra_datasets") or []:
        if x.get("export_json"):
            datasets.append({"name": x["date"], "export_json": os.path.join(config.NAS_ROOT, x["export_json"]),
                             "source_hz": x.get("source_hz") or main_hz,
                             "exclude_classes": list(x.get("exclude_classes") or [])})
    if not datasets:
        raise RuntimeError("新版训练流程只认标注平台导出的数据集（要有 export_json）")
    mp = dict(dataset_spec.get("model_params") or {})
    if dataset_spec.get("edge_size"):
        # XGBoost 端侧默认 50 轮 × 深 6（algo_tinyml 紧凑编码一棵树 ≤127 节点，深度最多 6）
        mp.setdefault("n_estimators", dataset_spec.get("edge_trees") or (50 if model_type == "xgb" else 20))
        mp.setdefault("max_depth", dataset_spec.get("edge_depth") or (6 if model_type == "xgb" else 8))
    run = re.sub(r"[^0-9A-Za-z_.-]", "_", f"{dataset_spec['date']}__job{job_id}" if job_id is not None else dataset_spec["date"])[:80]
    return {
        "hz": hz, "window": window, "stride_s": float(dataset_spec.get("stride_s") or 1.0),
        # 6 轴 = 加陀螺仪（方向无关的竖直/水平/模长各 3 个 → 8 个输入通道）；默认 3 轴（板子平时只开加速度计）
        "axes": 6 if int(dataset_spec.get("axes") or 3) == 6 else 3,
        "classes": classes, "label_remap": remap,
        "fine_labels": dataset_spec.get("fine_labels"),
        "class_scale": dataset_spec.get("class_scale") or {},
        "channel_mode": dataset_spec.get("channel_mode") or "inv",
        "drop_gravity_level": bool(dataset_spec.get("drop_gravity_level")),
        "still_motion_g": dataset_spec.get("still_motion_g") or None,
        "model": model_type,
        # 勾了「端侧体积」就是要上板的版本；没勾 = 服务端版本，XGBoost 深度不受端侧编码限制
        "target": "edge" if dataset_spec.get("edge_size") else "server",
        "model_params": mp, "run_name": run, "nas_root": config.NAS_ROOT, "datasets": datasets,
        **({"auto_tune": dataset_spec["auto_tune"]} if (dataset_spec.get("auto_tune") or {}).get("enabled") else {}),
    }


def v2_stats_geom(dataset_spec: dict) -> tuple:
    """训练集统计按哪套窗口算：新版流程用它自己的窗口（默认 62 点 ≈ 4 秒），老流程照旧（None = 按配置）"""
    if dataset_spec.get("pipeline") != "v2":
        return (None, None)
    hz = float(dataset_spec.get("hz") or V2_DEFAULT_HZ)
    win = min(V2_MAX_WINDOW, max(8, int(math.floor(float(dataset_spec.get("window_s") or 4.0) * hz + 1e-9))))
    return (win / hz, float(dataset_spec.get("stride_s") or 1.0))


def build_command(dataset_spec: dict, model_type: str, tag: str | None,
                  job_id: int | None = None) -> list[str]:
    if dataset_spec.get("pipeline") == "v2":
        if model_type not in ("rf", "xgb", "cnn", "resnet_bigru", "asformer", "mstcnpp"):
            raise RuntimeError("新版训练流程只训随机森林（rf）、XGBoost（xgb）或端侧 1D-CNN（cnn）")
        spec = v2_spec(dataset_spec, job_id, model_type)
        os.makedirs(os.path.join(config.REPO_ROOT, "tmp"), exist_ok=True)
        rel = os.path.join("tmp", f"train_v2_job{job_id if job_id is not None else 'manual'}.json")
        with open(os.path.join(config.REPO_ROOT, rel), "w", encoding="utf-8") as f:
            json.dump(spec, f, ensure_ascii=False, indent=2)
        import sys as _sys
        n = train_n_jobs()
        return [_sys.executable, "src/ml/train_v2.py", "--spec", rel, "--workers", str(min(4, n)), "--n_jobs", str(n)]
    cmd = ["bash", "train_custom.sh", "--date", run_date(dataset_spec["date"], job_id)]
    # 原始数据的采样率一定要传：不传的话 train_custom.sh 当它已经是 --hz，不降采样，
    # 训练和推理（推理按 DEVICE_HZ 降到 16Hz）就对不上了
    cmd += ["--source_hz", _hz_str(dataset_spec.get("source_hz") or config.DEVICE_HZ)]
    cmd += ["--resample_method", config.RESAMPLE_METHOD]
    if dataset_spec.get("hz"):
        cmd += ["--hz", _hz_str(dataset_spec["hz"])]
    cmd += window_args(dataset_spec)
    if dataset_spec.get("clean"):
        cmd += ["--clean"]
    # 一起训练的那几份。界面选的走 extra_datasets（带各自的 json 和采样率），
    # extra_date 是老的手写形式（DATE:HZ，数据已经在 data/raw_custom 下），留着
    for extra in dataset_spec.get("extra_datasets") or []:
        hz = extra.get("source_hz") or dataset_spec.get("source_hz") or 50
        cmd += ["--extra_date", f"{run_date(extra['date'], job_id)}:{_hz_str(hz)}"]
    for extra in dataset_spec.get("extra_date", []):
        cmd += ["--extra_date", extra]
    # 端侧尺寸：用 configs/ml_edge.yaml 的超参（限深限棵数），模型才塞得进
    # 板子给模型留的约 128KB flash。默认那份是 200 棵不限深的森林，几十 MB
    if dataset_spec.get("edge_size"):
        custom = write_edge_config(dataset_spec, model_type, job_id)
        if model_type == "cnn":
            # 1D-CNN：filters 减半的那份（int8 约 32KB）
            cmd += ["--dl_config", custom or "configs/dl_edge.yaml"]
        else:
            # rf 用跟板上现役 edge_rf_d10 同规格的那份（20 棵 × 深 10，flash 装得下
            # 是被验证过的）；别的模型（xgb 等）用 ml_edge.yaml
            cmd += ["--ml_config", custom or
                    ("configs/ml_edge_rf_d10.yaml" if model_type == "rf" else "configs/ml_edge.yaml")]
    elif model_type == "cnn" and dataset_spec.get("edge_filters"):
        custom = write_edge_config(dataset_spec, model_type, job_id)
        if custom:
            cmd += ["--dl_config", custom]
    # 界面上填的模型超参（棵数 / 深度 / 叶子最少样本数 / 每次分裂看几个特征）：在当前那份配置上改，落成本任务专用的
    if model_type != "cnn" and dataset_spec.get("model_params"):
        base = None
        if "--ml_config" in cmd:
            base = cmd[cmd.index("--ml_config") + 1]
            del cmd[cmd.index("--ml_config"):cmd.index("--ml_config") + 2]
        mp = write_model_config(dataset_spec["model_params"], model_type, job_id, base)
        if mp:
            cmd += ["--ml_config", mp]
        elif base:
            cmd += ["--ml_config", base]
    # 窗口怎么打标签：majority（多数投票，默认）/ center（窗口中心那一刻的标签）
    if dataset_spec.get("label_mode") in ("majority", "center"):
        cmd += ["--label_mode", dataset_spec["label_mode"]]
    # 3 轴（只用加速度）：端侧没有陀螺仪时要这么训。默认 6 不传，保持原行为
    if int(dataset_spec.get("axes") or 6) == 3:
        cmd += ["--axes", "3"]
    # 方向无关输入 + 旋转增强：用户怎么戴都不限制，模型不该看佩戴方向。老记录没有这两项，照旧
    if dataset_spec.get("channel_mode") in ("inv", "inv_pose"):
        cmd += ["--channel_mode", dataset_spec["channel_mode"]]
    if int(dataset_spec.get("rot_aug") or 0) > 0:
        cmd += ["--rot_aug", str(int(dataset_spec["rot_aug"]))]
    # 短促动作（甩动这类一两秒的）补成完整窗口，见 labelstudio_to_custom._extract_short_event
    short = [str(x).strip() for x in (dataset_spec.get("short_labels") or []) if str(x).strip()]
    if short:
        cmd += ["--short_labels", ",".join(short)]
    # 界面给了归并表就用它生成的那份，没给还是默认的 3 类表
    runtime_remap = write_runtime_remap(dataset_spec, job_id)
    if runtime_remap:
        cmd += ["--remap", runtime_remap]
    if dataset_spec.get("missing_strategy"):
        cmd += ["--missing_strategy", dataset_spec["missing_strategy"]]
    elif model_type == "cnn":
        # CNN 吃不了 NaN：蓝牙断联留下的空行一进 z-score 就整列传染，train.py 直接拒绝
        # （2026-10-03 job7：老批次 1.6 万个 NaN）。树模型默认 none 照旧；cnn 默认把含 NaN 的
        # 窗口整个丢掉——这是预处理本来就有的策略，不是补零造假
        cmd += ["--missing_strategy", "drop_window"]
    if model_type:
        cmd += ["--model", model_type]
    if tag:
        cmd += ["--tag", tag]
    # cnn 那条不用合成数据（train_custom.sh 里 cnn 分支本来就不跑方案 B）
    if dataset_spec.get("skip_syn") or model_type == "cnn":
        cmd += ["--skip_syn"]
    if dataset_spec.get("feat_workers"):
        cmd += ["--feat_workers", str(dataset_spec["feat_workers"])]
    # 类别均衡：none（默认，不动）/ min（把多的类砍到跟最少的一样）/ cap:N（每类最多 N 窗）。
    # 只砍训练集的窗口，验证集不动——不然指标是在"砍过的"数据上算的，跟别的版本没法比
    if dataset_spec.get("balance") and dataset_spec["balance"] != "none":
        cmd += ["--balance", str(dataset_spec["balance"])]
    return cmd


def parse_model_path(stdout: str) -> str | None:
    matches = dict(_MODEL_PATH_RE.findall(stdout))
    return matches.get("带合成") or matches.get("纯标注")


def _load_metrics(model_path: str) -> dict:
    """ML：ml_rf.json（指标 + 元数据一份）。DL：指标在 dl_cnn.json，元数据（通道/窗口）
    在 dl_cnn_best.json，两份合一起给平台。"""
    def _read(p: str) -> dict:
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f) or {}
        except Exception:  # noqa: BLE001 元数据读不出来不该让整个任务判失败
            return {}

    if model_path.endswith(".pt"):
        d = os.path.dirname(model_path)
        stem = os.path.basename(model_path).replace("_best.pt", "")
        meta = _read(os.path.join(d, f"{stem}_best.json"))
        out = _read(os.path.join(d, f"{stem}.json"))
        for k in ("n_channels", "window_size", "stride", "model_cfg", "gravity_aligned", "label_mode", "channel_mode"):
            if k in meta and k not in out:
                out[k] = meta[k]
        return out
    json_path = os.path.splitext(model_path)[0] + ".json"
    return _read(json_path) if os.path.exists(json_path) else {}


def create_job(dataset_spec: dict, model_type: str, tag: str | None) -> dict:
    job_id = _next_job_id()
    job = {
        "job_id": job_id,
        # 这个任务在磁盘上用的名字。删某一版时照着它清，别的版本碰不到
        "run_date": run_date(dataset_spec["date"], job_id),
        "status": STATUS_QUEUED,
        "dataset_spec": dataset_spec,
        "model_type": model_type,
        "tag": tag,
        "command": " ".join(build_command(dataset_spec, model_type, tag, job_id)),
        "model_version": None,
        "model_path": None,
        "metrics": None,
        "error": None,
        "log_path": None,
        "created_at": int(time.time()),
        "started_at": None,
        "finished_at": None,
    }
    _save(job)
    return job


async def run_job(job_id: int) -> None:
    job = get_job(job_id)
    job["status"] = STATUS_RUNNING
    job["started_at"] = int(time.time())
    job["log_path"] = _log_path(job_id)
    _save(job)
    log.info("训练任务 #%d 开始，训练输出见 %s", job_id, _log_path(job_id))

    # 老任务的 json 里没有 run_date：照旧用数据集名，不去猜
    jid = job_id if job.get("run_date") else None
    cmd = build_command(job["dataset_spec"], job["model_type"], job["tag"], jid)
    try:
        # **一开跑就往日志里写。** 整理数据集（软链上百个 CSV、改写类别名）要
        # 一会儿，以前这段时间日志文件还不存在，网页上一直是「等日志…」，看起来
        # 就像卡住了
        with open(_log_path(job_id), "w", encoding="utf-8") as f:
            f.write(f"▶ 整理数据集：{job['dataset_spec'].get('date')}"
                    f"（{len(job['dataset_spec'].get('extra_datasets') or [])} 份一起训练）…\n")
        await asyncio.to_thread(prepare_export, job["dataset_spec"], jid)
        with open(_log_path(job_id), "a", encoding="utf-8") as f:
            f.write("  整理完成\n\n")
        # 训练集统计：这次到底喂了什么。先于训练写进 metrics，训练中就能看
        try:
            from label_service import dataset_stats
            stats = await asyncio.to_thread(dataset_stats.compute, job["dataset_spec"], run_dates_of(job),
                                            *v2_stats_geom(job["dataset_spec"]))
            job["metrics"] = {**(job.get("metrics") or {}), "dataset": stats}
            _save(job)
            with open(_log_path(job_id), "a", encoding="utf-8") as f:
                f.write("▶ 训练集统计：\n")
                for r in stats["rows"]:
                    f.write(f"  {r['label']:<10} {r['segments']:>5} 段 {r['seconds']:>8.0f} 秒 ≈{r['windows']:>6} 窗"
                            f"  占 {r['share'] * 100:5.1f}%  来自 {r['n_tasks']} 个任务 / {r['n_days']} 天\n")
                for h in stats["hints"]:
                    f.write(f"  ⚠ {h}\n")
                f.write("\n")
        except Exception as e:  # noqa: BLE001 统计失败不该拦着训练
            log.warning("训练任务 #%d 训练集统计失败: %s", job_id, e)

        # 可选：GPU 自动寻优（默认关闭；开启时先跑两阶段寻优，把最优组合写回 dataset_spec 再正式训练）
        at_cfg = (job["dataset_spec"].get("auto_tune") or {}) if job["dataset_spec"].get("pipeline") == "v2" else {}
        if at_cfg.get("enabled"):
            import sys as _sys
            spec_rel = os.path.join("tmp", f"train_v2_job{jid if jid is not None else 'manual'}.json")
            tune_out = os.path.join(config.REPO_ROOT, "tmp", f"auto_tune_job{job_id}.json")
            _env = {k: v for k, v in os.environ.items() if k != "INFER_FORCE_CPU"}
            tune_cmd = [_sys.executable, "src/ml/auto_tune.py", "--spec", spec_rel, "--out", tune_out,
                        "--workers", str(min(12, train_n_jobs())), "--n_jobs", str(train_n_jobs())]
            with open(_log_path(job_id), "ab") as log_f:
                tproc = await asyncio.create_subprocess_exec(
                    *tune_cmd, cwd=config.REPO_ROOT, stdout=log_f, stderr=asyncio.subprocess.STDOUT,
                    env={**_env, "PYTHONUNBUFFERED": "1", **train_env()},
                    start_new_session=True,
                    preexec_fn=_lower_priority,
                )
                job["pid"] = tproc.pid
                _save(job)
                await tproc.wait()
            cur = get_job(job_id)
            if cur and cur.get("status") != STATUS_RUNNING:
                return
            if tproc.returncode != 0 or not os.path.isfile(tune_out):
                raise RuntimeError(f"GPU 自动寻优失败（退出码 {tproc.returncode}），详见日志")
            with open(tune_out, encoding="utf-8") as f:
                tune_report = json.load(f)
            best = tune_report.get("best") or {}
            if best.get("hz"):
                job["dataset_spec"]["hz"] = best["hz"]
            if best.get("window_s"):
                job["dataset_spec"]["window_s"] = best["window_s"]
            if best.get("stride_s"):
                job["dataset_spec"]["stride_s"] = best["stride_s"]
            job["metrics"] = {**(job.get("metrics") or {}), "auto_tune": tune_report}
            # 用寻优胜出的最优参数重写 train_v2 spec 并启动正式训练
            cmd = build_command(job["dataset_spec"], job["model_type"], job["tag"], jid)
            job["command"] = " ".join(cmd)
            _save(job)

        with open(_log_path(job_id), "ab") as log_f:
            # PYTHONUNBUFFERED：脚本里那几个 python 步骤的输出写进文件时默认是
            # 攒满一块才落盘，网页上看日志就是半天不动、然后一下子蹦出一大截。
            # 关掉缓冲，日志才是真的"实时"
            # start_new_session：自己一个进程组。脚本会再拉起一堆 python，
            # 「带合成」那一版还是后台 & 跑的——要停就得整组一起停，只杀 bash
            # 那一个的话，孩子们照样在后台吃 CPU、往目录里写文件
            # 主进程为了不占显存把 INFER_FORCE_CPU 设成了 1（见 app.py），训练要用
            # GPU（也顺带让训练后的回放走 GPU），这里必须去掉——不然每版都拿 CPU 训
            _env = {k: v for k, v in os.environ.items() if k != "INFER_FORCE_CPU"}
            proc = await asyncio.create_subprocess_exec(
                *cmd, cwd=config.REPO_ROOT, stdout=log_f, stderr=asyncio.subprocess.STDOUT,
                env={**_env, "PYTHONUNBUFFERED": "1", **train_env()},
                start_new_session=True,
                preexec_fn=_lower_priority,
            )
            job["pid"] = proc.pid
            _save(job)
            await proc.wait()
        cur = get_job(job_id)
        if cur and cur.get("status") != STATUS_RUNNING:
            # 被人手动停掉的，cancel_job 已经收过尾了（可能是失败，也可能是"模型
            # 其实存好了、按完成算"）。这里再按退出码判一次，会把它覆盖成失败
            return
        with open(_log_path(job_id), encoding="utf-8", errors="replace") as f:
            stdout = f.read()

        if proc.returncode != 0:
            raise RuntimeError(f"训练脚本退出码 {proc.returncode}，详见日志 {_log_path(job_id)}，末尾:\n{stdout[-2000:]}")

        model_path = parse_model_path(stdout)
        if not model_path:
            raise RuntimeError(f"训练结束但没能从输出里解析出模型路径，详见日志 {_log_path(job_id)}")
        if not os.path.isabs(model_path):
            model_path = os.path.join(config.REPO_ROOT, model_path)

        job["status"] = STATUS_DONE
        job["model_path"] = model_path
        job["model_version"] = job["tag"] or f"{job['model_type']}_{job['created_at']}"
        job["metrics"] = {**(job.get("metrics") or {}), **_load_metrics(model_path)}
        log.info("训练任务 #%d 完成 %.0fs 模型=%s", job_id, time.time() - job["started_at"], model_path)
    except Exception as e:  # noqa: BLE001 后台任务异常不能让服务进程崩，落盘状态即可
        job["status"] = STATUS_FAILED
        job["error"] = str(e)[:4000]
        log.error("训练任务 #%d 失败: %s", job_id, str(e)[:500])
    job["finished_at"] = int(time.time())
    _save(job)


# ── 实时日志 ─────────────────────────────────────────────────────────────

# 一次最多回这么多字节。训练日志一跑就是几万行，一口全吐给浏览器会卡住；
# 前端按 offset 一段段接着要，每 2 秒一次，追得上
_LOG_CHUNK = 256 * 1024


def read_log(job_id: int, offset: int = 0) -> dict | None:
    """从 offset 往后读这个任务的训练日志。任务不存在返回 None。

    返回的 offset 是**下次该从哪儿接着读**。前端只管把 text 追加到屏幕上、
    把 offset 存下来下回带上——不用每次拉全量，也不会重复。

    stage 是日志里最后一行 ▶ 开头的，也就是"现在跑到哪一步了"。训练动辄
    几十分钟，只给一堆滚动的日志的话，人看不出离完还有多远。
    """
    job = get_job(job_id)
    if job is None:
        return None
    path = _log_path(job_id)
    text, size, stage = "", 0, None
    if os.path.exists(path):
        size = os.path.getsize(path)
        offset = max(0, min(int(offset), size))
        with open(path, "rb") as f:
            f.seek(offset)
            raw = f.read(_LOG_CHUNK)
        # 可能正好切在一个多字节汉字中间：把尾巴上不完整的那几个字节留到下一次
        cut = len(raw)
        while cut > 0:
            try:
                text = raw[:cut].decode("utf-8")
                break
            except UnicodeDecodeError:
                cut -= 1
        offset += cut
        stage = _last_stage(path)
    return {
        "job_id": job_id,
        "status": job.get("status"),
        "offset": offset,
        "size": size,
        "text": text,
        "stage": stage,
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
        "error": job.get("error"),
    }


def _last_stage(path: str) -> str | None:
    """日志里最后一行 ▶ 开头的。只看文件末尾一段，日志再长也是常数时间。"""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 64 * 1024))
            tail = f.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    for line in reversed(tail.splitlines()):
        s = line.strip()
        if s.startswith("▶"):
            return s.lstrip("▶ ").strip()
    return None


# ── 删除某一版 ───────────────────────────────────────────────────────────


class JobBusy(Exception):
    """任务还在跑，或者它的模型正是现在推理在用的那个——不能删。"""


def _under_repo(p: str) -> bool:
    root = os.path.realpath(config.REPO_ROOT)
    rp = os.path.realpath(p)
    return rp == root or rp.startswith(root + os.sep)


def delete_job(job_id: int, active_model_path: str | None) -> dict:
    """删掉这一版训练的全部产物。返回删了哪些路径。任务不存在返回 {"deleted": []}。

    ## 删什么

    新任务（有 run_date，形如 ds_x__job12）：它在磁盘上的那一整摊——整理出来的
    数据、预处理产物、模型、合成数据、日志、它自己那张归并表。**因为每个任务
    本来就各用各的目录，删它碰不到别的版本。**

    老任务（没有 run_date）：那时候同一份数据集的各版本共用目录，按目录删会连
    别的版本一起带走。所以只删它那个模型文件所在的目录，别的不动。

    ## 不能删的

    - 还在跑的（删了它的目录，脚本还在往里写，只会留下一堆半截文件）
    - 模型正是现在推理在用的那个（删了之后下次重启服务就起不来）

    ## 为什么要这么多护栏

    这里是 rm -rf。run_date 要是空的或者不带 __job，拼出来的通配符就是
    data/processed_* ——**所有训练数据一次清光**。所以只认带 __job<本任务号>
    的名字，并且每个路径都要落在仓库里面。
    """
    import glob
    import shutil

    job = get_job(job_id)
    if job is None:
        return {"deleted": []}
    if job.get("status") in (STATUS_QUEUED, STATUS_RUNNING):
        # 标着在跑、进程其实已经没了：孤儿，先标成失败再往下删。不这么做的话
        # 它永远删不掉——状态不会再变了
        if job.get("status") == STATUS_RUNNING and not _alive(job.get("pid")):
            _mark_failed(job, "进程已经不在了")
        else:
            raise JobBusy(f"训练任务 #{job_id} 还在{'排队' if job['status'] == STATUS_QUEUED else '跑'}"
                          f"，先点「停止」再删")
    mp = job.get("model_path")
    if mp and active_model_path and os.path.realpath(mp) == os.path.realpath(active_model_path):
        raise JobBusy(f"训练任务 #{job_id} 的模型正是现在推理在用的那个，先切到别的模型再删")

    targets: list[str] = []
    rd = job.get("run_date") or ""
    marker = f"__job{job_id}"
    if rd and rd.endswith(marker):
        repo = config.REPO_ROOT
        for pat in (
            f"data/raw_custom/{rd}",
            f"data/processed_{rd}_*",
            f"data/processed_{rd}",
            f"results/processed_{rd}_*",
            f"results/processed_{rd}",
            f"data/synthetic/*_{rd}_*",
            f"tmp/train_full_processed_{rd}_*",
            f"configs/remap_ui_job{job_id}.yaml",
            f"configs/ml_edge_job{job_id}.yaml",
            f"configs/dl_edge_job{job_id}.yaml",
            # 一起训练的那几份，同样带着本任务号
            f"data/raw_custom/*{marker}",
        ):
            targets += glob.glob(os.path.join(repo, pat))
    elif mp:
        # 老任务：只删模型自己那一层目录（.../rf/），它的兄弟版本不动
        targets.append(os.path.dirname(mp))

    deleted: list[str] = []
    for t in sorted(set(targets)):
        if not _under_repo(t) or os.path.realpath(t) == os.path.realpath(config.REPO_ROOT):
            log.warning("删除训练任务 #%d：跳过仓库外的路径 %s", job_id, t)
            continue
        if os.path.isdir(t) and not os.path.islink(t):
            shutil.rmtree(t, ignore_errors=True)
        elif os.path.lexists(t):
            os.remove(t)
        else:
            continue
        deleted.append(os.path.relpath(t, config.REPO_ROOT))
    for p in (_job_path(job_id), _log_path(job_id)):
        if os.path.exists(p):
            os.remove(p)
    log.info("训练任务 #%d 已删除：%s", job_id, deleted)
    # 端侧那份（导出过的话）一起撤，不然端侧服务里还挂着一个没了来源的模型
    if job.get("edge"):
        remove_edge(job_id)
    return {"deleted": deleted}


# ── 停止 / 孤儿任务 ─────────────────────────────────────────────────────


def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except (ProcessLookupError, PermissionError, ValueError):
        return False


_SAVED_DIR_RE = re.compile(r"结果保存至\s+(\S+?)/?\s*$", re.MULTILINE)


def _recover_model(job: dict) -> str | None:
    """脚本没正常走完时，看看模型其实存好了没有。存好了返回模型的绝对路径。

    为什么要有：2026-09-23 第一次跑通网页训练，方案 A 已经训完存好，脚本却在
    收尾时卡死（等一个永远不退的 tail），「模型路径:」那两行永远没打出来。重启
    之后把它一律标成失败，等于把一个训好的模型扔了。

    先认脚本最后那两行（纯标注/带合成）；没有就认 train.py 自己打的「结果保存至
    <目录>」，拼出 ml_<模型>.pkl，**文件真在才算**。有带合成的就用带合成的，跟
    正常结束时的取法一致。
    """
    try:
        with open(_log_path(job["job_id"]), encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return None

    def _abs(p: str) -> str:
        return p if os.path.isabs(p) else os.path.join(config.REPO_ROOT, p)

    mp = parse_model_path(text)
    if mp and os.path.isfile(_abs(mp)):
        return _abs(mp)
    found = []
    for d in _SAVED_DIR_RE.findall(text):
        cand = _abs(os.path.join(d.rstrip("/"), f"ml_{job.get('model_type') or 'rf'}.pkl"))
        if os.path.isfile(cand):
            found.append(cand)
    if not found:
        return None
    syn = [p for p in found if "_syn" + os.sep in p or "_syn/" in p]
    return (syn or found)[-1]


def _finish_or_fail(job: dict, reason: str) -> None:
    """异常结束的收尾：模型其实存好了就按成功算，没有才标失败。"""
    mp = _recover_model(job)
    if mp is None:
        _mark_failed(job, reason)
        return
    job["status"] = STATUS_DONE
    job["model_path"] = mp
    job["model_version"] = job.get("tag") or f"{job.get('model_type')}_{job.get('created_at')}"
    job["metrics"] = _load_metrics(mp)
    job["error"] = None
    job["finished_at"] = int(time.time())
    _save(job)
    try:
        with open(_log_path(job["job_id"]), "a", encoding="utf-8") as f:
            f.write(f"\n▶ 模型已经存好了（{reason}，但不影响结果）：{os.path.relpath(mp, config.REPO_ROOT)}\n")
    except OSError:
        pass
    log.warning("训练任务 #%d %s，但模型已存好，按完成处理：%s", job["job_id"], reason, mp)


def _mark_failed(job: dict, reason: str) -> None:
    job["status"] = STATUS_FAILED
    job["error"] = reason
    job["finished_at"] = int(time.time())
    _save(job)
    try:
        with open(_log_path(job["job_id"]), "a", encoding="utf-8") as f:
            f.write(f"\n▶ {reason}\n")
    except OSError:
        pass


def cancel_job(job_id: int) -> dict | None:
    """停掉一个排队中/在跑的训练。任务不存在返回 None；已经结束了原样返回。

    整个进程组一起停：脚本会拉起一堆 python，「带合成」那一版还是后台 & 跑的，
    只停 bash 那一个的话孩子们照样在后台吃 CPU、往目录里写文件。先 TERM 给它
    收尾的机会，3 秒还没走再 KILL。
    """
    import signal

    job = get_job(job_id)
    if job is None:
        return None
    if job.get("status") not in (STATUS_QUEUED, STATUS_RUNNING):
        return job
    pid = job.get("pid")
    if _alive(pid):
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(int(pid), sig)
            except (ProcessLookupError, PermissionError):
                break
            for _ in range(30):
                if not _alive(pid):
                    break
                time.sleep(0.1)
            if not _alive(pid):
                break
    # 停之前模型已经存好了（比如方案 A 训完、脚本卡在收尾）：按完成算，别把训好
    # 的模型跟着扔了
    _finish_or_fail(job, "手动停止")
    log.info("训练任务 #%d 已手动停止", job_id)
    return job


def reconcile_orphans() -> list[int]:
    """服务启动时调：还标着「排队中/在跑」的任务，进程其实已经没了。

    训练是在服务进程里拉起来的，服务一重启（部署就会重启）它们就跟着没了，
    可任务文件里还写着 running——**永远不会变**，网页上一直「训练中」，删除
    按钮一直灰着（2026-09-23 就是这样，两版失败的调试任务怎么都删不掉）。
    """
    fixed: list[int] = []
    if not os.path.isdir(config.JOBS_DIR):
        return fixed
    for name in os.listdir(config.JOBS_DIR):
        if not name.endswith(".json"):
            continue
        try:
            job = get_job(int(name[:-5]))
        except ValueError:
            continue
        if not job or job.get("status") not in (STATUS_QUEUED, STATUS_RUNNING):
            continue
        if _alive(job.get("pid")):
            continue        # 真还活着（极少见：服务没随容器一起重启）就别碰
        _finish_or_fail(job, "训练服务重启了，这个任务当时还在跑，已经中断——重新提交就行")
        fixed.append(job["job_id"])
    if fixed:
        log.warning("启动时发现 %d 个中断的训练任务，已标成失败: %s", len(fixed), fixed)
    return fixed


# ── 导出到端侧 ───────────────────────────────────────────────────────────


def edge_export_inputs(model_path: str) -> tuple[str, str | None]:
    """从模型路径反推这次训练的预处理目录和 remap 配置。

    train_custom.sh 的产出约定（train.py 的 out_dir）：
        results/processed_<X>/<hz>hz_<remap名>[_syn]/<model>/ml_<model>.pkl
        data/processed_<X>/<hz>hz/{train,val,test}.npz
        configs/<remap名>.yaml
    留出集在 data 那边，remap 是 train.py 训练时套的那张表——导出脚本要用同一张
    表把留出集的标签对到模型的类别上。
    """
    rel = os.path.relpath(os.path.realpath(model_path), os.path.realpath(config.REPO_ROOT))
    parts = rel.split(os.sep)
    # ML / v2 DL：[..., "results", "processed_X", "20hz_v2", "cnn|rf|xgb", "dl_cnn_best.pt|ml_*.pkl"] (up=4)
    # v1 DL：[..., "results", "processed_X", "16hz_remap_y", "dl_cnn_best.pt"] (up=3)
    up = None
    for cand_up in (4, 3):
        if len(parts) >= cand_up and parts[-cand_up].startswith("processed_"):
            up = cand_up
            break
    if up is None:
        raise ValueError(f"模型路径不是 train_custom.sh / train_v2 的产出约定：{model_path}")
    # results/ 换成 data/（同级）；results_xxx 这种别的根目录一律退回 data/
    head = parts[:-(up + 1)] if parts[-(up + 1):-up] == ["results"] else []
    processed_dir = os.path.join(config.REPO_ROOT, *head, "data", parts[-up])
    hz_remap = parts[-(up - 1)]
    remap = None
    if "hz_" in hz_remap:
        stem = hz_remap.split("hz_", 1)[1]
        if stem.endswith("_syn"):
            stem = stem[:-4]
        cand = os.path.join(config.REPO_ROOT, "configs", f"{stem}.yaml")
        if os.path.exists(cand):
            remap = cand
    return processed_dir, remap


def export_edge(job_id: int) -> dict:
    """把这一版的随机森林导成端侧模型（调 algo_tinyml 的 export_train.py）。
    结果（端侧 F1 等）存进任务文件的 edge 字段。"""
    import subprocess
    import sys as _sys

    job = get_job(job_id)
    if job is None:
        raise FileNotFoundError(f"训练任务 #{job_id} 不存在")
    if job.get("status") != STATUS_DONE or not job.get("model_path"):
        raise JobBusy("这一版还没训完，没有模型可导")
    if (job.get("model_type") or "rf") not in ("rf", "cnn", "xgb"):
        raise JobBusy(f"端侧只收随机森林（rf）、XGBoost（xgb）和 1D-CNN（cnn），这一版是 {job.get('model_type')}")
    script = os.path.join(config.ALGO_TINYML_DIR, "service", "export_train.py")
    if not os.path.exists(script):
        raise FileNotFoundError(
            f"找不到 {script}。算法机上要有 algo_tinyml 仓库（ALGO_TINYML_DIR={config.ALGO_TINYML_DIR}）")
    processed_dir, remap = edge_export_inputs(job["model_path"])
    cmd = [_sys.executable, script, "--tag", model_tag(job_id), "--model", job["model_path"],
           "--processed-dir", processed_dir, "--imu-train", config.REPO_ROOT]
    if remap:
        cmd += ["--remap", remap]
    log.info("导出到端侧：%s", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=config.ALGO_TINYML_DIR, timeout=1800)
    tail = (r.stdout + "\n" + r.stderr)[-4000:]
    try:
        with open(_log_path(job_id), "a", encoding="utf-8") as f:
            f.write("\n▶ 导出到端侧\n" + r.stdout + r.stderr)
    except OSError:
        pass
    line = next((ln for ln in reversed(r.stdout.splitlines()) if ln.startswith("EXPORT_RESULT ")), None)
    if r.returncode != 0 or not line:
        raise RuntimeError(f"导出失败（退出码 {r.returncode}）：{tail}")
    result = json.loads(line[len("EXPORT_RESULT "):])
    # 让端侧服务把新模型挂上。挂不上不算导出失败——文件已经导好了，服务下次起来也会挂
    result["reloaded"], result["reload_error"] = reload_edge_service()
    job = get_job(job_id) or job
    job["edge"] = result
    _save(job)
    return result


def reload_edge_service() -> tuple[bool, str | None]:
    import urllib.error
    import urllib.request

    url = f"{config.EDGE_SERVICE_URL}/api/v1/label/reload"
    try:
        req = urllib.request.Request(url, data=b"{}", method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            data = json.loads(r.read() or b"{}")
        if data.get("ok"):
            return True, None
        return False, f"端侧服务 reload 失败：{data.get('error')} {data.get('errors') or ''}"
    except (urllib.error.URLError, OSError, ValueError) as e:
        return False, f"连不上端侧服务（{url}）：{e}"


def size_curve(job_id: int, trees: list[int] | None = None, depths: list[int] | None = None) -> dict:
    """体积曲线：rf 扫 棵数 × 深度（剪枝不重训，紧凑编码算 flash，留出集算每类 F1）；
    cnn 按 filters 预设算 int8 体积（这个要重训才有 F1）。结果存进任务的 size_curve。"""
    import subprocess
    import sys as _sys

    job = get_job(job_id)
    if job is None:
        raise FileNotFoundError(f"训练任务 #{job_id} 不存在")
    if job.get("status") != STATUS_DONE or not job.get("model_path"):
        raise JobBusy("这一版还没训完")
    if (job.get("model_type") or "rf") not in ("rf", "cnn"):
        raise JobBusy(f"体积曲线只支持 rf 和 cnn，这一版是 {job.get('model_type')}")
    script = os.path.join(config.ALGO_TINYML_DIR, "service", "size_curve.py")
    if not os.path.exists(script):
        raise FileNotFoundError(f"找不到 {script}（ALGO_TINYML_DIR={config.ALGO_TINYML_DIR}）")
    processed_dir, remap = edge_export_inputs(job["model_path"])
    cmd = [_sys.executable, script, "--model", job["model_path"], "--processed-dir", processed_dir,
           "--imu-train", config.REPO_ROOT]
    if remap:
        cmd += ["--remap", remap]
    if trees:
        cmd += ["--trees", ",".join(str(int(t)) for t in trees)]
    if depths:
        cmd += ["--depths", ",".join(str(int(d)) for d in depths)]
    log.info("体积曲线：%s", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=config.ALGO_TINYML_DIR, timeout=3600)
    try:
        with open(_log_path(job_id), "a", encoding="utf-8") as f:
            f.write("\n▶ 体积曲线\n" + r.stdout + r.stderr)
    except OSError:
        pass
    line = next((ln for ln in reversed(r.stdout.splitlines()) if ln.startswith("CURVE_RESULT ")), None)
    if r.returncode != 0 or not line:
        raise RuntimeError(f"体积曲线失败（退出码 {r.returncode}）：{(r.stdout + r.stderr)[-3000:]}")
    result = json.loads(line[len("CURVE_RESULT "):])
    result["computed_at"] = int(time.time())
    job = get_job(job_id) or job
    job["size_curve"] = result
    _save(job)
    return result


def edge_bundle(
    job_id: int,
    lib_only: bool = False,
    min_dur_s: float | None = None,
    min_conf: float | None = None,
    merge_gap_s: float | None = None,
) -> str:
    """把这一版的端侧包打成 zip（algo_tinyml export_train.py --bundle），返回 zip 路径。
    lib_only=True 是编译库版（保密，只有 .a + 头文件，不含源码）。
    支持传入实测调优后的后处理参数（min_dur_s / min_conf / merge_gap_s）直接编入固件包。"""
    import subprocess
    import sys as _sys

    job = get_job(job_id)
    if job is None:
        raise FileNotFoundError(f"训练任务 #{job_id} 不存在")
    if not job.get("edge"):
        raise FileNotFoundError("这一版还没导出到端侧")
    script = os.path.join(config.ALGO_TINYML_DIR, "service", "export_train.py")
    out_dir = os.path.join(config.JOBS_DIR, "bundles")
    os.makedirs(out_dir, exist_ok=True)
    zip_path = os.path.join(out_dir, f"edge_{model_tag(job_id)}{'_lib' if lib_only else ''}.zip")
    cmd = [_sys.executable, script, "--tag", model_tag(job_id), "--bundle", zip_path,
           *(["--lib-only"] if lib_only else [])]
    if min_dur_s is not None and min_dur_s >= 0:
        cmd += ["--min-dur-s", str(min_dur_s)]
    if min_conf is not None and min_conf >= 0:
        cmd += ["--min-conf", str(min_conf)]
    if merge_gap_s is not None and merge_gap_s > 0:
        cmd += ["--merge-gap-s", str(merge_gap_s)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=config.ALGO_TINYML_DIR, timeout=300)
    if r.returncode != 0 or not os.path.exists(zip_path):
        raise RuntimeError((r.stdout + r.stderr)[-2000:])
    return zip_path


def remove_edge(job_id: int) -> None:
    """删训练记录时把端侧那份也撤了。撤不掉不算错（algo_tinyml 不在这台机器上之类）。"""
    import subprocess
    import sys as _sys

    script = os.path.join(config.ALGO_TINYML_DIR, "service", "export_train.py")
    if not os.path.exists(script):
        return
    try:
        subprocess.run([_sys.executable, script, "--remove", "--tag", model_tag(job_id)],
                       capture_output=True, text=True, cwd=config.ALGO_TINYML_DIR, timeout=60)
    except Exception:  # noqa: BLE001
        log.exception("撤端侧模型 %s 失败", model_tag(job_id))


# ── 训练出来的模型登记进推理服务 ─────────────────────────────────────────


def model_tag(job_id: int) -> str:
    """训练出来的模型在推理服务里的名字。平台拿它对回训练记录。"""
    return f"train{job_id}"


def done_models() -> list[tuple[int, str, dict]]:
    """跑完了、模型文件也还在的那几版：(任务号, 模型路径, 说明)。"""
    out: list[tuple[int, str, dict]] = []
    if not os.path.isdir(config.JOBS_DIR):
        return out
    for name in sorted(os.listdir(config.JOBS_DIR)):
        if not name.endswith(".json") or not name[:-5].isdigit():
            continue
        job = get_job(int(name[:-5]))
        if not job or job.get("status") != STATUS_DONE:
            continue
        mp = job.get("model_path")
        if not mp or not os.path.isfile(mp):
            continue
        spec = job.get("dataset_spec") or {}
        out.append((job["job_id"], mp, {
            "job_id": job["job_id"],
            "dataset": spec.get("date"),
            "axes": int(spec.get("axes") or 6),
            # 训练用的采样率（不写就是 16）。设备调试页按它挑跟设备同采样率的那版
            "hz": float(spec.get("hz") or 16),
            "model_type": job.get("model_type") or "rf",
            "classes": (job.get("metrics") or {}).get("classes"),
            "macro_f1": (job.get("metrics") or {}).get("macro_f1"),
            "edge": (job.get("edge") or {}).get("edge"),
        }))
    return out
