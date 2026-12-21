"""
数据标注平台（label_infra）用的 AI 服务：推理 + 训练，跑在 imu_train 仓库里，
跟命令行用的是同一份代码——

  POST /api/v1/label/infer           同步。传 NAS 相对路径的 IMU CSV，走
                                      src/infer_csv_scratch.infer_file()，跟
                                      run_review_bins_all_days.sh 底层调的是同一个函数、
                                      同一套参数（模型/DEVICE_HZ/RESAMPLE_METHOD/TARGET_LABELS
                                      都从环境变量读，见 config.py），出来的片段跟
                                      infer_result_majority/ 下的 *_infer.json 一致
  POST /api/v1/label/infer_batch     一次传一批路径，进程池并行跑（几百个样本批量预标注用这个，
                                      一个请求就能把 CPU 吃满），逐个返回成功结果或错误信息
  POST /api/v1/label/train            提交训练任务，立刻返回 job_id，后台跑 train_custom.sh
  GET  /api/v1/label/train/{job_id}   轮询训练任务状态
  POST /api/v1/tooth/detect           牙齿/口腔照片 YOLO 检测（label_infra 牙齿识别页用），见 tooth.py
  GET  /api/v1/tooth/status
  /api/v1/skin/*                      皮肤评估：PM 规则（问答分/C值/S总分）、IMU 日统计扫描、
                                      ML 模型 A/B，见 skin.py
  GET  /health

启动：  bash label_service/run.sh   （或者直接 uvicorn label_service.app:app --port 8383）
"""

import asyncio
import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from label_service import config, jobs, pool, postprocess, skin, skin_explain, skin_ml, tooth
from label_service import queue as infer_queue
from label_service.logging_setup import setup_logging

setup_logging()
log = logging.getLogger("label_service")

sys.path.insert(0, os.path.join(config.REPO_ROOT, "src"))
from label_service.model_loader import load_model_bundle  # noqa: E402
from label_service.registry import DEFAULT_TAG, registry  # noqa: E402

_bundle: dict = {}      # 主进程只留元数据（health 用），真正推理在 pool 的 worker 进程里
_pool = None

# 这个 API 进程**永远不跑模型**：推理在 worker 进程里（pool 自己会设 INFER_FORCE_CPU
# 走 CPU），训练是子进程。但启动时和首次用到某个模型时（registry.get）都会
# load_model_bundle 一下只为读元数据，默认会挑 CUDA 并把权重搬上显存，父进程
# 从此常驻一个 ~500MB 的 CUDA context，权重下一行就 pop 了，纯属白占
# （2026-11-23 实测 nvidia-smi 里就这一个 python 占着 500MiB，释放后整卡 18MiB）。
# 训练子进程需要 GPU，jobs.py 起子进程时会把这一项从环境里去掉
os.environ["INFER_FORCE_CPU"] = "1"


def _warm_skin_ml():
    try:
        skin_ml.models()
    except Exception:  # noqa: BLE001 —— 预热失败不影响服务，用到时再报
        log.exception("皮肤 ML 模型预热失败")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pool
    model_path = config.resolve_model_path()
    _bundle.update(load_model_bundle(model_path))
    _bundle["model_path"] = model_path
    _bundle.pop("model", None)
    log.info("启动 模型=%s classes=%s model_hz=%s device_hz=%s resample=%s target_labels=%s nas_root=%s "
             "infer_workers=%s log_dir=%s", model_path, _bundle["classes"], _bundle["hz"], config.DEVICE_HZ,
             config.RESAMPLE_METHOD, config.TARGET_LABELS, config.NAS_ROOT, config.INFER_WORKERS, config.LOG_DIR)
    missing = [t for t in config.target_labels_for(_bundle["classes"]) if t not in _bundle["classes"]]
    if missing:
        log.warning("TARGET_LABELS 里这些类别模型没有: %s  模型类别: %s", missing, _bundle["classes"])
    _pool = pool.create_pool(model_path)
    # 默认模型登记进注册表，**同一个 pool、同一份 bundle**，不是再建一份。
    # 另建一份的话默认模型会有两个进程池，内存翻倍，而且 model/switch
    # 只换得掉其中一个
    registry.set_default(model_path, _bundle, _pool)
    registry.load_extra(config.EXTRA_MODELS)
    for _etag, _epath in [
        ("edge_m2m_16s_3ax_mlgate_d48", "/app/results/m2m_16s_bundles/edge_m2m_16s_3ax_mlgate_d48.pt"),
        ("edge_m2m_16s_3ax_mlgate_d32", "/app/results/m2m_16s_bundles/edge_m2m_16s_3ax_mlgate_d32.pt"),
        ("edge_m2m_16s_3ax_ssl_best", "/app/results/m2m_16s_bundles/edge_m2m_16s_3ax_ssl_best.pt"),
        ("edge_m2m_16s_3ax_ssl_d32", "/app/results/m2m_16s_bundles/edge_m2m_16s_3ax_ssl_d32.pt"),
        ("srv_m2m_16s_6ax_ens", "/app/results/m2m_16s_bundles/srv_m2m_16s_6ax_ens.pt"),
        ("srv_m2m_16s_6ax_mstcnpp", "/app/results/m2m_16s_bundles/srv_m2m_16s_6ax_mstcnpp.pt"),
        ("edge_tiny_mstcn_s_50hz_3ax_kd103", "/app/results/edge_kd_50hz_3ax_tiny_mstcn_s_2cls_kd103_clean/dl_cnn_best.pt"),
        ("edge_tiny_mstcn_s_6ax_kd103", "/app/results/edge_kd_25hz_6ax_tiny_mstcn_s_2cls_kd103_clean/dl_cnn_best.pt"),
        ("edge_tiny_mstcn_s_2cls_kd103", "/app/results/edge_kd_25hz_3ax_tiny_mstcn_s_2cls_kd103_clean/dl_cnn_best.pt"),
        ("edge_tiny_mstcn_s_2cls_run_hnm", "/app/results/edge_kd_25hz_3ax_tiny_mstcn_s_2cls_run_hnm/dl_cnn_best.pt"),
        ("edge_tiny_mstcn_s_2cls_hnm", "/app/results/edge_kd_25hz_3ax_tiny_mstcn_s_2cls_clean_hnm/dl_cnn_best.pt"),
        ("edge_tiny_mstcn_s_4cls", "/app/results/edge_kd_25hz_3ax_tiny_mstcn_s_4cls/dl_cnn_best.pt"),
        ("edge_tiny_mstcn_s_4cls_s050", "/app/results/edge_kd_25hz_3ax_tiny_mstcn_s_4cls_s050/dl_cnn_best.pt"),
        ("edge_tiny_mstcn_l", "/app/results/edge_kd_25hz_3ax_tiny_mstcn_pro_all/dl_cnn_best.pt"),
        ("edge_tiny_mstcn_s", "/app/results/edge_kd_25hz_3ax_tiny_mstcn/dl_cnn_best.pt"),
        ("edge_tiny_mstcn_n", "/app/results/edge_kd_25hz_3ax_tiny_mstcn_n/dl_cnn_best.pt"),
        ("train110", "/app/results/processed_pool_blw_core_50hz__job110/50hz_v2/asformer/dl_cnn_best.pt"),
    ]:
        if os.path.exists(_epath):
            registry.register(_etag, _epath)
    infer_queue.setup(config.INFER_WORKERS, config.INFER_RESERVE)
    # 上次服务停的时候还在跑的训练，进程已经跟着没了。不收拾的话它们永远
    # 「训练中」，网页上删不掉也停不了
    jobs.reconcile_orphans()
    # 训练出来的每一版都登记进来（不加载，第一次用到才加载），平台「版本」
    # 下拉里就能直接选——不用改配置重启，也不用「启用」把默认模型换掉
    _register_trained()
    # 皮肤 ML 模型提前读好（读不出来要用合成数据重训一份，几十秒），放后台不挡启动
    import threading

    threading.Thread(target=_warm_skin_ml, daemon=True).start()
    yield
    log.info("关闭")
    registry.shutdown()
    _pool.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="imu_train label_service", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_path": _bundle.get("model_path"),
        "classes": _bundle.get("classes"),
        "model_hz": _bundle.get("hz"),
        "device_hz": config.DEVICE_HZ,
        "resample_method": config.RESAMPLE_METHOD,
        "target_labels": config.target_labels_for(_bundle.get("classes")),
        "nas_root": config.NAS_ROOT,
        "infer_workers": config.INFER_WORKERS,
        "tooth": tooth.status(),
        "skin_ml": skin.ml_status(),
    }


# ── /infer ──────────────────────────────────────────────────────────────

class InferRequest(BaseModel):
    path: str = Field(..., description="NAS_ROOT 下的相对路径，指向一份 IMU CSV")
    sample_id: int | None = Field(None, description="label_infra 的 sample.id，仅用于回显关联")
    mode: Literal["raw", "stable", "viterbi",
                  "stable_noshake", "viterbi_noshake", "viterbi_precise", "viterbi_strict"] = Field(
        "raw", description="raw=调试版（模型逐窗口原始输出）；stable=稳定版（滞回+间隙合并+过滤）；viterbi=稳定版 v2（动态规划解码）；**_noshake 后缀**=同样的解码但不让抓挠吞并甩身体，用来并排对比那条规则值不值；viterbi_precise=精准版：同 v2 的片段，起止先校正系统偏差、再按抓挠节律能量对齐（见 postprocess.py）；viterbi_strict=抓挠严格：同 v2 的解码，抓挠的平均概率 / 陀螺仪 / 节律门槛收紧，少报不是抓挠的")
    device_hz: float | None = Field(None, description="这份 CSV 的实际采样率。不传就用全局 DEVICE_HZ——但两者并存：8-11 之前的数据采集端就已经降到 16Hz 存了，8-11 起才是 50Hz 原始流，按错的频率跑重采样和特征窗口全错，所以调用方知道就传上来")
    model: str | None = Field(None, description="模型标签（GET /api/v1/label/models 里的 tag）。"
                                                "不传 = 默认模型，行为跟以前一样")
    mine_neg: bool = Field(True, description="模型判成负例类别（进食/饮水/嗅闻/啃…）的片段是否输出成候选。"
                                             "web 上补负例标注要开；端侧不需要这些，传 false")


class Segment(BaseModel):
    start_ts: str
    end_ts: str
    conf_max: float
    conf_mean: float
    n_windows: int
    spec: float | None = None   # 陀螺仪 4–8 Hz 能量占比（稳定版才有）


class WindowOut(BaseModel):
    ts: str | None
    label: str
    conf: float
    probs: dict[str, float]
    spec: float | None = None


class Candidate(Segment):
    # low_conf=模型低置信 / spectral=频谱像抓挠但模型没判 / grooming=姿态像舔啃 / model_neg=模型判成负例类别（mining.py）/
    # eating、drinking=姿态段按节律像进食、饮水 / barking=一串孤立冲击像吠叫（见 behaviors.py）
    reason: str
    # 这条候选是哪个类别的。不给 = 抓挠（老调用方的约定）；疑似舔/啃候选给「舔身体」，
    # 平台按它去找标签、按它显示，确认时人还能改成别的（比如「啃身体」或带部位的标签）
    label: str | None = None
    tilt_deg: float | None = None   # grooming 才有：头偏离平时姿态多少度


class InferResponse(BaseModel):
    sample_id: int | None
    path: str
    mode: str = "raw"
    # 疑似抓挠候选（稳定版/v2 才有）：不进正式片段，给人工审核找漏检
    candidates: list[Candidate] = []
    # 掉数据的时间段（六轴全 0 / MISSING）：这段没有真实数据，已经从 segments 和
    # candidates 里抠掉了，调用方拿它去扣有效佩戴时长、以及排除出训练集
    missing: list[dict] = []
    missing_seconds: float = 0.0
    model_path: str
    classes: list[str]
    n_windows: int
    windows: list[WindowOut]
    segments: dict[str, list[Segment]]   # {label: [片段]}，跟 *_infer.json 的 scratch_segments 一致


def _resolve_nas_path(relative_path: str) -> str:
    if os.path.isabs(relative_path) or ".." in relative_path.split("/"):
        raise HTTPException(422, f"非法路径（必须是 NAS_ROOT 下的相对路径）: {relative_path}")
    full = os.path.join(config.NAS_ROOT, relative_path)
    if not os.path.isfile(full):
        raise HTTPException(422, f"文件不存在: {full}")
    return full


def _stable_params() -> postprocess.StableParams:
    return postprocess.StableParams(
        event_labels=tuple(config.STABLE_EVENT_LABELS),
        smooth_windows=config.STABLE_SMOOTH_WINDOWS,
        min_state_s=config.STABLE_MIN_STATE_S,
        event_enter=config.STABLE_EVENT_ENTER,
        event_stay=config.STABLE_EVENT_STAY,
        event_gap_s=config.STABLE_EVENT_GAP_S,
        shake_absorb_s=config.STABLE_SHAKE_ABSORB_S,
        event_min_windows=config.STABLE_EVENT_MIN_WINDOWS,
        event_min_mean=config.STABLE_EVENT_MIN_MEAN,
        event_single_conf=config.STABLE_EVENT_SINGLE_CONF,
        spectral_min=config.STABLE_SPECTRAL_MIN,
        gyro_std_min=config.STABLE_GYRO_STD_MIN,
        missing_max=config.STABLE_MISSING_MAX,
        amag_min=config.STABLE_AMAG_MIN,
        amag_max=config.STABLE_AMAG_MAX,
        acc_rhythm_min=config.STABLE_ACC_RHYTHM_MIN,
        strict_scratch_min_mean=config.STABLE_STRICT_SCRATCH_MIN_MEAN,
        strict_gyro_std_min=config.STABLE_STRICT_GYRO_STD_MIN,
        strict_acc_rhythm_min=config.STABLE_STRICT_ACC_RHYTHM_MIN,
        viterbi_switch=config.STABLE_VITERBI_SWITCH,
        notworn_min_s=config.STABLE_NOTWORN_MIN_S,
        cand_enter=config.CAND_ENTER,
        cand_stay=config.CAND_STAY,
        cand_min_windows=config.CAND_MIN_WINDOWS,
        cand_min_mean=config.CAND_MIN_MEAN,
        cand_spec_min=config.CAND_SPEC_MIN,
        cand_max=config.CAND_MAX,
        refine_margin_s=config.REFINE_MARGIN_S,
        refine_ratio=config.REFINE_RATIO,
    )


async def _infer_in_pool(full_path: str, mode: str = "raw", priority: str = infer_queue.PRIORITY_BATCH,
                         device_hz: float | None = None,
                         bundle: dict | None = None, pool_obj=None, mine_neg: bool = True) -> dict:
    """bundle/pool 不传 = 默认模型，跟以前完全一样。

    **几何必须跟着模型走**（window_s / stride_s / label_mode 都从 bundle 读）。
    用默认模型的几何去给另一个模型的窗口做后处理**不会报错**，只会让片段的
    时间戳整体偏掉——而偏掉的片段看起来完全正常。
    """
    b = bundle if bundle is not None else _bundle
    px = pool_obj if pool_obj is not None else _pool
    loop = asyncio.get_running_loop()
    t0 = time.time()
    try:
        # 批量的要抢槽位排队，交互式的直接进（见 queue.py）
        async with infer_queue.slot(priority):
            result = await loop.run_in_executor(px, pool._infer_one, full_path, device_hz)
    except Exception:
        log.exception("推理失败 %s (%.1fs)", full_path, time.time() - t0)
        raise
    envelope = result.pop("envelope", None)
    # 掉数据（六轴全 0 / 空值）的精确时间段，worker 里按原始样本时间轴算出来的。
    # 以前只用"窗口缺数据比例 ≥ 0.5"推，掉线时采集端写的占位行只有 25Hz，比例被
    # 稀释到 0.5 以下就漏了（短掉线更是永远凑不够半个窗口），全 0 段又冒出预测。
    missing_holes = result.pop("missing_holes", None) or []
    grooming_cands = result.pop("grooming", None) or []
    result["candidates"] = []
    # 掉数据的时间段（六轴全 0 / MISSING）。这些窗口模型照样会给一个类别，但那
    # 是凭空来的：既不该算进有效佩戴，也不该进训练集，更不能变成一段"睡觉"。
    # 三个版本都挖——调试版是拿来看模型说了什么的，同样不该被这种段污染。
    geom_all = (b["window_s"], b["stride_s"], b["label_mode"])
    holes = missing_holes or postprocess.missing_spans(
        result["windows"], *geom_all, config.MISSING_MIN_RATIO)
    result["missing"] = [
        {"start_ts": postprocess._fmt_ts(a), "end_ts": postprocess._fmt_ts(b),
         "seconds": round((b - a).total_seconds(), 1)}
        for a, b in holes
    ]
    result["missing_seconds"] = round(sum(m["seconds"] for m in result["missing"]), 1)
    # **别写死成 ("stable", "viterbi")**：加了 _noshake 之后漏在这里的话，
    # 那两个版本会静默退化成"调试版"——一堆碎片段，而错误看起来像模型变差了
    if mode != "raw" and not b.get("m2m_16s"):  # noqa: SIM102 - M2M-16s 已做原生滞回解码，不叠加2s/4s滑窗后处理
        # 同一次推理的逐窗口结果做后处理，模型不用再跑一遍
        params = _stable_params()
        geom = (b["window_s"], b["stride_s"], b["label_mode"])
        result["segments"] = postprocess.stabilize(
            result["windows"], b["classes"], config.target_labels_for(b["classes"]), *geom, params, algo=mode,
        )
        cands = postprocess.scratch_candidates(result["windows"], result["segments"], *geom, params)
        # 按置信度从高到低裁到上限。裁掉多少要记下来——一小时几百条人根本审不过来，
        # 但也不能让人以为"就这么点"，日志里说清楚
        if len(cands) > config.CAND_MAX:
            log.info("疑似抓挠候选 %d 条，只保留置信度最高的 %d 条（%s）",
                     len(cands), config.CAND_MAX, os.path.basename(full_path))
            cands = cands[: config.CAND_MAX]
        result["candidates"] = cands
        if postprocess.is_precise(mode):
            # 精准版：不用老的边界微调（它按总能量找，起点会被抓之前的动作带早），换成平移 + 3–9 Hz 能量对齐
            for lab in list(result["segments"]):
                if postprocess.is_event_for_precise(lab):
                    postprocess.precise_boundaries(result["segments"].get(lab) or [], envelope,
                                                   postprocess.precise_bias(lab, *geom), params)
            postprocess.precise_boundaries(result["candidates"], envelope, postprocess.precise_bias("抓挠", *geom), params)
        elif config.REFINE_ENABLED:
            # 按前缀认：拆了二级之后类别叫「抓挠-头颈耳」，只认精确相等的话
            # 这些段就没人给它对齐边界了
            for lab in list(result["segments"]):
                if any(lab == e or lab.startswith(e + "-") for e in config.STABLE_EVENT_LABELS):
                    postprocess.refine_boundaries(result["segments"].get(lab) or [], envelope, params)
            postprocess.refine_boundaries(result["candidates"], envelope, params)
        # 疑似舔/啃：加在边界微调**之后**——那一步是拿陀螺仪能量把抓挠边界对齐的，
        # 对姿态类候选没意义。跟抓挠（正式片段 + 疑似抓挠）重叠的去掉：抓挠时
        # 头也会歪过去，姿态判据会把它当成理毛，而那段已经有人在看了
        if grooming_cands:
            from label_service import grooming as _grooming
            # 抓挠（含拆了二级的那些）已经占掉的时间：舔/啃候选不要再重复给
            scratch_head = config.STABLE_EVENT_LABELS[0] if config.STABLE_EVENT_LABELS else "抓挠"
            taken = [seg for lab, segs in result["segments"].items()
                     if lab == scratch_head or lab.startswith(scratch_head + "-")
                     for seg in (segs or [])] + list(result["candidates"])
            gc = _grooming.drop_overlapping(grooming_cands, taken)
            # 上限**按类别各算**：舔 / 进食 / 饮水 / 吠叫混在一起裁的话，分数高的那一类
            # 会把别的类挤没（吠叫的分跟姿态段不是一个尺子）
            kept: list[dict] = []
            for lab in dict.fromkeys(c.get("label") for c in gc):
                one = [c for c in gc if c.get("label") == lab]
                if len(one) > config.GROOM_MAX:
                    log.info("疑似%s候选 %d 条，只保留分最高的 %d 条（%s）",
                             lab, len(one), config.GROOM_MAX, os.path.basename(full_path))
                    one = sorted(one, key=lambda c: c.get("conf_mean") or 0, reverse=True)[: config.GROOM_MAX]
                kept += one
            result["candidates"] = result["candidates"] + kept
        # 负例挖掘：模型单独训了进食 / 饮水 / 嗅闻…这些类别的话，它们的片段挪成候选（见 mining.py）。
        # mine_neg=False：既不进候选，也不留在正式片段里（平台会把它当 AI 标注入），
        # 那段时间并进「活动」——跟 mining 打开时草稿里的写法一致。端侧只要抓挠/活动这些
        if mine_neg:
            from label_service import mining as _mining
            # 若当前 ML 模型已单独训练了进食/饮水/舔/啃等类别，过滤掉同类的低精度启发式规则候选
            ml_neg_covered = {c for c in b["classes"] if c in config.MINE_LABELS}
            if ml_neg_covered:
                _alias_drop = set(ml_neg_covered)
                if "舔" in ml_neg_covered:
                    _alias_drop.add("舔身体")
                if "啃" in ml_neg_covered:
                    _alias_drop.add("啃身体")
                if "蹭" in ml_neg_covered:
                    _alias_drop.add("蹭擦身体")
                result["candidates"] = [
                    c for c in result["candidates"]
                    if not (c.get("label") in _alias_drop and c.get("reason") not in ("model_neg", "model_neg_vote"))
                ]
            result["segments"], mined = _mining.mine_negatives(
                result["segments"], result["candidates"], b["classes"], config.MINE_LABELS,
                config.MINE_MERGE_TO, config.MINE_MAX, min_mean=config.MINE_MIN_MEAN,
                gap_s=config.MINE_GAP_S, min_s=config.MINE_MIN_S)
            # 双架构异构投票复核：仅在配置了 MINE_VOTE_MODEL 且与主模型不同时启用
            vote_tag = (config.MINE_VOTE_MODEL or "").strip()
            if mined and vote_tag and vote_tag != (b.get("version") or ""):
                try:
                    vb, vpool = registry.get(registry.resolve_tag(vote_tag))
                    vres = await loop.run_in_executor(vpool, pool._infer_one, full_path, device_hz)
                    before_n = len(mined)
                    mined = _mining.vote_filter_mined(
                        mined, vres.get("segments") or {},
                        high_conf=config.MINE_HIGH_CONF,
                        vote_min_conf=config.MINE_VOTE_MIN_CONF,
                    )
                    log.info("负例双模型投票[%s]: %d -> %d 条 (%s)",
                             vote_tag, before_n, len(mined), os.path.basename(full_path))
                except Exception as _ve:
                    log.warning("负例投票模型 %s 复核跳过: %s", vote_tag, _ve)
            if mined:
                result["candidates"] = result["candidates"] + mined
        # 6 轴抓挠纯起止精修（不删片段，只修 4s 滑窗头尾虚胖，即使物理门控关闭也生效）
        if getattr(config, "SCRATCH_BOUNDARY_REFINE", True) and int(b.get("axes") or 6) >= 6 and not str(b.get("model_path") or "").endswith("ml_rf.pkl"):
            if any("抓挠" in str(k) and v for k, v in (result.get("segments") or {}).items()):
                try:
                    from label_service import mining as _mining_ref
                    result["segments"], n_ref = _mining_ref.refine_scratch_boundaries(result["segments"], full_path)
                except Exception as _re:
                    log.warning("6轴抓挠起止精修跳过: %s", _re)
        # 进食 / 饮水物理能量底线（拦掉静止微动误判的假进食/假饮水）
        if getattr(config, "EAT_DRINK_ENERGY_FLOOR", True) and any(k in ("进食", "饮水") and v for k, v in (result.get("segments") or {}).items()):
            try:
                from label_service import mining as _mining_ed
                result["segments"], _n_ed = _mining_ed.filter_eat_drink_low_energy(result["segments"], full_path)
            except Exception as _ede:
                log.warning("进食/饮水能量底线过滤跳过: %s", _ede)
        # 6 轴物理步频+陀螺抓挠门控（仅 6 轴 DL 模型生效）：过滤行走/快走/跑/蹦跳造成的抓挠误报
        if config.SCRATCH_PHYS_GATE and int(b.get("axes") or 6) >= 6 and not str(b.get("model_path") or "").endswith("ml_rf.pkl"):
            has_sc_phys = any("抓挠" in str(k) and v for k, v in (result.get("segments") or {}).items())
            if has_sc_phys:
                try:
                    from label_service import mining as _mining_phys
                    _lg = _mining_phys.load_live_gate_for_file(full_path) or {}
                    result["segments"], n_phys_rej = _mining_phys.phys_filter_scratches(
                        result["segments"],
                        full_path,
                        enabled=bool(_lg.get("enabled", True)),
                        max_walk_acc=float(_lg.get("max_walk_acc", config.SCRATCH_MAX_WALK_ACC)),
                        min_sc_gyro=float(_lg.get("min_sc_gyro", config.SCRATCH_MIN_SC_GYRO)),
                        min_dom_gyro_hz=float(_lg.get("min_dom_gyro_hz", config.SCRATCH_MIN_DOM_GYRO_HZ)),
                        min_acc_rms=float(_lg.get("min_acc_rms", config.SCRATCH_MIN_ACC_RMS)),
                        min_gyro_rms=float(_lg.get("min_gyro_rms", config.SCRATCH_MIN_GYRO_RMS)),
                        walk_band_hi=float(_lg.get("walk_band_hi", 3.2)),
                        spec_logic=str(_lg.get("spec_logic", "or")),
                        trim_split=bool(_lg.get("trim_split", True)),
                        max_dur_s=float(_lg.get("max_dur_s", 120.0)),
                        merge_to=config.MINE_MERGE_TO,
                    )
                    if n_phys_rej:
                        log.info("6轴物理门控[%s]过滤 %d 条 (%s)", _lg.get("_size_group", "env"), n_phys_rej, os.path.basename(full_path))
                except Exception as _pe:
                    log.warning("6轴物理步频门控跳过: %s", _pe)
        # 抓挠双模参考（ml_rf.pkl 交叉校验）：仅主模型非 ml_rf 时执行，影棚极低 RF 概率片段自动降级到候选
        if config.SCRATCH_RF_CHECK and (b.get("version") or "") and not str(b.get("model_path") or "").endswith("ml_rf.pkl"):
            has_scratch = any("抓挠" in str(k) and v for k, v in (result.get("segments") or {}).items())
            if has_scratch:
                try:
                    from label_service import mining as _mining_rf
                    rf_b, rf_pool = registry.get(None)
                    rf_res = await loop.run_in_executor(rf_pool, pool._infer_one, full_path, device_hz)
                    is_yp = "yingpeng" in full_path.lower()
                    result["segments"], demoted_sc = _mining_rf.rf_cross_check_scratches(
                        result["segments"],
                        rf_res.get("segments") or {},
                        rf_res.get("windows") or [],
                        is_yingpeng=is_yp,
                        demote_thr=config.SCRATCH_RF_DEMOTE_THR,
                    )
                    if demoted_sc:
                        result["candidates"] = result["candidates"] + demoted_sc
                        log.info("影棚抓挠 RF 交叉校验降级 %d 条至待审 (%s)", len(demoted_sc), os.path.basename(full_path))
                except Exception as _rfe:
                    log.warning("ml_rf 抓挠交叉校验跳过: %s", _rfe)
        else:
            from label_service import mining as _mining
            result["segments"] = _mining.strip_negatives(
                result["segments"], b["classes"], config.MINE_LABELS, config.MINE_MERGE_TO)
    if holes:
        result["segments"] = {k: postprocess.drop_missing(v, holes) for k, v in result["segments"].items()}
        result["candidates"] = postprocess.drop_missing(result["candidates"], holes)
    result["mode"] = mode
    counts = {k: len(v) for k, v in result["segments"].items() if v}
    log.info("推理完成[%s] %s  %.1fs  windows=%d  segments=%s  candidates=%d  掉数据=%.0fs", mode,
             os.path.relpath(full_path, config.NAS_ROOT), time.time() - t0, result["n_windows"], counts,
             len(result["candidates"]), result["missing_seconds"])
    return result


def _pick_model(tag: str | None):
    """标签 → (bundle, pool)。不认识的标签 **422**，不退回默认模型。

    退回默认的话，结果存进库里标着 acc3、内容却是默认模型跑的，
    而这件事没有任何迹象——模型对比里混进一个冒名顶替的，比报错糟得多。
    """
    try:
        resolved = registry.resolve_tag(tag)
    except KeyError as e:
        raise HTTPException(422, str(e)) from e
    try:
        return registry.get(resolved)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"模型 {resolved} 加载失败: {type(e).__name__}: {e}") from e


@app.get("/api/v1/label/models")
async def list_models():
    """挂着哪些模型。平台的「版本」下拉靠它——列出来而不是写死，
    换了模型界面上要能看到新的那个。"""
    return {"models": registry.describe(), "default": DEFAULT_TAG}


@app.post("/api/v1/label/infer", response_model=InferResponse)
async def infer(req: InferRequest):
    full_path = _resolve_nas_path(req.path)
    b, px = _pick_model(req.model)
    try:
        result = await _infer_in_pool(full_path, req.mode, infer_queue.PRIORITY_INTERACTIVE,
                                      req.device_hz, bundle=b, pool_obj=px, mine_neg=req.mine_neg)
    except Exception as e:  # noqa: BLE001 把底层错误原样带给调用方，方便排查
        raise HTTPException(500, f"推理失败: {type(e).__name__}: {e}") from e
    return InferResponse(
        sample_id=req.sample_id, path=req.path, model_path=b["model_path"],
        classes=b["classes"], **result,
    )


class InferSamplesRequest(BaseModel):
    """浏览器直连设备（平台「设备调试」页）收到的原始采样，直接送来跑模型，跟板子的识别结果对比"""
    t_ms: list[int] = Field(..., min_length=2, max_length=60_000, description="每个样本的设备时间戳（Unix 毫秒）")
    acc: list[list[float]] = Field(..., description="[[ax, ay, az], ...]，单位 g（跟采集 CSV 一样）")
    gyro: list[list[float]] | None = Field(None, description="[[gx, gy, gz], ...] °/s；没有（项圈只有加速度）就不传，按 0")
    hz: float = Field(..., gt=0, description="这批数据的采样率（项圈 31.25）")
    mode: Literal["raw", "stable", "viterbi", "stable_noshake", "viterbi_noshake", "viterbi_precise",
                  "viterbi_strict"] = "raw"
    model: str | None = None


def _write_samples_csv(req: "InferSamplesRequest") -> str:
    """写成跟采集 CSV 同样的列，走同一条推理链。时间戳写 UTC 的「墙上时间」，回来再按 UTC 换回毫秒——
    不经过任何本地时区，容器和浏览器时区不一样也对得上"""
    import csv as _csv
    import tempfile
    from datetime import datetime as _dt, timezone as _tz

    n = len(req.t_ms)
    if len(req.acc) != n or (req.gyro is not None and len(req.gyro) != n):
        raise HTTPException(422, "t_ms / acc / gyro 长度不一样")
    fd, path = tempfile.mkstemp(prefix="devdebug_", suffix=".csv")
    with os.fdopen(fd, "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["timestamp", "acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"])
        for i, t in enumerate(req.t_ms):
            ts = _dt.fromtimestamp(t / 1000, _tz.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            a = req.acc[i]
            g = req.gyro[i] if req.gyro is not None else (0.0, 0.0, 0.0)
            w.writerow([ts, a[0], a[1], a[2], g[0], g[1], g[2]])
    return path


def _utc_str_to_ms(s: str | None) -> int | None:
    if not s:
        return None
    from datetime import datetime as _dt, timezone as _tz
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return int(_dt.strptime(s, fmt).replace(tzinfo=_tz.utc).timestamp() * 1000)
        except ValueError:
            continue
    return None


@app.post("/api/v1/label/infer_samples")
async def infer_samples(req: InferSamplesRequest):
    """一段原始采样直接跑模型（不经过 NAS 上的 CSV）。返回跟 /infer 一样的 windows / segments，
    另外每个窗口、片段多带一个 *_ms（Unix 毫秒），前端直接跟板子的 0x07 / 0x09 时间对齐"""
    b, px = _pick_model(req.model)
    path = _write_samples_csv(req)
    try:
        result = await _infer_in_pool(path, req.mode, infer_queue.PRIORITY_INTERACTIVE, req.hz, bundle=b, pool_obj=px)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"推理失败: {type(e).__name__}: {e}") from e
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    for w in result.get("windows") or []:
        w["ts_ms"] = _utc_str_to_ms(w.get("ts"))
    # 设备调试 infer_samples 同步适配 SC7U22 门限（与板子 libpetbehavior.a / 8900 端侧对齐，不影响离线 /infer）
    _wins = result.get("windows") or []
    _cls_list = b.get("classes") or []
    if _wins and "未佩戴" in _cls_list and str(b.get("model_path", "")).endswith(".pt"):
        import numpy as _np
        _rest = "静止/休息" if "静止/休息" in _cls_list else ("睡觉" if "睡觉" in _cls_list else None)
        _t = _np.asarray(req.t_ms, dtype=_np.float64)
        _mag = _np.linalg.norm(_np.asarray(req.acc, dtype=_np.float64), axis=1)
        _win_ms = float(b.get("window_s") or 4.0) * 1000.0
        for _w in _wins:
            _ts0 = _w.get("ts_ms")
            if _ts0 is None:
                continue
            _i0 = int(_np.searchsorted(_t, _ts0, side="left"))
            _i1 = int(_np.searchsorted(_t, _ts0 + _win_ms, side="right"))
            _seg = _mag[_i0:_i1]
            if len(_seg) < 2:
                continue
            _sd = float(_np.std(_seg))
            if _sd < 0.0030:
                _w["label"] = "未佩戴"
                _w["conf"] = 1.0
            elif _sd < 0.0150 and _rest is not None:
                _w["label"] = _rest
                _w["conf"] = 1.0
    for segs in (result.get("segments") or {}).values():
        for sg in segs:
            sg["start_ms"] = _utc_str_to_ms(sg.get("start_ts"))
            sg["end_ms"] = _utc_str_to_ms(sg.get("end_ts"))
    return {"model_path": b["model_path"], "classes": b["classes"], "hz_model": b.get("hz"),
            "window_s": b.get("window_s"), "stride_s": b.get("stride_s"), "mode": req.mode,
            "n_windows": len(result.get("windows") or []),
            "windows": result.get("windows") or [], "segments": result.get("segments") or {},
            "missing": result.get("missing") or []}


class InferBatchItem(BaseModel):
    path: str
    sample_id: int | None = None
    device_hz: float | None = Field(None, description="这份 CSV 的实际采样率。不传就用全局 DEVICE_HZ——但两者并存：8-11 之前的数据采集端就已经降到 16Hz 存了，8-11 起才是 50Hz 原始流，按错的频率跑重采样和特征窗口全错，所以调用方知道就传上来")


class InferBatchRequest(BaseModel):
    items: list[InferBatchItem] = Field(..., min_length=1)
    mode: Literal["raw", "stable", "viterbi",
                  "stable_noshake", "viterbi_noshake", "viterbi_precise", "viterbi_strict"] = "raw"
    model: str | None = Field(None, description="模型标签（GET /api/v1/label/models 里的 tag）。"
                                                "不传 = 默认模型，行为跟以前一样")
    mine_neg: bool = Field(True, description="模型判成负例类别的片段是否输出成候选，见 /infer")


class InferBatchResult(BaseModel):
    sample_id: int | None
    path: str
    ok: bool
    error: str | None = None
    result: InferResponse | None = None


@app.get("/api/v1/label/queue")
async def queue_status():
    """当前排队情况：几个在算、几个在等、平均一个文件多久、预计多久消化完。"""
    return infer_queue.stats()


@app.post("/api/v1/label/infer_batch", response_model=list[InferBatchResult])
async def infer_batch(req: InferBatchRequest):
    """一批文件同时丢进进程池并行跑，单个文件失败不影响其它的，逐项带回
    ok/error。几百个样本一次发一个请求就行，不用调用方自己控制并发。"""
    log.info("批量推理开始 %d 个  队列=%s", len(req.items), infer_queue.stats())
    t0 = time.time()
    b, px = _pick_model(req.model)      # 一批共用一个模型，解析一次就够
    async def _one(item: InferBatchItem) -> InferBatchResult:
        try:
            full_path = _resolve_nas_path(item.path)
            result = await _infer_in_pool(full_path, req.mode, device_hz=item.device_hz,
                                          bundle=b, pool_obj=px, mine_neg=req.mine_neg)
            return InferBatchResult(sample_id=item.sample_id, path=item.path, ok=True, result=InferResponse(
                sample_id=item.sample_id, path=item.path, model_path=b["model_path"],
                classes=b["classes"], **result))
        except HTTPException as e:
            return InferBatchResult(sample_id=item.sample_id, path=item.path, ok=False, error=str(e.detail))
        except Exception as e:  # noqa: BLE001
            return InferBatchResult(sample_id=item.sample_id, path=item.path, ok=False, error=f"{type(e).__name__}: {e}")
    results = await asyncio.gather(*(_one(i) for i in req.items))
    n_ok = sum(1 for r in results if r.ok)
    log.info("批量推理结束 %d 个  成功 %d 失败 %d  %.1fs  队列=%s", len(results), n_ok, len(results) - n_ok,
             time.time() - t0, infer_queue.stats())
    return results


# ── /train ──────────────────────────────────────────────────────────────

class ExtraDataset(BaseModel):
    """一起训练的另一份数据集。

    为什么要带 export_json：以前 extra_date 只是个名字，那份数据得事先自己躺在
    data/raw_custom/ 下——界面上没法选，等于用不了。带上 json 路径，它就跟主
    数据集走同一条整理流程（软链 CSV、改写类别名、落 merged_tmp.json）。
    """
    date: str = Field(..., description="数据集名，会成为 data/raw_custom/<date>/")
    export_json: str = Field(..., description="NAS_ROOT 下的相对路径")
    source_hz: float | None = Field(None, description="这一批自己真实的采样率；不传跟主批次一样")
    # 新版流程：这份数据里不用的类别（归并后的名字）。老数据标得粗的那几类（比如抓挠间隙被标成「活动」）
    # 可以不要，只拿它标得准的那几类
    exclude_classes: list[str] = Field(default_factory=list, description="新版流程：这份数据集里不进训练的类别（归并后的名字）")


class DatasetSpec(BaseModel):
    date: str = Field(..., description="跟 train_custom.sh --date 一致，如 2026_8_20")
    extra_date: list[str] = Field(default_factory=list, description="跟 --extra_date 一致，格式 DATE:HZ")
    missing_strategy: str | None = Field(None, description="none/drop/ffill/drop_window")
    skip_syn: bool = Field(False, description="只训练方案A，跳过合成数据")
    balance: str | None = Field(None, description="类别均衡：none/min（多的砍到跟最少的一样多）/cap:N（每类最多 N 个训练窗口）。只砍训练集")
    feat_workers: int | None = Field(None, description="特征提取并行数，-1=全部CPU")
    source_hz: float | None = Field(None, description="主批次真实采样率（NAS 原始 50Hz 数据必须传 50）")
    hz: float | None = Field(None, description="训练目标采样率，默认脚本里的 16；可以是小数（31.25 = QMI8658 原生档位）")
    # 下面几项以前没列在这里，平台传过来会被 pydantic 悄悄丢掉——勾了「方向无关」训出来的其实还是老输入
    channel_mode: str | None = Field(None, description="模型输入通道：tilt（默认，重力对齐+姿态角）/ inv（方向无关）")
    rot_aug: int | None = Field(None, description="训练集旋转增强：每窗另加几份随机 3D 旋转")
    window_s: float | None = Field(None, description="窗口秒数；不传按采样率挑整数点数（31.25 Hz → 2.048 s）")
    stride_s: float | None = Field(None, description="步长秒数；不传按采样率挑整数点数（31.25 Hz → 1.024 s）")
    export_json: str | None = Field(None, description="label_infra 导出的 Label Studio 格式 JSON 在 NAS_ROOT 下的相对路径；"
                                                    "csv 字段是 NAS_ROOT 下的相对路径，服务会整理成 data/raw_custom/<date>/merged_tmp.json")
    clean: bool = Field(False, description="--clean 重新生成缓存（换了导出数据时要传）")
    edge_size: bool = Field(False, description="端侧尺寸：用 configs/ml_edge.yaml（限深限棵数），"
                                               "模型塞得进板子约 128KB 的 flash。端侧主力是 xgb")
    edge_trees: int | None = Field(None, description="端侧尺寸里具体的棵数（树模型），不填用 20")
    edge_depth: int | None = Field(None, description="端侧尺寸里具体的最大深度（树模型），不填用 10")
    edge_filters: list[int] | None = Field(None, description="端侧尺寸里 1D-CNN 的三层 filters，不填用 [32,64,128]")
    axes: int = Field(6, description="用几轴：6=加速度+陀螺仪（默认），3=只用加速度。"
                                     "端侧只有加速度计时用 3，否则模型学的是板上没有的信号")
    extra_datasets: list[ExtraDataset] = Field(default_factory=list,
        description="一起训练的其它数据集。跟主数据集走同一条整理流程，然后按 --extra_date DATE:HZ 合并")
    # 以前没列在这里：平台传过来的「短促动作补齐」被 pydantic 悄悄丢掉，一直没生效
    short_labels: list[str] = Field(default_factory=list, description="短促动作补齐的类别（比窗口短的片段带上前后上下文补成完整窗口）")
    label_mode: str | None = Field(None, description="窗口怎么打标签：majority（默认，多数投票）/ center（窗口中心那一刻）")
    model_params: dict | None = Field(None, description="模型超参覆盖：n_estimators / max_depth / min_samples_leaf / max_features")
    # 新版训练流程（src/ml/train_v2.py）：按真实时间切窗口、细分训练合并输出、输出校准、分组交叉验证
    pipeline: str | None = Field(None, description="v2 = 新版训练流程；不填走 train_custom.sh")
    fine_labels: list[str] | None = Field(None, description="v2：训练时单独成类、输出时并回的细类（默认 进食 / 饮水 / 甩身体）")
    class_scale: dict[str, float] | None = Field(None, description="v2：输出校准，各类概率乘的系数（如 抓挠 1.5）")
    drop_gravity_level: bool = Field(False, description="v2：不用重力绝对大小那几维特征（跟各个项圈的校准有关，"
                                                         "会让模型认项圈不认动作）。推理 / 端侧不用改")
    still_motion_g: float | None = Field(None, description="v2：静止/休息 和 活动 按动作强度分——4 秒内加速度模长标准差"
                                                            "低于这个值（g）的窗口算静止，否则算活动；只改这两类本身，细类不动。不填 = 按人标的")
    label_remap: dict[str, str] = Field(default_factory=dict,
        description="类别归并 {原名: 新名}，整理数据时改写。先按链的最后一级（细类）查，"
                    "查不到再按第一级（大类）。用来把太少的细类并进兄弟类别，"
                    "或者把不训的行为折进「活动」当负样本")


class TrainRequest(BaseModel):
    dataset: DatasetSpec
    model_type: str = Field("rf", description="跟 train_custom.sh --model 一致；cnn = 1D-CNN（src/dl/train.py）")
    tag: str | None = None


@app.get("/api/v1/label/remap")
def get_remap():
    """训练时那张类别重映射表（configs/remap_custom_3class.yaml）。

    **给界面用来说清"这一类最后会变成什么"。** 表里没有的类别，
    src/data/remap_utils.py 的 apply_remap() 会直接把那些样本丢掉（keep_mask
    过滤），只在训练日志里打一句"丢弃了 N 个 remap 配置没覆盖到的样本"——
    在界面上看不到的话，人只会以为数据都进去了。

    实测 2026-09-23：这张表用的还是旧模板的名字（舔身体/甩身体/蹭擦身体），
    现在模板发出来的是「舔」「甩头/抖身」「蹭」，对不上，全被丢了。
    """
    path = os.path.join(config.REPO_ROOT, "configs", "remap_custom_3class.yaml")
    table: dict[str, str] = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.split("#", 1)[0].strip()
                if not line or ":" not in line:
                    continue
                k, v = line.split(":", 1)
                if k.strip() and v.strip():
                    table[k.strip()] = v.strip()
    except OSError as e:
        return {"available": False, "error": f"读不到 {path}：{e}", "table": {}, "classes": []}
    return {
        "available": True,
        "path": os.path.relpath(path, config.REPO_ROOT),
        "table": table,
        # 训练最终的那几类，按表里出现的顺序去重——界面拿它当"映射到"的候选
        "classes": list(dict.fromkeys(table.values())),
    }


def _register_trained(job_id: int | None = None) -> None:
    """把跑完了的训练模型登记进注册表。给了任务号就只登记那一个。"""
    for jid, path, meta in jobs.done_models():
        if job_id is None or jid == job_id:
            registry.register(jobs.model_tag(jid), path, meta)
            log.info("训练模型 %s 已登记：%s", jobs.model_tag(jid), path)


async def _run_and_register(job_id: int) -> None:
    await jobs.run_job(job_id)
    _register_trained(job_id)
    await _review_trained(job_id)


# 回放进度（进程内）：{任务号: {status: running/done/failed, done, total, started_at, finished_at, error}}。
# 平台轮询它显示进度、跑着的时候不让再点。服务重启就没了——那时也确实没在跑
REVIEW_PROGRESS: dict[int, dict] = {}


def review_progress(job_id: int) -> dict:
    return REVIEW_PROGRESS.get(job_id) or {"status": "idle"}


async def _review_trained(job_id: int) -> None:
    """训练完回放：用这一版把训练集再预测一遍，错例写进训练记录（见 review.py）。
    失败只记日志，不动训练记录的状态——模型已经训好了，回放只是附加的检查。"""
    job = jobs.get_job(job_id)
    if not job or job.get("status") != jobs.STATUS_DONE:
        return
    if review_progress(job_id).get("status") == "running":
        return
    prog = REVIEW_PROGRESS[job_id] = {"status": "running", "done": 0, "total": None,
                                      "started_at": time.time(), "finished_at": None, "error": None}

    def on_progress(done: int, total: int) -> None:
        prog["done"], prog["total"] = done, total
    try:
        await _review_trained_inner(job_id, job, on_progress)
        if prog["status"] == "running":
            prog["status"] = "done"
    except Exception as e:  # noqa: BLE001
        prog["status"], prog["error"] = "failed", f"{type(e).__name__}: {e}"
    finally:
        prog["finished_at"] = time.time()


async def _review_trained_inner(job_id: int, job: dict, on_progress) -> None:
    prog = REVIEW_PROGRESS[job_id]
    from label_service import review as review_mod
    tag = jobs.model_tag(job_id)
    try:
        b, px = registry.get(tag)
    except Exception as e:  # noqa: BLE001
        log.warning("训练任务 #%d 回放跳过：模型加载失败 %s", job_id, e)
        prog["status"], prog["error"] = "failed", f"模型加载失败：{e}"
        return
    t0 = time.time()
    with open(jobs._log_path(job_id), "a", encoding="utf-8") as f:
        f.write("\n▶ 回放：用这一版模型把训练集再预测一遍，挑出跟人标的对不上的段…\n")
    try:
        async def infer(full_path: str, hz: float) -> dict:
            return await _infer_in_pool(full_path, "raw", infer_queue.PRIORITY_BATCH, hz, bundle=b, pool_obj=px)

        full = await review_mod.run(job, jobs.run_dates_of(job), infer, b["window_s"], b["stride_s"], b["classes"],
                                    on_progress=on_progress)
        with open(review_mod.review_path(job_id), "w", encoding="utf-8") as f:
            json.dump(full, f, ensure_ascii=False)
        job = jobs.get_job(job_id) or job
        job["metrics"] = {**(job.get("metrics") or {}), "review": review_mod.summary(full)}
        jobs._save(job)
        with open(jobs._log_path(job_id), "a", encoding="utf-8") as f:
            f.write(f"  回放完成 {time.time() - t0:.0f}s：{full['n_tasks_ok']}/{full['n_tasks']} 个任务，"
                    f"{full['n_segments']} 段里 {full['n_wrong']} 段对不上 {full['by_kind']}\n")
        log.info("训练任务 #%d 回放完成 %.0fs：%d 段里 %d 段对不上", job_id, time.time() - t0,
                 full["n_segments"], full["n_wrong"])
    except Exception as e:  # noqa: BLE001
        log.exception("训练任务 #%d 回放失败", job_id)
        prog["status"], prog["error"] = "failed", f"{type(e).__name__}: {e}"
        with open(jobs._log_path(job_id), "a", encoding="utf-8") as f:
            f.write(f"  回放失败：{type(e).__name__}: {e}\n")


@app.post("/api/v1/label/train")
async def submit_train(req: TrainRequest):
    job = jobs.create_job(req.dataset.model_dump(), req.model_type, req.tag)
    log.info("训练任务 #%d 提交: %s", job["job_id"], job["command"])
    asyncio.create_task(_run_and_register(job["job_id"]))
    return job


class ModelSwitchRequest(BaseModel):
    model_path: str = Field(..., description="训练产出的 .pkl，绝对路径或相对 imu_train 仓库")


@app.post("/api/v1/label/model/switch")
async def switch_model(req: ModelSwitchRequest):
    """
    切换当前推理用的模型：重新加载元数据、重建进程池（worker 启动时各自加载模型）。
    正在跑的推理会被取消，调用方（label_infra 训练页「启用此模型」）自己挑空闲时候点。
    只改运行时，不改 config/LABEL_MODEL——重启服务会回到配置里的模型，想固定就把
    LABEL_MODEL 环境变量改成这个路径。
    """
    global _pool
    path = req.model_path if os.path.isabs(req.model_path) else os.path.join(config.REPO_ROOT, req.model_path)
    if not os.path.isfile(path):
        raise HTTPException(422, f"模型文件不存在: {path}")
    try:
        bundle = await asyncio.to_thread(load_model_bundle, path)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(422, f"模型加载失败: {type(e).__name__}: {e}") from e
    bundle.pop("model", None)
    old = _pool
    _pool = pool.create_pool(path)
    _bundle.clear()
    _bundle.update(bundle)
    _bundle["model_path"] = path
    if old is not None:
        old.shutdown(wait=False, cancel_futures=True)
    log.info("已切换模型: %s classes=%s", path, _bundle["classes"])
    return {"model_path": path, "classes": _bundle["classes"], "hz": _bundle["hz"]}


@app.get("/api/v1/label/train/{job_id}")
async def get_train_status(job_id: int):
    job = jobs.get_job(job_id)
    if job is None:
        raise HTTPException(404, f"训练任务 #{job_id} 不存在")
    return job


@app.get("/api/v1/label/train/{job_id}/review")
async def get_train_review(job_id: int):
    """训练完回放的完整结果（训练记录 metrics.review 里只带前几百条错例）。"""
    from label_service import review as review_mod
    p = review_mod.review_path(job_id)
    if not os.path.exists(p):
        raise HTTPException(404, f"训练任务 #{job_id} 还没有回放结果")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


@app.post("/api/v1/label/train/{job_id}/review")
async def rerun_train_review(job_id: int):
    """手动再跑一次回放（比如改完标注之后想看还剩多少错例——注意模型没重训，看的是旧模型对新标注）。"""
    job = jobs.get_job(job_id)
    if job is None:
        raise HTTPException(404, f"训练任务 #{job_id} 不存在")
    if job.get("status") != jobs.STATUS_DONE:
        raise HTTPException(409, "训练还没完成")
    if review_progress(job_id).get("status") == "running":
        raise HTTPException(409, "回放正在跑，等它跑完")
    # 先标成在跑，免得两次请求挨得很近时都启动了（create_task 里的协程还没开始执行）
    REVIEW_PROGRESS[job_id] = {"status": "starting", "done": 0, "total": None,
                               "started_at": time.time(), "finished_at": None, "error": None}
    asyncio.create_task(_review_trained(job_id))
    return {"ok": True}


@app.get("/api/v1/label/train/{job_id}/review/status")
async def train_review_status(job_id: int):
    """回放进度：idle / starting / running（done / total 个任务）/ done / failed"""
    return review_progress(job_id)


@app.get("/api/v1/label/train/{job_id}/log")
async def get_train_log(job_id: int, offset: int = 0):
    """从 offset 往后读训练日志，前端每隔几秒接着要一段，拼起来就是实时滚动的日志。

    训练动辄几十分钟，以前在网页上只能看到「排队中/训练中」，出错了也得去算法机
    上翻文件——这次就是这样：步骤 0 就挂了，网页上还一直显示排队中。
    """
    r = await asyncio.to_thread(jobs.read_log, job_id, offset)
    if r is None:
        raise HTTPException(404, f"训练任务 #{job_id} 不存在")
    return r


@app.post("/api/v1/label/train/{job_id}/cancel")
async def cancel_train_job(job_id: int):
    """停掉一个排队中/在跑的训练（整个进程组一起停）。已经结束的原样返回。"""
    job = await asyncio.to_thread(jobs.cancel_job, job_id)
    if job is None:
        raise HTTPException(404, f"训练任务 #{job_id} 不存在")
    # 停之前模型已经存好了的，按完成收尾——那它也该能选
    _register_trained(job_id)
    return job


class SizeCurveRequest(BaseModel):
    trees: list[int] | None = Field(None, description="rf：扫哪些棵数，默认 5,10,15,20")
    depths: list[int] | None = Field(None, description="rf：扫哪些深度，默认 4,6,8,10")


@app.post("/api/v1/label/train/{job_id}/size_curve")
async def train_size_curve(job_id: int, req: SizeCurveRequest | None = None):
    """体积曲线：rf 扫 棵数 × 深度（剪枝不重训）算 flash 和每类 F1；cnn 按 filters 预设算 int8 体积。
    要几十秒到几分钟（留出集逐条过一遍树）。"""
    req = req or SizeCurveRequest()
    try:
        return await asyncio.to_thread(jobs.size_curve, job_id, req.trees, req.depths)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except jobs.JobBusy as e:
        raise HTTPException(409, str(e)) from e
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"体积曲线失败：{e}") from e


@app.post("/api/v1/label/train/{job_id}/export_edge")
async def export_train_edge(job_id: int):
    """把这一版导成端侧模型（板上那份 C），并算端侧 F1。要几十秒到一两分钟：
    要编译 C、在留出集上跑一遍。导完端侧服务要 reload 才挂得上——平台那边负责。"""
    try:
        return await asyncio.to_thread(jobs.export_edge, job_id)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except jobs.JobBusy as e:
        raise HTTPException(409, str(e)) from e
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"导出失败：{e}") from e


@app.get("/api/v1/label/train/{job_id}/edge_bundle")
async def train_edge_bundle(
    job_id: int,
    kind: str = "src",
    min_dur_s: float | None = None,
    min_conf: float | None = None,
    merge_gap_s: float | None = None,
):
    """这一版导出到端侧的包（zip）。kind=src 源码包（core/ 运行时 + 模型导出 + README）；
    kind=lib 编译库（保密：只有 .a + 头文件 + PC 验证工具，给外部嵌入式）。"""
    from fastapi.responses import FileResponse

    try:
        path = await asyncio.to_thread(
            jobs.edge_bundle, job_id, kind == "lib",
            min_dur_s=min_dur_s, min_conf=min_conf, merge_gap_s=merge_gap_s,
        )
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"打包失败：{e}") from e
    return FileResponse(path, media_type="application/zip", filename=os.path.basename(path))


@app.delete("/api/v1/label/train/{job_id}")
async def delete_train_job(job_id: int):
    """删掉这一版训练的全部产物（模型、预处理数据、日志……）。

    还在跑的、以及模型正是现在推理在用的那个，不让删（409）。
    """
    try:
        out = await asyncio.to_thread(jobs.delete_job, job_id, _bundle.get("model_path"))
    except jobs.JobBusy as e:
        raise HTTPException(409, str(e)) from e
    # 文件都删了，注册表里那一项也得撤：不撤的话下拉里还能选到它，选了才报
    # "模型文件不存在"
    registry.unregister(jobs.model_tag(job_id))
    return out


# ── /tooth ──────────────────────────────────────────────────────────────

class ToothDetectRequest(BaseModel):
    path: str = Field(..., description="相对 MATERIAL_ROOT（如 口腔验证/2026-09-02-ok/Bali/x.jpg）或相对 NAS_ROOT 的图片路径")
    conf: float | None = Field(None, ge=0.0, le=0.95, description="置信度阈值，缺省用服务配置（0.5）；传 0 = 全部检出都返回（内部按 0.001）")
    with_image: bool = Field(True, description="是否返回带检测框的 JPEG（base64）")
    top_k: int = Field(1, ge=0, le=50, description="每张图最多保留几个框（按置信度），默认 1；0 = 不限")


@app.get("/api/v1/tooth/status")
async def tooth_status():
    return tooth.status()


@app.post("/api/v1/tooth/detect")
async def tooth_detect(req: ToothDetectRequest):
    try:
        full_path = tooth.resolve_image_path(req.path)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(422, str(e))
    t0 = time.time()
    try:
        # YOLO 单张几十毫秒到几百毫秒，丢线程池别卡住事件循环；模型在主进程懒加载一次
        conf = None if req.conf is None else max(req.conf, 0.001)  # ultralytics conf=0 会被当成默认值，用 0.001 表示"全部"
        result = await asyncio.to_thread(tooth.detect, full_path, conf, None, req.with_image, req.top_k)
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    except Exception as e:  # noqa: BLE001
        log.exception("牙齿检测失败 %s", full_path)
        raise HTTPException(500, f"检测失败: {type(e).__name__}: {e}") from e
    log.info("牙齿检测 %s  %.2fs  %d 个框 %s", req.path, time.time() - t0, len(result["detections"]),
             [(d["class_name"], d["confidence"]) for d in result["detections"]])
    return {"path": req.path, **result}


# ── /skin ───────────────────────────────────────────────────────────────

class QuestionnaireIn(BaseModel):
    has_hair_loss: str | None = None
    color: str | None = None
    odor: str | None = None
    lesion: str | None = None
    hair_spot: str | None = None
    hair_diameter: str | None = None
    coat: str | None = None


class CScoreIn(BaseModel):
    baseline_count: float | None = 0
    baseline_duration_min: float | None = 0
    today_count: float | None = 0
    today_duration_min: float | None = 0
    cluster_count: float | None = 0
    persistence_days: float | None = 0
    zn: float | None = 0
    zd: float | None = 0
    long_scratch: bool = False
    has_baseline: bool = True


class STotalIn(QuestionnaireIn):
    c_value: float | None = None
    c_tier_hint: str | None = None


class RootsIn(BaseModel):
    roots: str = Field(..., description="逗号分隔，绝对路径或相对 imu_train 仓库根目录")
    target_label: str = "抓挠"


class MlSelectIn(BaseModel):
    rows: list[dict]
    date_label: str
    imu: str
    dog_name: str | None = None
    answers: QuestionnaireIn | None = None


@app.get("/api/v1/skin/options")
async def skin_options():
    return skin.options()


@app.post("/api/v1/skin/questionnaire-score")
async def skin_questionnaire_score(q: QuestionnaireIn):
    return skin.questionnaire_score(q.has_hair_loss, q.color, q.odor, q.lesion, q.hair_spot, q.hair_diameter, q.coat)


@app.post("/api/v1/skin/c-score")
async def skin_c_score(c: CScoreIn):
    return skin.c_score(c.baseline_count, c.baseline_duration_min, c.today_count, c.today_duration_min,
                        c.cluster_count, c.persistence_days, c.zn, c.zd, c.long_scratch, c.has_baseline)


@app.post("/api/v1/skin/s-total")
async def skin_s_total(s: STotalIn):
    return skin.s_total(s.c_value, s.c_tier_hint or "", s.has_hair_loss, s.color, s.odor, s.lesion,
                        s.hair_spot, s.hair_diameter, s.coat)


class STotalBatchIn(BaseModel):
    rows: list[STotalIn]


def _s_batch(rows: list[STotalIn]) -> list[dict | None]:
    out: list[dict | None] = []
    for s in rows:
        try:
            out.append(skin.s_total(s.c_value, s.c_tier_hint or "", s.has_hair_loss, s.color, s.odor, s.lesion,
                                    s.hair_spot, s.hair_diameter, s.coat))
        except Exception:  # noqa: BLE001 —— 一行算不出来不影响别的行
            out.append(None)
    return out


@app.post("/api/v1/skin/s-batch")
async def skin_s_batch(body: STotalBatchIn):
    """跟踪表一次几百行，每行一两次 s-total；整批一个请求在线程里算完，不堵这个单进程服务"""
    return await asyncio.to_thread(_s_batch, body.rows)


@app.post("/api/v1/skin/stats/scan")
async def skin_stats_scan(body: RootsIn):
    return await asyncio.to_thread(skin.scan_stats, body.roots, body.target_label)


class EventsIn(BaseModel):
    rows: list[dict] = Field(..., description="[{date, imu, events:[[start_ts,end_ts],...], wear_seconds}]")
    target_label: str = "抓挠"


@app.post("/api/v1/skin/stats/from-events")
async def skin_stats_from_events(body: EventsIn):
    """label_infra 把标注平台里的抓挠片段（AI 版 / 人工版）聚合成按天按 IMU 的事件列表
    发过来，这里按 imu_daily_scratch_stats.py 的口径算成跟 stats.csv 一样的行。"""
    return await asyncio.to_thread(skin.stats_from_events, body.rows, body.target_label)


@app.post("/api/v1/skin/stats/to-c-inputs")
async def skin_stats_to_c(row: dict):
    return skin.stats_to_c_inputs(row)


class StatRowsIn(BaseModel):
    rows: list[dict]


def _c_batch(rows: list[dict]) -> list[dict | None]:
    out: list[dict | None] = []
    for row in rows:
        try:
            cin = skin.stats_to_c_inputs(row)
            c = CScoreIn(**{k: v for k, v in cin.items() if k in CScoreIn.model_fields})
            res = skin.c_score(c.baseline_count, c.baseline_duration_min, c.today_count, c.today_duration_min,
                               c.cluster_count, c.persistence_days, c.zn, c.zd, c.long_scratch, c.has_baseline)
            out.append({"c_inputs": cin, "c": res})
        except Exception:  # noqa: BLE001 —— 一行算不出来不影响别的行，跟逐行调时一样当没有
            out.append(None)
    return out


@app.post("/api/v1/skin/stats/c-batch")
async def skin_stats_c_batch(body: StatRowsIn):
    """stats 行 → C 输入 → C 值，一次算一批。label_infra「重新拉取」要把库里所有天都重算一遍
    （基线是全历史的中位数），以前每行两次 HTTP，几百行就是上千个请求挤在这个单进程服务上，
    别的页面（比如皮肤评估打开时的 options）跟着超时。放线程里跑，不堵事件循环。"""
    return await asyncio.to_thread(_c_batch, body.rows)


class MlBatchIn(BaseModel):
    rows: list[dict] = Field(..., description="[{pet_id, date, events:[[起,止]], wear_seconds, breed}]，每只狗的全部历史")
    answers: list[dict] | None = None


@app.post("/api/v1/skin/ml/predict-batch")
async def skin_ml_predict_batch(body: MlBatchIn):
    """ML 版整批预测：模型 A（C 档）+ 模型 B（S 档）。label_infra「重新拉取」时调，结果存库"""
    return await asyncio.to_thread(skin_ml.predict_batch, body.rows, body.answers)


class MlTrainIn(BaseModel):
    rows: list[dict]
    labels: list[dict] = Field(..., description="[{pet_id, date, s_tier(兽医评的), pm_s_tier}]")
    answers: list[dict] | None = None
    synthetic_weight: float = 0.2


@app.post("/api/v1/skin/ml/train-b-real")
async def skin_ml_train_b_real(body: MlTrainIn):
    """用兽医照片评级重训模型 B（合成数据打底），按狗交叉验证，跟 PM 规则 / 合成版比；不自动启用"""
    return await asyncio.to_thread(skin_ml.train_b_real, body.rows, body.labels, body.answers, body.synthetic_weight)


@app.get("/api/v1/skin/ml/model-status")
async def skin_ml_model_status():
    return skin_ml.status()


class MlActivateIn(BaseModel):
    which: str


@app.post("/api/v1/skin/ml/activate-b")
async def skin_ml_activate_b(body: MlActivateIn):
    try:
        return skin_ml.activate_b(body.which)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


@app.get("/api/v1/skin/ml/features")
async def skin_ml_features():
    """ML 用了哪些维度：中文名 / 分组 / 怎么算 / 有什么用 + 全局重要性。第一次要算一两分钟，之后存盘"""
    return await asyncio.to_thread(skin_explain.features)


class MlExplainIn(BaseModel):
    rows: list[dict]
    pet_id: str
    date: str
    answers: list[dict] | None = None


@app.post("/api/v1/skin/ml/explain")
async def skin_ml_explain(body: MlExplainIn):
    """某只狗某一天为什么判成这个档：逐个维度的贡献、在训练数据里的位置、超出范围的提醒"""
    return await asyncio.to_thread(skin_explain.explain, body.rows, body.pet_id, body.date, body.answers)


@app.get("/api/v1/skin/ml/scenarios")
async def skin_ml_scenarios():
    """合成数据里现成的场景（当模拟的模板）"""
    return skin_ml.scenario_templates()


@app.post("/api/v1/skin/ml/simulate")
async def skin_ml_simulate(s: dict):
    """按参数造一只狗的抓挠历史，看模型 A / B 每天怎么判、跟规则 / 合成真值差多少"""
    try:
        return await asyncio.to_thread(skin_ml.simulate, s)
    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=422, detail=f"参数不对：{e}") from e


@app.post("/api/v1/skin/ml/extra-scenarios")
async def skin_ml_add_extra(s: dict):
    """把一个模拟场景加进合成训练集（下次「重训合成版」时生效）"""
    return skin_ml.add_extra(s)


@app.post("/api/v1/skin/ml/extra-scenarios/remove")
async def skin_ml_remove_extra(body: dict):
    return skin_ml.remove_extra(str(body.get("scenario_id") or ""))


@app.post("/api/v1/skin/ml/retrain-synthetic")
async def skin_ml_retrain_synthetic():
    """合成数据（含加进来的场景）重训模型 A 和合成版模型 B，带交叉验证。一两分钟"""
    return await asyncio.to_thread(skin_ml.retrain_synthetic)


@app.post("/api/v1/skin/ml/scan")
async def skin_ml_scan(body: RootsIn):
    return await asyncio.to_thread(skin.ml_scan, body.roots)


@app.post("/api/v1/skin/ml/preview")
async def skin_ml_preview(body: MlSelectIn):
    return await asyncio.to_thread(skin.ml_preview, body.rows, body.date_label, body.imu, body.dog_name)


@app.post("/api/v1/skin/ml/predict-c")
async def skin_ml_predict_c(body: MlSelectIn):
    return await asyncio.to_thread(skin.ml_predict, body.rows, body.date_label, body.imu, body.dog_name, "c", None)


@app.post("/api/v1/skin/ml/predict-s")
async def skin_ml_predict_s(body: MlSelectIn):
    ans = body.answers.model_dump() if body.answers else None
    return await asyncio.to_thread(skin.ml_predict, body.rows, body.date_label, body.imu, body.dog_name, "s", ans)


class WeeklyRowsIn(BaseModel):
    rows: list[list] = Field(..., description="每行 36 列（WEEKLY_REPORT_COLUMNS 顺序），短行自动补空")


@app.post("/api/v1/skin/weekly/recompute")
async def skin_weekly_recompute(body: WeeklyRowsIn):
    """对比/误差分析列重算（模型vs人工 次数/时长差、人工vs兽医1 差、兽医1vs兽医2 档位一致性），
    规则同 questionnaire_app.recompute_weekly_errors"""
    from label_service import skin_rules as R
    return {"rows": R.recompute_weekly_errors([list(r) for r in body.rows])}


@app.post("/api/v1/skin/weekly/defaults")
async def skin_weekly_defaults(body: WeeklyRowsIn):
    """按审核链条（模型→人工→兽医1→兽医2）给空格子垫默认值，规则同 _apply_weekly_defaults"""
    from label_service import skin_rules as R
    out = []
    for r in body.rows:
        row = list(r) + [""] * (len(R.WEEKLY_REPORT_COLUMNS) - len(r))
        out.append(R._apply_weekly_defaults(row))
    return {"rows": out}

class VideoEnhanceIn(BaseModel):
    src_rel: str
    ss: float
    length: float
    mode: str = Field(..., pattern="^(phys|sr)$")
    roi: dict | None = None


@app.post("/api/v1/video/enhance")
async def video_enhance_endpoint(body: VideoEnhanceIn):
    """按需低光物理增强（零脑补）或 GPU AI 超分（Real-ESRGAN），支持局部放大 ROI。"""
    from label_service.video_enhance import enhance_clip
    try:
        return await asyncio.to_thread(enhance_clip, body.src_rel, body.ss, body.length, body.mode, body.roi)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"视频增强失败：{e}")
