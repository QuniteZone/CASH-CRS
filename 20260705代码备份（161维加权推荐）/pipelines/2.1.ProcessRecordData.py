"""
2.1.ProcessRecordData.py — 统一处理：配置归一化 + 困难得分注入

【功能概述】
本脚本是 CASH 数据处理管线的核心环节，采用三阶段设计：

Phase 1 — 配置记录处理
  读取 6 个**过滤后**源 JSON（1*_Filtered.json），对每条配置记录计算
  NormalizedPerformanceScore + RankScore，输出 *_Processed.json 文件。

Phase 2 — 困难得分注入
  读取 2.0.PrecomputeDatasetScores.py 输出的 dataset_raw_scores.json（多指标结构），
  按 (dataset_id, metric) 精确匹配，为每条记录注入其指标对应的
  difficulty_score 和 config_quality = NPS - S。

Phase 3 — 低质量配置过滤
  删除 config_quality < 0 的配置记录（表现不如默认模型基线的低质量配置），
  只保留 config_quality >= 0 的记录，覆盖保存 *_Processed.json 文件。

【核心变更 — 多指标适配】
- 旧版：2.0 只输出单指标 raw_score，2.1 注入时只需按 dataset_id 查找
- 新版：2.0 输出多指标嵌套结构 {metrics: {metric_name: {raw_score, ...}}}，
  2.1 Phase 2 按 (dataset_id, metric) 精确匹配，为不同 metric 的记录注入
  各自对应的 difficulty_score

【核心设计原则】
- 所有 metric 分类、归一化逻辑在 _pipeline_common.py 中定义一次，
  2.0 和 2.1 均 import 使用，保证 difficulty_score 与 NormalizedPerformanceScore
  使用完全相同的 IQR fence + min-max 参数 — 零代码重复。
- 跨源合并后统一归一化：同一数据集的全部配置在合并后的全集上做归一化，
  与原版（每个源文件独立处理）不同，保证同一数据集的所有配置共享同一 NPS 参考系。

【数据源变更】
  改用 1.3.FilterRecords.py 过滤后的数据：
  tools/*/data/1*.json → DATA/raw_sources/data/1*_Filtered.json
  已剔除 36 个混合类型 / 记录不足的数据集。

【Phase 1 实现逻辑】
1. 加载全部 6 个过滤后源 JSON 文件（1*_Filtered.json）
2. 跨源按 dataset_id 合并索引（同一数据集的全部配置聚合在一起）
3. 对每个数据集：
   a. 按 metric 子分组
   b. 对**每个** metric 分组独立调用 process_metric_group() 计算 NPS + RankScore
   c. **保留全部 metric 分组的全部记录**（不再丢弃）
4. 按源文件分别保存为 *_Processed.json

【Phase 2 实现逻辑】
1. build_dataset_metric_from_raw(use_filtered=True) 构建多指标 metric 缓存
2. 读取 dataset_raw_scores.json（2.0 输出的多指标原始得分）
3. 对每个 (dataset_id, metric)：normalize_difficulty_score(raw_score, metric_info) → S
4. 遍历 *_Processed.json，按每条记录的 (dataset_id, metric) 匹配对应 S 并注入

【Phase 3 实现逻辑】
1. 遍历 6 个 *_Processed.json 文件
2. 对每条记录检查 config_quality：
   - >= 0 → 保留（含 0，表示与基线持平）
   - < 0  → 删除（低质量配置，不如默认模型）
   - 缺失 config_quality 字段 → 保留并警告
3. 覆盖保存 *_Processed.json


config_quality = NormalizedPerformanceScore - difficulty_score
正值表示该配置优于数据集难度基线（默认模型），负值表示不如默认模型。


nohup env \
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 \
OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
BLAS_NUM_THREADS=1 \
PYTHONUNBUFFERED=1 \
python 2.1.ProcessRecordData.py > "../data/2.1.ProcessRecordData.py.log" 2>&1 &


查看日志情况
tail -50f "../data/2.1.ProcessRecordData.py.log"

查询并杀死进程
ps aux | grep "2.1.ProcessRecordData"
pkill -f "2.1.ProcessRecordData"
"""

import json
import os
import time
import sys
import traceback
import logging
from collections import defaultdict

import numpy as np

# ===================================================================
# 所有共享逻辑从 _pipeline_common 导入（单一定义，零重复）
# ===================================================================
from _pipeline_common import (
    # 路径和配置
    _PROJECT_ROOT, OUTPUT_DIR, SourceRecordDatasetsPathLists, SourceRecordDatasetsPathLists_Filtered,
    # 归一化核心
    process_metric_group,
    normalize_difficulty_score,
    build_dataset_metric_from_raw,
    # I/O 工具
    _save_cache_atomic,
    log,
)


# ===================================================================
# Phase 1 — 配置记录归一化
# ===================================================================

def phase1_process_records():
    """
    Phase 1：跨源读取过滤后的配置记录，统一归一化。

    对每个 dataset_id：
      1. 合并全部 6 个源中该数据集的所有配置记录
      2. 按 metric 分组，每组独立 process_metric_group() 计算 NPS + RankScore
      3. **保留所有 metric 分组的全部记录**（不再用 select_best_metric 丢弃）
      4. 按源分别保存

    Returns
    -------
    source_infos : list of (source_path, output_path)
        Phase 2 需要的源文件路径对
    """
    log("")
    log("=" * 55)
    log("[Phase 1] 配置记录归一化处理 ...")

    # ---- Step 1: 加载过滤后源 JSON ----
    source_paths = SourceRecordDatasetsPathLists_Filtered
    log(f"    数据源列表 ({len(source_paths)} 个):")
    for sp in source_paths:
        log(f"      - {sp}")

    # dataset_groups: {dataset_id: [(record, source_idx), ...]}
    dataset_groups = defaultdict(list)

    for idx, sp in enumerate(source_paths):
        log(f"    加载源 [{idx}]: {os.path.basename(sp)} ...")
        try:
            with open(sp, 'r', encoding='utf-8') as f:
                records = json.load(f)
        except Exception as e:
            log(f"    [!] 加载失败: {e}")
            continue

        log(f"      -> {len(records)} 条记录")
        for rec in records:
            ds_id = rec.get("dataset_id", rec.get("dataset"))
            if ds_id:
                dataset_groups[ds_id].append((rec, idx))

    log(f"    共 {len(dataset_groups)} 个数据集, "
        f"总计 {sum(len(v) for v in dataset_groups.values())} 条记录")

    # ---- Step 2: 逐数据集处理 ----
    processed_count = 0
    skipped_count = 0

    # source_outputs[idx] = list of processed records for source idx
    source_outputs = [[] for _ in source_paths]

    for ds_id, group in dataset_groups.items():
        # ---- Step 2a: 按 metric 分组 ----
        metric_groups = defaultdict(list)  # metric_name -> [(rec, src_idx), ...]
        for rec, src_idx in group:
            metric = rec.get("metric", rec.get("Metric", ""))
            metric_groups[metric].append((rec, src_idx))

        # ---- Step 2b: 对每个 metric 分组独立归一化（保留全部记录） ----
        has_any = False
        for metric_name, mgroup in metric_groups.items():
            # 用临时字段 _src_idx 标记记录来源（替代 id() 映射，避免跨源路由错误）
            for rec, src_idx in mgroup:
                rec["_src_idx"] = src_idx
            flat_records = [rec for rec, _ in mgroup]

            processed = process_metric_group(flat_records)
            if not processed:
                # 清理临时字段再跳过
                for rec, _ in mgroup:
                    rec.pop("_src_idx", None)
                continue

            for rec in processed:
                rec["metric"] = metric_name
                src_idx = rec.pop("_src_idx", None)
                if src_idx is not None:
                    source_outputs[src_idx].append(rec)
            has_any = True

        if not has_any:
            skipped_count += 1
            continue
        processed_count += 1

        if processed_count % 50 == 0:
            log(f"    [进度] Phase 1: 已处理 {processed_count}/{len(dataset_groups)} 个数据集, "
                f"跳过 {skipped_count}")

    log(f"    Phase 1 完成: 处理 {processed_count} 个数据集, 跳过 {skipped_count}")

    # ---- Step 3: 按源分别保存 ----
    source_infos = []
    for idx, sp in enumerate(source_paths):
        output_path = sp.replace("_Filtered.json", "_Processed.json")
        records = source_outputs[idx]
        if not records:
            log(f"    [跳过] {os.path.basename(output_path)} 无记录")
            source_infos.append((sp, output_path))
            continue
        try:
            _save_cache_atomic(records, output_path)
            log(f"    [保存] {os.path.basename(output_path)}: {len(records)} 条记录")
            source_infos.append((sp, output_path))
        except Exception as e:
            log(f"    [!] 保存失败 {output_path}: {e}")
            source_infos.append((sp, output_path))

    log(f"[Phase 1 完成] 输出 {sum(1 for _, p in source_infos if p)} 个文件")
    return source_infos


# ===================================================================
# Phase 2 — 困难得分注入（多指标匹配）
# ===================================================================

def phase2_inject_difficulty(source_infos):
    """
    Phase 2：从 dataset_raw_scores.json 加载困难得分，注入到每条记录。

    匹配逻辑：
      先 build_dataset_metric_from_raw() 构建 metric 缓存，
      再读取 dataset_raw_scores.json（2.0 输出的多指标结构），
      对每个 (dataset_id, metric) 调用 normalize_difficulty_score()，
      然后逐记录按 (dataset_id, metric) 精确匹配注入。

    Parameters
    ----------
    source_infos : list of (source_path, output_path)
        Phase 1 返回的源文件路径对
    """
    log("")
    log("=" * 55)
    log("[Phase 2] 注入困难得分 (多指标匹配) ...")

    # ---- Step 1: 构建 metric 缓存 ----
    log("    构建 dataset → metric 映射 ...")
    metric_cache = build_dataset_metric_from_raw(use_filtered=True)
    log(f"      -> {len(metric_cache)} 个数据集的指标映射")

    # ---- Step 2: 读取困难得分 ----
    raw_scores_path = os.path.join(OUTPUT_DIR, "dataset_raw_scores.json")
    if not os.path.exists(raw_scores_path):
        log(f"    [!] dataset_raw_scores.json 不存在，跳过 Phase 2")
        return

    log(f"    加载 {raw_scores_path} ...")
    with open(raw_scores_path, 'r', encoding='utf-8') as f:
        raw_scores = json.load(f)
    log(f"      -> {len(raw_scores)} 个数据集的原始得分")

    # ---- Step 3: 计算 difficulty_score（多指标） ----
    # difficulty_scores: {dataset_id: {metrics: {metric_name: {difficulty_score, ...}}}}
    difficulty_scores = {}
    for ds_id, raw_info in raw_scores.items():
        raw_metrics = raw_info.get("metrics", {})
        if not raw_metrics:
            continue

        ds_scores = {"task_type": raw_info.get("task_type", ""), "metrics": {}}
        for m_name, minfo in raw_metrics.items():
            raw_score = minfo.get("raw_score")
            if raw_score is None:
                continue

            # 从 metric_cache 获取 metric_info
            metric_info = None
            if ds_id in metric_cache:
                metric_info = metric_cache[ds_id].get("metrics", {}).get(m_name)

            if metric_info is None:
                # fallback: 用原始得分中的字段
                metric_info = {
                    "metric_type": minfo.get("metric_type", "other"),
                    "lower_better": minfo.get("lower_better", True),
                }

            try:
                s = normalize_difficulty_score(raw_score, metric_info)
                ds_scores["metrics"][m_name] = {
                    "difficulty_score": float(s),
                    "raw_score": float(raw_score),
                    "metric_type": metric_info.get("metric_type", "other"),
                    "lower_better": metric_info.get("lower_better", True),
                }
            except Exception as e:
                log(f"    [!] normalize_difficulty_score 失败: {ds_id}/{m_name}: {e}")
                continue

        if ds_scores["metrics"]:
            difficulty_scores[ds_id] = ds_scores

    log(f"      -> 计算 {len(difficulty_scores)} 个数据集的 difficulty_score")

    # ---- Step 4: 注入到记录 ----
    # 逐文件读取 Phase 1 输出，按 (dataset_id, metric) 匹配注入
    log("    注入困难得分 ...")

    for sp, output_path in source_infos:
        if not os.path.exists(output_path):
            continue

        with open(output_path, 'r', encoding='utf-8') as f:
            records = json.load(f)

        injected_count = 0
        for rec in records:
            ds_id = rec.get("dataset_id", rec.get("dataset"))
            metric = rec.get("metric", "")

            if ds_id and metric and ds_id in difficulty_scores:
                m_scores = difficulty_scores[ds_id].get("metrics", {}).get(metric)
                if m_scores:
                    rec["difficulty_score"] = m_scores["difficulty_score"]
                    rec["config_quality"] = round(
                        rec.get("NormalizedPerformanceScore", 0) - m_scores["difficulty_score"], 6
                    )
                    injected_count += 1

        _save_cache_atomic(records, output_path)
        log(f"    [保存] {os.path.basename(output_path)}: "
            f"{len(records)} 条记录, 注入 {injected_count} 条")

    log(f"[Phase 2 完成] 已注入 {len(source_infos)} 个文件")


# ===================================================================
# Phase 3 — 低质量配置过滤
# ===================================================================

def phase3_filter_low_quality(source_infos):
    """
    Phase 3：删除 config_quality < 0 的低质量配置记录。

    对每个 *_Processed.json 文件，删除 config_quality 得分小于 0 的记录。
    config_quality < 0 表示该配置表现不如默认模型（XGBoost/RF 基线），
    属于低质量配置，在后续训练中无保留价值。

    过滤规则：
      - config_quality >= 0 → 保留（含 0，表示与基线持平）
      - config_quality < 0  → 删除
      - 缺少 config_quality 字段 → 保留并警告（可能是 Phase 2 未成功注入）

    Parameters
    ----------
    source_infos : list of (source_path, output_path)
        Phase 1 返回的源文件路径对
    """
    log("")
    log("=" * 55)
    log("[Phase 3] 过滤低质量配置 (config_quality < 0) ...")

    total_before = 0
    total_after = 0
    total_removed = 0

    for sp, output_path in source_infos:
        if not os.path.exists(output_path):
            continue

        with open(output_path, 'r', encoding='utf-8') as f:
            records = json.load(f)

        before = len(records)
        total_before += before

        # 统计缺失 config_quality 的记录
        missing_cq = 0
        kept = []
        for rec in records:
            cq = rec.get("config_quality")
            if cq is None:
                missing_cq += 1
                kept.append(rec)  # 缺少字段则保留（不误删）
            elif cq >= 0:
                kept.append(rec)
            # else: cq < 0 → 丢弃

        after = len(kept)
        removed = before - after
        total_after += after
        total_removed += removed

        if missing_cq:
            log(f"    [警告] {os.path.basename(output_path)}: "
                f"{missing_cq} 条记录缺少 config_quality (已保留)")

        if removed > 0:
            _save_cache_atomic(kept, output_path)
            log(f"    [过滤] {os.path.basename(output_path)}: "
                f"{before} → {after} (移除 {removed} 条低质量配置)")
        else:
            log(f"    [跳过] {os.path.basename(output_path)}: 无低质量配置需要移除")

    log(f"[Phase 3 完成] 总计 {total_before} → {total_after}, "
        f"移除 {total_removed} 条低质量配置")


# ===================================================================
# 主入口
# ===================================================================

if __name__ == "__main__":
    t_start = time.time()

    # Phase 1
    source_infos = phase1_process_records()

    # Phase 2
    phase2_inject_difficulty(source_infos)

    # Phase 3
    phase3_filter_low_quality(source_infos)

    elapsed = time.time() - t_start
    log(f"")
    log(f"[完成] 总耗时 {elapsed:.1f}s")
    log("配置记录统一处理已圆满完成！")
