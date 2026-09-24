"""
2_crs_recommend.py — 阶段二：CRS 推荐与配置收集（留一法，即去除测集及本身类似数据集，尤其是同系列数据集）

核心逻辑：
  1. 一次全库扫描构建 {dataset_name → records} 的分组索引。
  2. 对 84 个测试集分别计算元特征距离、CRS、取 Top-5（固定数量数的候选权重数）。
  3. 归并去重 + 补充 8 个基线配置。
  4. 输出到 data/phase2_recommendations/。

关键优化：
  - 知识库只扫描一次，构建内存分组索引后复用。
  - 距离计算按数据集粒度（dataset_distance_cache），不做逐记录计算。
  - 数值数据用 array('f') 紧凑存储（4 字节/float），算法类型编码为 byte 索引。
  - 固定数量数的候选权重数用 5 的堆维护 Top-5，内存占用 O(330)。
"""

import os
import sys
import math
import time
import pickle
import heapq
import json
import traceback
from array import array
from datetime import datetime
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

# 带时间戳的日志辅助函数（兼容 utils.py 的 Tee 流机制）
_TS = True  # 控制是否输出时间戳
if _TS:
    _log = lambda msg, **kw: print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}", **kw)
else:
    _log = lambda msg, **kw: print(msg, **kw)

# 路径设置
EXP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(EXP_DIR, "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from Utils.config_loader import load_config
from Utils.json_utils import save_json, load_json
from Utils.data_utils import weight_name, get_dataset_series
from Utils.logging_utils import setup_tee_logging as setup_logging

# 迁移：算法注册表已在 Utils.algorithm_registry 中，函数从新位置导入
from Utils.algorithm_registry import get_registry as _get_registry

# 迁移：KB 索引构建，元特征提取，CRS 检索等功能已迁移到 DATA/Storage/ 下
from DATA.Storage.kb_index import build_kb_index, _approx_mem_mb
from DATA.Storage.feature_extraction import (
    extract_features, load_meta_cache, _META_CACHE, get_kept_features,
)
from DATA.Storage.retrieval import (
    csv_name_to_kb_name, build_compatible_algos, generate_baselines,
)

# ===================================================================
# 工具函数
# ===================================================================
def output_path(phase2_dir, file_name):
    """kropt_184.csv → kropt_184_recommendation.json"""
    base = file_name.replace(".csv", "")
    return os.path.join(phase2_dir, f"{base}_recommendation.json")

# csv_name_to_kb_name, build_kb_index, _approx_mem_mb → 已迁移到 DATA/Storage/

# ===================================================================
# 步骤 B：对单个测试集执行 CRS 推荐
# ===================================================================
def process_one_test_dataset(
    test_ds, dataset_features, records_by_ds, algo_types_list,
    weights, top_k, kb_storage, exp_dir, cfg, excluded_series=None,
    meta_cache=None
):
    """
    对单个测试数据集执行 CRS 推荐，保存结果 JSON。

    Parameters
    ----------
    test_ds : dict          测试集信息（含 file_name, task_type 等）
    dataset_features : dict  KB 数据集特征映射
    records_by_ds : OrderedDict  KB 记录分组
    weights : list          权重组合
    top_k : int             Top-K
    exp_dir : str           实验目录
    cfg : dict              配置
    excluded_series : set   留一法需要排除的数据集系列名集合

    Returns
    -------
    bool 是否成功
    """
    file_name = test_ds["file_name"]
    task_type = test_ds["task_type"]
    kb_name = csv_name_to_kb_name(file_name)
    # 留一法：只排除当前测试集自身及其同系列（由函数内部自动构建）
    if excluded_series is None and cfg.get("retrieval", {}).get("leave_one_out", True):
        series = get_dataset_series(file_name)
        excluded_series = {series} if series else None
        if excluded_series:
            _log(f"    留一法: 排除系列 '{series}'")
    source_dir = cfg["datasets"]["source_dir"]
    phase2_dir = cfg["paths"]["phase2_dir"]
    weight_step = cfg["crs_weights"]["beta"]["step"]
    target_col = test_ds.get("target_col")  # 从测试集信息中获取目标列
    output_file = output_path(phase2_dir, file_name)

    _log(f"  ▶ {file_name}")

    try:
        # -------- 1. 加载 CSV 并提取元特征 --------
        csv_path = os.path.join(source_dir, file_name)
        if not os.path.exists(csv_path):
            _log(f"    [✗] CSV 不存在: {csv_path}")
            return False

        t_feat = time.time()

        target_features = extract_features(csv_path, task_type, target_col, meta_cache)
        if target_features is None:
            _log(f"    [✗] 特征提取失败")
            return False
        t_feat = time.time() - t_feat
        _log(f"    特征提取: {t_feat:.0f}s , 特征数量 {len(target_features)}")

        # -------- 2. 计算到每个 KB 数据集的距离（数据集级别缓存） --------
        t_dist = time.time()
        dataset_distance = {}
        max_dist = 0.0

        for ds_name, ds_feat in dataset_features.items():
            if ds_name == kb_name:
                continue  # 留一法：排除自身
            if excluded_series and get_dataset_series(ds_name) in excluded_series:
                continue  # 留一法：排除同系列
            common_keys = set(target_features.keys()) & set(ds_feat.keys())
            if not common_keys:
                continue

            sq_sum = 0.0
            for k in common_keys:
                v1 = target_features[k]
                v2 = ds_feat[k]
                if v1 is None or (isinstance(v1, float) and math.isnan(v1)):
                    v1 = 0.0
                if v2 is None or (isinstance(v2, float) and math.isnan(v2)):
                    v2 = 0.0
                sq_sum += (float(v1) - float(v2)) ** 2

            dist = math.sqrt(sq_sum)
            dataset_distance[ds_name] = dist
            if dist > max_dist:
                max_dist = dist

        t_dist = time.time() - t_dist
        s_sim_factor = cfg.get("crs", {}).get("s_sim_denom_factor", 0.1)
        s_sim_denom = max(max_dist * s_sim_factor, 1e-10)

        # 构建与 task_type 兼容的算法索引集合
        compatible_algos = build_compatible_algos(algo_types_list, task_type)

        # -------- 3. 计算 CRS（NumPy 向量化）+ 堆维护 Top-K --------
        n_weights = len(weights)
        heaps = [[] for _ in range(n_weights)]

        # 预计算权重数组（向量化 CRS 用）
        _w_alphas = np.array([w["alpha"] for w in weights], dtype=np.float32)
        _w_betas  = np.array([w["beta"]  for w in weights], dtype=np.float32)
        _w_gammas = np.array([w["gamma"] for w in weights], dtype=np.float32)

        # 为每个权重组合预计算：哪些参数是辅助参数（权重为0）
        weight_aux_info = []
        for w in weights:
            # 确定哪些参数权重为0，这些是辅助参数
            aux_include_alpha = (w["alpha"] == 0.0)
            aux_include_beta = (w["beta"] == 0.0)
            aux_include_gamma = (w["gamma"] == 0.0)
            weight_aux_info.append((aux_include_alpha, aux_include_beta, aux_include_gamma))

        t_crs = time.time()
        processed_records = 0

        for ds_name, ds_recs in records_by_ds.items():
            if ds_name == kb_name:
                continue
            if excluded_series and get_dataset_series(ds_name) in excluded_series:
                continue
            if ds_name not in dataset_distance:
                continue

            s_sim = math.exp(-dataset_distance[ds_name] / s_sim_denom)

            # ── NumPy 向量化 CRS ──
            config_qualities_arr = np.frombuffer(memoryview(ds_recs["config_qualities"]), dtype=np.float32)
            ranks_arr = np.frombuffer(memoryview(ds_recs["ranks"]), dtype=np.float32)
            algos_arr = np.frombuffer(memoryview(ds_recs["algos"]), dtype=np.int8)
            ids_list = ds_recs["ids"]
            n_recs = len(ids_list)

            # 兼容性掩码（向量化过滤）
            compat_mask = np.isin(algos_arr, list(compatible_algos))
            n_compat = int(compat_mask.sum())
            if n_compat == 0:
                continue

            # 批量 CRS 矩阵: (n_compat, n_weights)
            # crs[i][w] = α_w·s_sim + β_w·config_quality[i] + γ_w·ranks[i]
            crs_matrix = (s_sim * _w_alphas[None, :] +
                          config_qualities_arr[compat_mask, None] * _w_betas[None, :] +
                          ranks_arr[compat_mask, None] * _w_gammas[None, :])

            # 每个源数据集有且仅有一个候选记录进入堆，避免重复推荐
            n_push = cfg["retrieval"]["n_push"]
            compat_idx_arr = np.where(compat_mask)[0]  # 原始索引映射

            for wi in range(n_weights):
                crs_col = crs_matrix[:, wi]
                # np.argpartition O(n) 快速选择前 n_push 大
                top_local = np.argpartition(-crs_col, n_push - 1)[:n_push]
                for idx in top_local:
                    orig_idx = int(compat_idx_arr[idx])
                    crs_val = float(crs_col[idx])
                    s_config_quality_val = float(config_qualities_arr[orig_idx])
                    s_rank_val = float(ranks_arr[orig_idx])
                    rid = ids_list[orig_idx]

                    # 计算辅助分数：权重为0的参数对应的分数之和
                    aux_include_alpha, aux_include_beta, aux_include_gamma = weight_aux_info[wi]
                    aux_score = 0.0
                    if aux_include_alpha:
                        aux_score += s_sim
                    if aux_include_beta:
                        aux_score += s_config_quality_val
                    if aux_include_gamma:
                        aux_score += s_rank_val

                    # 构建堆元素：(-crs_val, aux_score, rid, ds_name, s_sim, s_config_quality_val, s_rank_val, algo_idx)
                    # 注意：用 -crs_val 作为第一键，这样最小堆就是按 CRS 降序排列
                    # 当 CRS 相同时，aux_score 小的排前面
                    entry = (-crs_val, aux_score, rid, ds_name, s_sim,
                             s_config_quality_val, s_rank_val,
                             int(algos_arr[orig_idx]))

                    if len(heaps[wi]) < top_k:
                        heapq.heappush(heaps[wi], entry)
                    else:
                        # 比较：先比较 -crs_val（即 crs_val），再比较 aux_score
                        if entry < heaps[wi][0]:
                            heapq.heapreplace(heaps[wi], entry)

            processed_records += n_compat

        t_crs = time.time() - t_crs
        _log(f"    距离计算: {t_dist:.0f}s | CRS 计算: {t_crs:.0f}s "
              f"(处理 {processed_records:,} 条兼容记录 × {n_weights} 组权重)")

        # -------- 4. 从堆中提取 Top-K，查询完整信息 --------
        winning_record_ids = set()
        for wi, w in enumerate(weights):
            for item in heaps[wi]:
                winning_record_ids.add(item[2])  # rid 现在在第 3 个位置

        # 批量查 KB
        hyperparams_cache = {}
        for rid in winning_record_ids:
            rec_full = kb_storage.get(rid)
            if rec_full:
                hp = rec_full.get("Algorithm_Configuration", {}).get("Hyperparameters", {})
                hyperparams_cache[rid] = hp
            else:
                hyperparams_cache[rid] = {}

        weight_results = {}
        unique_record_ids = set()
        candidate_configs = OrderedDict()

        for wi, w in enumerate(weights):
            wid = weight_name(w["alpha"], w["beta"], w["gamma"], weight_step)
            top_items = sorted(heaps[wi])  # 堆已经是按优先级排好序的，直接排序即可

            # 同源约束：每个源数据集最多 2 个配置入选 Top-K，
            # 但确保最终能填满 top_k 个（如果有足够配置的话）
            top5_list = []
            source_count = {}
            # 首先尝试用同源约束选 top_k 个
            for item in top_items:
                if len(top5_list) >= top_k:
                    break
                # item 结构：(-crs_val, aux_score, rid, ds_name, s_sim_v, s_config_quality_v, s_rank_v, algo_idx)
                neg_crs_val, aux_score, rid, ds_name, s_sim_v, s_config_quality_v, s_rank_v, algo_idx = item
                crs_val = -neg_crs_val  # 还原 CRS 值
                # 同源约束：跳过已达上限的源数据集
                cnt = source_count.get(ds_name, 0)
                if cnt >= 2:
                    continue
                source_count[ds_name] = cnt + 1
                algo_type = algo_types_list[algo_idx]
                hp = hyperparams_cache.get(rid, {})

                rank_in_list = len(top5_list) + 1
                top5_list.append({
                    "config_id": rid,
                    "dataset_name": ds_name,
                    "crs_score": round(crs_val, 6),
                    "s_sim": round(s_sim_v, 6),
                    "s_config_quality": round(s_config_quality_v, 6),
                    "s_rank": round(s_rank_v, 6),
                    "rank": rank_in_list,
                })

                if rid not in unique_record_ids:
                    unique_record_ids.add(rid)
                    candidate_configs[rid] = {
                        "algorithm_type": algo_type,
                        "hyperparams": hp,
                        "dataset_name": ds_name,
                        "source_dataset_id": ds_name,
                        "source_type": "recommendation",
                        "recommended_by": [wid],
                        "s_sim": round(s_sim_v, 6),
                        "s_config_quality": round(s_config_quality_v, 6),
                        "s_rank": round(s_rank_v, 6),
                    }
                else:
                    if wid not in candidate_configs[rid]["recommended_by"]:
                        candidate_configs[rid]["recommended_by"].append(wid)
            
            # 如果没有填满 top_k，再补充（放松同源约束，继续从 top_items 中选）
            if len(top5_list) < top_k:
                # 记录已经在 top5_list 中的 rid，避免重复
                used_rids = {x["config_id"] for x in top5_list}
                for item in top_items:
                    if len(top5_list) >= top_k:
                        break
                    neg_crs_val, aux_score, rid, ds_name, s_sim_v, s_config_quality_v, s_rank_v, algo_idx = item
                    crs_val = -neg_crs_val
                    if rid in used_rids:
                        continue  # 已经加过了
                    # 放松约束：不管同源了，直接加
                    algo_type = algo_types_list[algo_idx]
                    hp = hyperparams_cache.get(rid, {})
                    rank_in_list = len(top5_list) + 1
                    top5_list.append({
                        "config_id": rid,
                        "dataset_name": ds_name,
                        "crs_score": round(crs_val, 6),
                        "s_sim": round(s_sim_v, 6),
                        "s_config_quality": round(s_config_quality_v, 6),
                        "s_rank": round(s_rank_v, 6),
                        "rank": rank_in_list,
                    })
                    used_rids.add(rid)
                    if rid not in unique_record_ids:
                        unique_record_ids.add(rid)
                        candidate_configs[rid] = {
                            "algorithm_type": algo_type,
                            "hyperparams": hp,
                            "dataset_name": ds_name,
                            "source_dataset_id": ds_name,
                            "source_type": "recommendation",
                            "recommended_by": [wid],
                            "s_sim": round(s_sim_v, 6),
                            "s_config_quality": round(s_config_quality_v, 6),
                            "s_rank": round(s_rank_v, 6),
                        }
                    else:
                        if wid not in candidate_configs[rid]["recommended_by"]:
                            candidate_configs[rid]["recommended_by"].append(wid)

            weight_results[wid] = {
                "alpha": w["alpha"],
                "beta": w["beta"],
                "gamma": w["gamma"],
                "top_5": top5_list,
            }

        _log(f"    去重前: {n_weights * top_k}, 去重后: {len(unique_record_ids)}")

        # -------- 5. 补充基线配置 --------
        baseline_configs = generate_baselines(
            records_by_ds, algo_types_list, kb_name, cfg, kb_storage,
            excluded_series=excluded_series, task_type=task_type
        )
        for bl in baseline_configs:
            bid = bl["config_id"]
            if bid not in candidate_configs:
                candidate_configs[bid] = bl

        _log(f"    基线: +{len(baseline_configs)}, 总计候选: {len(candidate_configs)}")

        # -------- 6. 保存 --------
        output = {
            "file_name": file_name,
            "task_type": task_type,
            "recommendation": {
                "status": "completed",
                "feature_extract_time_s": round(t_feat, 1),
                "crs_compute_time_s": round(t_crs, 1),
                "total_kb_records_scanned": processed_records,
                "total_weight_groups": n_weights,
                "recommendation_slots": n_weights * top_k,
                "unique_configs_after_dedup": len(unique_record_ids),
                "baseline_configs_added": len(baseline_configs),
                "kb_dataset_excluded": kb_name,
                "weights": weight_results,
                "candidate_configs": candidate_configs,
            },
        }
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        save_json(output, output_file)
        _log(f"    [✓] 保存: {output_file}")
        return True

    except Exception as e:
        _log(f"    [✗] 失败: {e}")
        _log("详细错误:")
        return False

# ===================================================================
# 以下函数已迁移到 DATA/Storage/ 模块中：
#   KEPT_FEATURES, _META_CACHE, _META_CACHE_PATH, _load_meta_cache
#     → DATA.Storage.feature_extraction
#   _extract_features
#     → DATA.Storage.feature_extraction (extract_features)
#   _build_compatible_algos
#     → DATA.Storage.retrieval (build_compatible_algos)
#   _generate_baselines
#     → DATA.Storage.retrieval (generate_baselines)
# ===================================================================

# ===================================================================
# 并行处理包装器（子进程独立 KB 连接）
# ===================================================================
def _process_one_task(packed):
    """在子进程中执行单个测试集的 CRS 推荐。

    子进程内新建 KB 连接（fork 后不可共享 SQLite conn），
    _META_CACHE 通过 Copy-on-Write 从父进程继承。
    返回 (file_name, success_bool)。
    """
    test_ds, dataset_features, records_by_ds, algo_types_list = packed[:4]
    weights, top_k, cfg = packed[4:7]

    from DATA.Storage.cash_storage import KnowledgeBaseStorage
    local_kb = KnowledgeBaseStorage()
    try:
        ok = process_one_test_dataset(
            test_ds, dataset_features, records_by_ds, algo_types_list,
            weights, top_k, local_kb, cfg["exp_dir"], cfg,
            meta_cache=_META_CACHE,
        )
        return (test_ds["file_name"], ok)
    finally:
        local_kb.close()


# ===================================================================
# 主流程
# ===================================================================
def main(config, limit=None, partition_idx=None, partition_total=1):
    """
    Phase2 主函数。

    Parameters
    ----------
    config : dict
        实验配置
    limit : int or None
        仅处理前 N 个测试集（用于测试）
    """
    # 设置日志
    log_path = setup_logging(config["paths"]["log_dir"], "phase2")
    _log(f"\n[*] 日志文件: {log_path}\n")

    _log("=" * 70)
    _log("  Phase2: CRS 推荐与配置收集")
    _log("=" * 70)

    # 加载测试集 & 权重
    test_data = load_json(config["paths"]["test_sets"])
    weights = load_json(config["paths"]["weight_groups"])
    if test_data is None:
        _log("[✗] 请先运行 1_select_test_datasets.py 生成候选权重")
        return False
    if weights is None:
        _log("[✗] 请先运行 1_select_test_datasets.py 生成候选权重")
        return False

    test_sets = test_data["test_sets"]
    if limit:
        test_sets = test_sets[:limit]
    top_k = config["retrieval"]["top_k"]
    phase2_dir = config["paths"]["phase2_dir"]

    limit_info = f" (限制: 前 {limit} 个)" if limit else ""
    _log(f"[*] 测试集: {len(test_sets)} 个{limit_info}")
    _log(f"[*] 权重: {len(weights)} 组，每组取 Top-{top_k}")

    # 分区配置（多进程并行处理不同测试集子集）
    if partition_idx is not None and partition_total > 1:
        total_ts = len(test_sets)
        chunk = math.ceil(total_ts / partition_total)
        start = partition_idx * chunk
        end = min(start + chunk, total_ts)
        test_sets = test_sets[start:end]
        _log(f"[*] 分区 {partition_idx+1}/{partition_total}: "
              f"测试集 {start+1}-{end} (共 {end-start} 个)")
    # 留一法由 process_one_test_dataset 内部分别处理（各测试集仅排除自身系列）
    if config.get("retrieval", {}).get("leave_one_out", True):
        _log(f"[*] 留一法: 启用（每测试集仅排除自身及其同系列）")
    else:
        _log(f"[*] 留一法: 禁用")

    # ---- 加载元特征缓存（全局只加载一次） ----
    # 优先加载归一化后的元特征缓存（与 KB 侧保持一致的特征空间）
    meta_norm_cache_path = config.get("paths", {}).get("meta_norm_cache", "")
    if meta_norm_cache_path:
        meta_norm_cache_path = os.path.join(PROJECT_ROOT, meta_norm_cache_path)
        if os.path.exists(meta_norm_cache_path):
            load_meta_cache(meta_norm_cache_path)
            _log(f"[✓] 使用归一化元特征缓存: {meta_norm_cache_path}")
        else:
            _log(f"[!] 归一化元特征缓存不存在: {meta_norm_cache_path}，回退到原始元特征缓存")
            meta_cache_path = config.get("paths", {}).get("meta_cache", "")
            if meta_cache_path:
                meta_cache_path = os.path.join(PROJECT_ROOT, meta_cache_path)
                load_meta_cache(meta_cache_path)
            else:
                _log("[!] 未配置 meta_cache 路径")
    else:
        _log("[!] 未配置 meta_norm_cache 路径，尝试加载原始 meta_cache")
        meta_cache_path = config.get("paths", {}).get("meta_cache", "")
        if meta_cache_path:
            meta_cache_path = os.path.join(PROJECT_ROOT, meta_cache_path)
            load_meta_cache(meta_cache_path)
        else:
            _log("[!] 未配置 meta_cache 路径")

    # ---- 步骤 A：加载知识库索引 ----
    _log("\n[*] 正在加载知识库...")
    from DATA.Storage.cash_storage import KnowledgeBaseStorage
    kb = KnowledgeBaseStorage()

    # 计算 KB 数据库路径（用于判断快照是否过期）
    kb_index_path = config.get("paths", {}).get("kb_index", "")
    kb_index_path = os.path.join(PROJECT_ROOT, kb_index_path) if kb_index_path else None
    db_path = os.path.join(PROJECT_ROOT, "DATA/Storage/cash_kb.db")

    dataset_features, records_by_ds, algo_types_list, total_records = build_kb_index(
        kb, index_path=kb_index_path, db_path=db_path
    )
    # KB 保持打开，后续需要按 record_id 查 hyperparams

    _log(f"    算法类型 ({len(algo_types_list)}): {algo_types_list}")

    # 读取并行 worker 数（默认 16，与 3_run_configs.py 保持一致）
    n_workers = config.get("evaluation", {}).get("parallel_workers", 16)
    _log(f"[*] 并行 workers: {n_workers}")
    start_t = time.time()

    # ---- 步骤 B：并行处理所有测试集 ----
    completed = 0
    skipped = 0
    failed = 0

    # 构建待处理任务列表（跳过已有输出的）
    pending_tasks = []
    for test_ds in test_sets:
        file_name = test_ds["file_name"]
        out_path = output_path(phase2_dir, file_name)
        if os.path.exists(out_path):
            skipped += 1
            _log(f"  [SKIP] {file_name}")
            continue
        pending_tasks.append(test_ds)

    _log(f"[*] 待处理数据集: {len(pending_tasks)} 个 (跳过 {skipped} 个)")

    if pending_tasks:
        # cfg 中额外注入 exp_dir 供子进程使用
        cfg = dict(config)
        cfg["exp_dir"] = EXP_DIR
        packed_args = [
            (td, dataset_features, records_by_ds, algo_types_list,
             weights, top_k, cfg)
            for td in pending_tasks
        ]

        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            fut_map = {executor.submit(_process_one_task, p): p[0]["file_name"]
                       for p in packed_args}
            done_count = 0
            total = len(packed_args)
            for fut in as_completed(fut_map):
                done_count += 1
                try:
                    fname, ok = fut.result()
                    if ok:
                        completed += 1
                    else:
                        failed += 1
                except Exception as e:
                    failed += 1
                    _log(f"  [✗] {fut_map[fut]} 子进程异常: {e}")

                if done_count % 10 == 0 or done_count == total:
                    elapsed = time.time() - start_t
                    remain = (elapsed / done_count) * (total - done_count) if done_count > 0 else 0
                    _log(f"  进度: {done_count}/{total} (OK {completed}, "
                          f"fail {failed}) | 已耗时 {elapsed:.0f}s | "
                          f"预估剩余 {remain:.0f}s")

    # ---- 汇总 ----
    kb.close()
    total_t = time.time() - start_t
    _log(f"\n{'=' * 70}")
    _log(f"  Phase2 完成")
    _log(f"  成功: {completed}, 跳过: {skipped}, 失败: {failed}")
    _log(f"  总耗时: {total_t:.0f}s ({total_t/60:.1f} 分钟)")
    _log(f"{'=' * 70}")
    return failed == 0
if __name__ == "__main__":
    import argparse
    _parser = argparse.ArgumentParser()
    _parser.add_argument("--limit", type=int, default=None, help="仅处理前 N 个测试集")
    _parser.add_argument("--partition-idx", type=int, default=None,
                        help="分区索引（从0开始）")
    _parser.add_argument("--partition-total", type=int, default=1,
                        help="总分区数")
    _args = _parser.parse_args()
    config = load_config()
    main(config, limit=_args.limit,
         partition_idx=_args.partition_idx,
         partition_total=_args.partition_total)

"""
使用方式： 开 4 个终端同时跑：

# 终端1
python 2_crs_recommend.py --partition-idx 0 --partition-total 4

# 终端2
python 2_crs_recommend.py --partition-idx 1 --partition-total 4

# 终端3
python 2_crs_recommend.py --partition-idx 2 --partition-total 4

# 终端4
python 2_crs_recommend.py --partition-idx 3 --partition-total 4



nohup python 2_crs_recommend.py > logs/run_phase2.log 2>&1 &

tail -f logs/run_phase2.log

查询进程：


ps aux | grep 2_crs_recommend
或者更精准只看 python 进程：


ps aux | grep "[2]_crs_recommend"
杀死进程：


kill 609027
如果杀不掉，强制杀：


kill -9 609027

"""
