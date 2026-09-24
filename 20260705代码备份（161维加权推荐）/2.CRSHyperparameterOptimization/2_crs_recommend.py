"""
2_crs_recommend.py — 阶段二：CRS 推荐（两阶段检索 + 排序）

两阶段设计：
  Phase 1 — 数据集级相似度检索
    通过加权线性差分（Src-Target 各特征差值 × 系数权重 + intercept）
    计算 Sim 值，从知识库中检索出 top_k_sim 个最相似的数据集。

  Phase 2 — 配置级质量排序
    对 Phase 1 检索出的数据集，按其兼容配置的
    config_score (= NormalizedPerformanceScore - difficulty_score) 降序排列，
    施加同源约束（每数据集最多 n_push 个），取 top_k_config 个配置。
    注：config_score <= 0 的配置已在知识库构建阶段剔除。

  关键技术细节：
    - 知识库只扫描一次，构建内存分组索引后复用。
    - 距离计算按数据集粒度（dataset_distance_cache），不做逐记录计算。
    - 留一法：排除测试集自身及其同系列数据集。
    - 最终输出经过基线补充后保存。
"""

import os
import sys
import math
import time
import json
import traceback
from datetime import datetime
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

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
from Utils.data_utils import get_dataset_series
from Utils.logging_utils import setup_tee_logging as setup_logging

# KB 索引构建，元特征提取，CRS 检索等功能在 DATA/Storage/ 下
from DATA.Storage.kb_index import build_kb_index
from DATA.Storage.feature_extraction import (
    extract_features, load_meta_cache, _META_CACHE,
)
from DATA.Storage.retrieval import (
    csv_name_to_kb_name, build_compatible_algos, generate_baselines,
    compute_sim_weighted,
)

# ===================================================================
# 工具函数
# ===================================================================
def output_path(phase2_dir, file_name):
    """kropt_184.csv → kropt_184_recommendation.json"""
    base = file_name.replace(".csv", "")
    return os.path.join(phase2_dir, f"{base}_recommendation.json")

# csv_name_to_kb_name, build_kb_index → 已迁移到 DATA/Storage/

# ===================================================================
# 步骤 B：对单个测试集执行 CRS 推荐
# ===================================================================
def process_one_test_dataset(
    test_ds, dataset_features, records_by_ds, algo_types_list,
    kb_storage, exp_dir, cfg, excluded_series=None,
    meta_cache=None
):
    """
    对单个测试数据集执行两阶段 CRS 推荐，保存结果 JSON。

    两阶段流程：
      Phase 1: 加权线性差分计算 Sim 值 → 取 top_k_sim 个最相似数据集
      Phase 2: 在检索出的数据集中 → config_score 降序 → 同源约束 n_push → 取 top_k_config 个配置

    Parameters
    ----------
    test_ds : dict          测试集信息（含 file_name, task_type 等）
    dataset_features : dict  KB 数据集特征映射
    records_by_ds : OrderedDict  KB 记录分组
    algo_types_list : list   KB 中出现的算法类型列表
    cfg : dict               配置（从中读取 top_k_sim, top_k_config, n_push 等）
    excluded_series : set    留一法需要排除的数据集系列名集合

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

    # ── 两阶段架构参数 ──
    top_k_sim = cfg.get("retrieval", {}).get("top_k_sim", 30)          # Phase 1
    top_k_config = cfg.get("retrieval", {}).get("top_k_config", 25)    # Phase 2
    n_push = cfg.get("retrieval", {}).get("n_push", 2)                 # Phase 2 同源约束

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

        # -------- 2. 加权线性差分相似度计算 --------
        t_dist = time.time()

        # 从配置读取模型权重系数文件路径
        model_coeff_rel = cfg.get("paths", {}).get("model_weight_coeff", "")
        if not model_coeff_rel:
            _log(f"    [✗] 未配置 model_weight_coeff 路径")
            return False
        model_coeff_path = os.path.join(PROJECT_ROOT, model_coeff_rel)
        if not os.path.exists(model_coeff_path):
            _log(f"    [✗] 模型权重系数文件不存在: {model_coeff_path}")
            return False

        with open(model_coeff_path, "r", encoding="utf-8") as f:
            coeff_raw = json.load(f)

        # 模型 key 为顶层唯一 key（如 "model_weight_coeff"）
        model_key = list(coeff_raw.keys())[0]
        model_data = coeff_raw[model_key]
        coefficients = model_data["coefficients"]
        intercept = model_data.get("intercept", 0.0)

        _log(f"    加载模型 '{model_key}': {len(coefficients)} 个系数, "
             f"intercept={intercept:.6f}")

        dataset_sim_list = compute_sim_weighted(
            target_features, dataset_features, coefficients, intercept,
            excluded_names={kb_name} if kb_name else None,
            excluded_series=excluded_series,
        )

        t_dist = time.time() - t_dist
        _log(f"    加权线性差分: {len(dataset_sim_list)} 个候选数据集, "
             f"{t_dist:.2f}s")

        # 构建与 task_type 兼容的算法索引集合
        compatible_algos = build_compatible_algos(algo_types_list, task_type)

        # ===================================================================
        # Phase 1: 数据集级相似度检索
        # ===================================================================
        t_phase1 = time.time()

        # 取 top_k_sim 个最相似的数据集
        # dataset_sim_list 元素: (ds_name, s_sim, _)
        selected_datasets = dataset_sim_list[:top_k_sim]
        ds_sim_map = {item[0]: item[1] for item in selected_datasets}  # {ds_name: s_sim}

        t_phase1 = time.time() - t_phase1

        # 日志：显示 Sim 值范围
        s_sim_min = selected_datasets[-1][1] if selected_datasets else 0
        s_sim_max = selected_datasets[0][1] if selected_datasets else 0
        _log(f"    Phase 1: {len(dataset_sim_list)} 个候选数据集 → "
              f"取 top-{top_k_sim} 个 "
              f"(sim 范围 [{s_sim_min:.4f}, {s_sim_max:.4f}], "
              f"{t_phase1:.2f}s)")

        # ===================================================================
        # Phase 2: 配置级质量排序
        # ===================================================================
        t_phase2 = time.time()
        phase2_candidates = []  # 元素: (config_score, rid, ds_name, s_sim, algo_idx, config_quality, rank)

        # 记录已遍历的数据集名称（用于日志）
        datasets_with_compat = 0
        datasets_with_cq_gt0 = 0
        total_compat_records = 0

        for ds_name, s_sim, _view_sims in selected_datasets:
            ds_recs = records_by_ds.get(ds_name)
            if ds_recs is None:
                continue

            # 从 array('f') 读取出 NumPy 数组（零拷贝视图，高性能）
            config_qualities_arr = np.frombuffer(memoryview(ds_recs["config_qualities"]), dtype=np.float32)
            ranks_arr = np.frombuffer(memoryview(ds_recs["ranks"]), dtype=np.float32)
            algos_arr = np.frombuffer(memoryview(ds_recs["algos"]), dtype=np.int8)
            ids_list = ds_recs["ids"]

            # 算法兼容性过滤
            compat_mask = np.isin(algos_arr, list(compatible_algos))
            compat_indices = np.where(compat_mask)[0]
            n_compat = len(compat_indices)
            if n_compat == 0:
                continue

            datasets_with_compat += 1
            total_compat_records += n_compat

            # 取出兼容配置的 config_quality（即 config_score）
            compat_cq = config_qualities_arr[compat_indices]

            # 防御性过滤：确保 config_score > 0（知识库构建时已保证，此处为防御）
            cq_gt0_mask = compat_cq > 0
            cq_gt0_indices = compat_indices[cq_gt0_mask]
            n_eligible = len(cq_gt0_indices)
            if n_eligible == 0:
                continue

            datasets_with_cq_gt0 += 1

            # 取出这些合格配置的 config_score
            eligible_cq = config_qualities_arr[cq_gt0_indices]

            # 从每个数据集中最多取 n_push 个得分最高的配置
            if n_eligible <= n_push:
                top_local_idx = np.arange(n_eligible)
            else:
                # np.argpartition O(n) 快速选择前 n_push 大
                top_local_idx = np.argpartition(-eligible_cq, n_push - 1)[:n_push]

            for local_pos in top_local_idx:
                orig_pos = int(cq_gt0_indices[local_pos])
                cq = float(config_qualities_arr[orig_pos])
                rank = float(ranks_arr[orig_pos])
                rid = ids_list[orig_pos]
                algo_idx = int(algos_arr[orig_pos])

                phase2_candidates.append((
                    cq,           # config_score — 主排序键
                    rid,          # 知识库记录 ID
                    ds_name,      # 源数据集名
                    s_sim,        # 该数据集的相似度
                    algo_idx,     # 算法类型索引
                    cq,           # config_quality（与 config_score 相同，保留语义）
                    rank,         # RankScore（保留供下游分析）
                ))

        # 全局按 config_score 降序排列
        phase2_candidates.sort(key=lambda x: -x[0])

        # 施加同源约束 + 取 top_k_config
        final_list = []
        source_count = {}
        for cand in phase2_candidates:
            if len(final_list) >= top_k_config:
                break
            src_ds = cand[2]  # ds_name
            cnt = source_count.get(src_ds, 0)
            if cnt >= n_push:
                continue
            source_count[src_ds] = cnt + 1
            final_list.append(cand)

        t_phase2 = time.time() - t_phase2
        n_final = len(final_list)

        _log(f"    Phase 2: {datasets_with_compat}/{top_k_sim} 数据集有兼容配置, "
              f"{total_compat_records} 条兼容记录 → "
              f"同源约束 n_push={n_push} → 选出 {n_final} 个配置 "
              f"({t_phase2:.2f}s)")

        # ===================================================================
        # 构建输出数据结构
        # ===================================================================
        t_out = time.time()

        # 收集所有涉及的 KB 记录 ID，批量查询超参数
        winning_record_ids = {cand[1] for cand in final_list}  # cand[1] = rid

        hyperparams_cache = {}
        for rid in winning_record_ids:
            rec_full = kb_storage.get(rid)
            if rec_full:
                hp = rec_full.get("Algorithm_Configuration", {}).get("Hyperparameters", {})
                hyperparams_cache[rid] = hp
            else:
                hyperparams_cache[rid] = {}

        # 构建 weights 输出（向后兼容：保留 weights 结构，但只包含一组默认权重）
        # 在旧版中 weights 包含 81 组 (α,β,γ) 的 CRS 结果；
        # 新版改为两阶段排序后，仅输出单一结果，使用组合权重 (α=1, β=0, γ=0)
        # 以 "W_100_000_000" 作为 weight_id 传递数据
        unique_record_ids = set()
        candidate_configs = OrderedDict()

        default_wid = "W_100_000_000"
        top_list = []

        for rank_pos, cand in enumerate(final_list, 1):
            cq, rid, ds_name, s_sim_v, algo_idx, scq_val, s_rank_v = cand
            algo_type = algo_types_list[algo_idx]
            hp = hyperparams_cache.get(rid, {})

            # Phase 2 按 config_score 排序，因此 crs_score = config_score
            crs_val = cq

            top_list.append({
                "config_id": rid,
                "dataset_name": ds_name,
                "crs_score": round(crs_val, 6),
                "s_sim": round(s_sim_v, 6),
                "s_config_quality": round(scq_val, 6),
                "s_rank": round(s_rank_v, 6),
                "rank": rank_pos,
            })

            if rid not in unique_record_ids:
                unique_record_ids.add(rid)
                candidate_configs[rid] = {
                    "algorithm_type": algo_type,
                    "hyperparams": hp,
                    "dataset_name": ds_name,
                    "source_dataset_id": ds_name,
                    "source_type": "recommendation",
                    "recommended_by": [default_wid],
                    "s_sim": round(s_sim_v, 6),
                    "s_config_quality": round(scq_val, 6),
                    "s_rank": round(s_rank_v, 6),
                }

        weight_results = {
            default_wid: {
                "alpha": 1.0,
                "beta": 0.0,
                "gamma": 0.0,
                "top_5": top_list,   # 字段名保留 "top_5" 向后兼容
            }
        }

        t_out = time.time() - t_out
        _log(f"    构建输出: {len(unique_record_ids)} 个唯一配置, {t_out:.2f}s")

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
                # 两阶段耗时统计
                "phase1_time_s": round(t_phase1, 2),
                "phase2_time_s": round(t_phase2, 2),
                "output_build_time_s": round(t_out, 2),
                # Phase 1 统计
                "n_candidate_datasets": len(dataset_sim_list),
                "top_k_sim": top_k_sim,
                "selected_datasets": [
                    {"name": ds, "s_sim": round(sim, 6),
                     "view_sims": vws if vws else None}
                    for ds, sim, vws in selected_datasets
                ],
                # Phase 2 统计
                "total_compat_records": total_compat_records,
                "top_k_config": top_k_config,
                "n_push": n_push,
                "selected_configs_count": n_final,
                # 输出统计（向后兼容字段）
                "total_weight_groups": 1,
                "recommendation_slots": top_k_config,
                "unique_configs_after_dedup": len(unique_record_ids),
                "baseline_configs_added": len(baseline_configs),
                "kb_dataset_excluded": kb_name,
                # 权重结果（向后兼容）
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
        traceback.print_exc()
        return False

# ===================================================================
# 以下函数已迁移到 DATA/Storage/ 模块中：
#   extract_features, load_meta_cache, _META_CACHE
#     → DATA.Storage.feature_extraction
#   compute_sim_weighted, build_compatible_algos, generate_baselines
#     → DATA.Storage.retrieval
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
    test_ds, dataset_features, records_by_ds, algo_types_list, cfg = packed

    from DATA.Storage.cash_storage import KnowledgeBaseStorage
    local_kb = KnowledgeBaseStorage()
    try:
        ok = process_one_test_dataset(
            test_ds, dataset_features, records_by_ds, algo_types_list,
            local_kb, cfg["exp_dir"], cfg,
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
    _log("  Phase2: CRS 推荐（两阶段架构）")
    _log("=" * 70)

    # 加载测试集
    test_data = load_json(config["paths"]["test_sets"])
    if test_data is None:
        _log("[✗] 请先运行 1_select_test_datasets.py 生成测试集信息")
        return False

    test_sets = test_data["test_sets"]
    if limit:
        test_sets = test_sets[:limit]
    # 读取两阶段参数
    top_k_sim = config.get("retrieval", {}).get("top_k_sim", 30)
    top_k_config = config.get("retrieval", {}).get("top_k_config", 25)
    n_push = config.get("retrieval", {}).get("n_push", 2)
    phase2_dir = config["paths"]["phase2_dir"]

    limit_info = f" (限制: 前 {limit} 个)" if limit else ""
    _log(f"[*] 测试集: {len(test_sets)} 个{limit_info}")
    _log(f"[*] 两阶段架构: Phase1 top_k_sim={top_k_sim}, Phase2 top_k_config={top_k_config}, n_push={n_push}")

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
            (td, dataset_features, records_by_ds, algo_types_list, cfg)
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
