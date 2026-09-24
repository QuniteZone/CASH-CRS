"""
b_fetch_evaluations.py — OpenML 评估结果 + 超参数获取脚本

【功能概述】
对 a_discover_openml.py 发现的目标算法 flows，逐一获取其在 OpenML 上的
评估结果（含超参数）。主要流程：
1. 加载发现阶段产生的 flow 列表和任务列表
2. 筛选每个算法的最流行 flow 版本（按评估数量排序）
3. 对每个选中的 flow + 指标组合，批量获取评估结果（含 setup_id）
4. 对唯一的 setup_id 批量获取超参数
5. 将评估结果与超参数合并，保存为中间文件

【输出文件】
- cash_openml_data/temp/pipeline_output/flow_metrics_counts.json   — 🔄 flow×指标评估数量
- cash_openml_data/temp/pipeline_output/selected_flows.json       — 🔄 筛选后的目标 flows
- cash_openml_data/temp/runs_cache/evals_{flow_id}_{metric}.json  — 🔄 flow×指标评估结果缓存
- cash_openml_data/temp/setups_cache/setup_{setup_id}.json        — 🔄 setup 超参数缓存
- cash_openml_data/temp/pipeline_output/merged_evaluations.csv    — 🔄 合并评估总表

【后台运行】
nohup env \
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 \
OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
BLAS_NUM_THREADS=1 \
python b_fetch_evaluations.py > logs_b.log 2>&1 &

# --- 查看进度 ---
tail -f logs_b.log

# --- 查询进程 ---
ps aux | grep b_fetch_evaluations.py | grep -v grep

# --- 杀死进程 ---
pkill -f b_fetch_evaluations.py
"""

import sys
import os
import argparse

_THIS_DIR = os.path.abspath(os.path.dirname(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import openml
from _openml_common import *
from collections import defaultdict

# ===================================================================
# Phase 1: 统计每个 flow × 指标的评估数量
# ===================================================================
def count_flow_metric_evaluations(flows: dict, max_flows_per_algo: int = 10):
    """逐个检查 target flow 是否有评估数据，用 parallel_map 并行加速

    策略: 对每个 flow 做单个 list_evaluations(flows=[fid], size=1) 查询。
    每个查询约 1.5s（无数据）~ 3.5s（有数据），5 个 worker 并行，
    ~10 分钟完成全部 1500+ 候选 flows 的检查。

    Args:
        flows: 从 discovery 加载的 flow 字典 {flow_id: info}
        max_flows_per_algo: 每个算法保留的最多版本数

    Returns:
        {flow_id: {status, task_type}} 字典
    """
    log("=" * 60)
    log("[Phase 1/4] 逐个检查有评估数据的 flows（并行加速）...")
    log("=" * 60)

    # 按算法名称分组并判断任务类型
    algo_groups = defaultdict(list)
    for fid, info in flows.items():
        base_name = info['name'].split('.')[-1] if '.' in info['name'] else info['name']
        full_name = info.get('full_name', '')
        is_cls = any(x in full_name for x in ['Classifier', 'SVC', 'BernoulliNB',
                     'GaussianNB', 'MultinomialNB', 'LinearDiscriminantAnalysis',
                     'QuadraticDiscriminantAnalysis'])
        is_reg = any(x in full_name for x in ['Regressor', 'Regression', 'SVR'])
        task_type = 'cls' if is_cls else ('reg' if is_reg else 'unknown')
        info['_task_type'] = task_type
        algo_groups[base_name].append((int(fid), info))

    count_file = os.path.join(PIPELINE_OUTPUT_DIR, "flow_metrics_counts.json")
    cached_counts = load_json_if_exists(count_file)
    if cached_counts:
        log(f"  [缓存] 已有统计结果，跳过 Phase 1")
        return cached_counts

    # 每算法取前 20 个最新版本
    fids_to_check = []
    for algo_name, flow_list in algo_groups.items():
        sorted_flows = sorted(flow_list, key=lambda x: -x[1]['version'])
        for fid, info in sorted_flows[:20]:
            fids_to_check.append((int(fid), info['_task_type']))

    log(f"  共 {len(flows)} 个 target flow，检查前 20 版本/算法 = {len(fids_to_check)} 个...")

    # 定义单个 flow 检查函数
    def check_one_flow(fid_task):
        fid, task_type = fid_task
        # 选择合适的指标
        metrics_to_try = ['predictive_accuracy']
        if task_type == 'reg':
            metrics_to_try = ['r2']
        elif task_type == 'unknown':
            metrics_to_try = ['predictive_accuracy', 'r2']

        for metric in metrics_to_try:
            try:
                evals = openml.evaluations.list_evaluations(
                    function=metric, flows=[fid], size=1,
                    offset=0, output_format='dataframe'
                )
                if evals is not None and not evals.empty:
                    return fid
            except Exception:
                pass
            time.sleep(0.1)
        return None

    # 并行执行
    results = parallel_map(
        lambda ft: check_one_flow(ft),
        fids_to_check,
        max_workers=5,
        desc="检查 flow 评估数据"
    )

    valid_fids = set()
    for fid_task, result in results:
        if result is not None:
            valid_fids.add(result)

    log(f"  [完成] {len(valid_fids)}/{len(fids_to_check)} 个 target flow 有评估数据")

    # 从有评估的 flow 中，每算法选最新版本
    counts = {}
    n_selected = 0
    for algo_name, flow_list in algo_groups.items():
        sorted_flows = sorted(flow_list, key=lambda x: -x[1]['version'])
        valid = [(fid, info) for fid, info in sorted_flows if fid in valid_fids]
        if not valid:
            continue
        for fid, info in valid[:max_flows_per_algo]:
            counts[str(fid)] = {
                'status': 'selected',
                'task_type': info['_task_type'],
                'n_candidates': len(valid),
            }
            n_selected += 1

    log(f"  最终选取 {len(counts)} 个 flows（每算法最多 {max_flows_per_algo} 个，来自 {len(algo_groups)} 个算法）")

    # 打印选取摘要（仅显示有选取的算法）
    for algo_name, flow_list in algo_groups.items():
        valid = [(fid, info) for fid, info in flow_list if fid in valid_fids]
        if valid:
            sel_count = sum(1 for fid, _ in valid[:max_flows_per_algo] if str(fid) in counts)
            if sel_count > 0:
                log(f"    {algo_name}: 选取 {sel_count}/{len(valid)} 个有评估的版本")

    save_json_atomic(counts, count_file, indent=2)
    return counts


# ===================================================================
# Phase 2: 筛选目标 flows
# ===================================================================
def select_target_flows(flows: dict, counts: dict, max_flows_per_algo: int = 10):
    """筛选目标 flows，按算法分组后选取最新版本

    Args:
        flows: 所有目标 flows
        counts: Phase 1 的计数结果
        max_flows_per_algo: 每算法最多保留版本数

    Returns:
        {flow_id: info} 筛选后的 flows
    """
    log("\n" + "=" * 60)
    log("[Phase 2/4] 筛选目标 flows...")
    log("=" * 60)

    selected_file = os.path.join(PIPELINE_OUTPUT_DIR, "selected_flows.json")
    cached = load_json_if_exists(selected_file)
    if cached:
        log(f"  [缓存] 已有筛选结果: {len(cached)} 个 flows")
        return cached

    # 仅保留 Phase 1 确认有评估数据的 flows
    valid_fids = set(int(fid) for fid in counts.keys())
    flows_filtered = {fid: info for fid, info in flows.items()
                      if int(fid) in valid_fids}
    log(f"  Phase 1 确认有评估的 flows: {len(flows_filtered)}/{len(flows)}")

    if not flows_filtered:
        log("  [错误] 没有 flow 有评估数据！管道无法继续。")
        return {}

    # 按算法名称分组
    algo_groups = defaultdict(list)
    for fid, info in flows_filtered.items():
        base_name = info['name'].split('.')[-1] if '.' in info['name'] else info['name']
        algo_groups[base_name].append((fid, info))

    selected = {}
    for algo_name, flow_list in algo_groups.items():
        # 按版本号降序排列
        sorted_flows = sorted(flow_list, key=lambda x: -x[1]['version'])

        for fid, info in sorted_flows[:max_flows_per_algo]:
            # 确定任务类型
            full_name = info['full_name']
            name = info['name']
            is_cls = any(x in full_name for x in ['Classifier', 'SVC', 'BernoulliNB',
                         'GaussianNB', 'MultinomialNB', 'LinearDiscriminantAnalysis',
                         'QuadraticDiscriminantAnalysis'])
            is_reg = any(x in full_name for x in ['Regressor', 'Regression', 'SVR'])
            # 也检查 name 字段
            if not is_cls and not is_reg:
                is_cls = any(x in name for x in ['Classifier', 'SVC', 'NB', 'LDA', 'QDA'])
                is_reg = any(x in name for x in ['Regressor', 'SVR'])
            if is_cls:
                task_type = 'classification'
            elif is_reg:
                task_type = 'regression'
            else:
                task_type = 'unknown'

            selected[str(fid)] = {
                'flow_id': fid,
                'full_name': info['full_name'],
                'name': info['name'],
                'version': info['version'],
                'task_type': task_type,
            }

    log(f"  筛选后: {len(selected)} 个 flows (来自 {len(flows_filtered)} 候选)")

    # 按算法统计
    algo_counts = defaultdict(int)
    for fid, info in selected.items():
        base_name = info['name'].split('.')[-1]
        algo_counts[base_name] += 1
    log(f"  涉及算法: {len(algo_counts)} 个")
    for name, cnt in sorted(algo_counts.items()):
        log(f"    {name}: {cnt} 个版本")

    save_json_atomic(selected, selected_file, indent=2)
    return selected


# ===================================================================
# Phase 3: 获取评估结果
# ===================================================================
def fetch_evaluations_for_flow(flow_id: int, flow_info: dict,
                                metrics: list,
                                batch_size: int = 1000,
                                max_records: int = 50000):
    """获取单个 flow 在多个指标下的评估结果

    策略: 不使用 parameters_in_separate_columns，而是获取 setup_id
    后单独获取超参数。

    Args:
        flow_id: flow ID
        flow_info: flow 信息
        metrics: 要获取的指标列表
        batch_size: 每批大小
        max_records: 每个指标最多获取记录数

    Returns:
        {metric: DataFrame} 字典，或 None（全部失败）
    """
    task_type = flow_info.get('task_type', 'unknown')
    flow_name = flow_info.get('name', f'flow_{flow_id}')
    results = {}

    for metric in metrics:
        # 检查缓存
        cache_file = os.path.join(RUNS_CACHE_DIR, f"evals_{flow_id}_{metric}.json")
        cached = load_json_if_exists(cache_file)
        if cached:
            log(f"    [缓存] flow {flow_id} × {metric}: {len(cached)} 条")
            results[metric] = pd.DataFrame(cached)
            continue

        log(f"    [获取] {flow_name} (flow={flow_id}) × {metric}...")
        all_records = []
        offset = 0
        page = 0
        empty_pages = 0

        while len(all_records) < max_records:
            page += 1
            try:
                batch = retry_api_call(
                    openml.evaluations.list_evaluations_setups,
                    function=metric,
                    flows=[flow_id],
                    size=batch_size,
                    offset=offset,
                    output_format='dataframe',
                    parameters_in_separate_columns=False
                )
            except Exception as e:
                log(f"      [异常] page {page}: {str(e)[:80]}")
                empty_pages += 1
                if empty_pages >= 3:
                    break
                offset += batch_size
                continue

            if batch is None or batch.empty:
                empty_pages += 1
                if empty_pages >= 2:
                    break
                offset += batch_size
                continue

            empty_pages = 0
            # 转换为记录
            records = batch.to_dict('records')
            all_records.extend(records)
            offset += len(batch)

            if len(all_records) % 5000 == 0:
                log(f"      → 已获取 {len(all_records)} 条...")

            if len(batch) < batch_size:
                break

            time.sleep(0.3)

        if all_records:
            log(f"      [完成] {len(all_records)} 条记录")
            # 保存缓存
            save_json_atomic(all_records, cache_file)
            results[metric] = pd.DataFrame(all_records)
        else:
            log(f"      [空] 无数据")

    return results if results else None


def fetch_all_evaluations(selected_flows: dict):
    """获取所有选中 flow 的评估结果

    Args:
        selected_flows: {flow_id: info} 筛选后的 flows
    """
    log("\n" + "=" * 60)
    log("[Phase 3/4] 批量获取评估结果...")
    log("=" * 60)

    total_flows = len(selected_flows)
    completed = 0
    all_evals = []

    # 将 flows 按任务类型分组，批量提交
    cls_flows = {fid: info for fid, info in selected_flows.items()
                 if info['task_type'] == 'classification'}
    reg_flows = {fid: info for fid, info in selected_flows.items()
                 if info['task_type'] == 'regression'}
    unknown_flows = {fid: info for fid, info in selected_flows.items()
                     if info['task_type'] == 'unknown'}

    log(f"  分类 flows: {len(cls_flows)}")
    log(f"  回归 flows: {len(reg_flows)}")
    log(f"  未知类型: {len(unknown_flows)}")

    # 对 unknown 类型，尝试两种指标集
    for name, flow_group, metrics in [
        ("classification", cls_flows, CLASSIFICATION_METRICS),
        ("regression", reg_flows, REGRESSION_METRICS),
        ("unknown_cls", unknown_flows, CLASSIFICATION_METRICS[:4]),
        ("unknown_reg", unknown_flows, REGRESSION_METRICS[:3]),
    ]:
        if not flow_group:
            continue

        log(f"\n  --- {name} flows ({len(flow_group)} 个) ---")

        # 定义 worker
        def process_one_flow(fid_info_pair):
            fid, info = fid_info_pair
            return fetch_evaluations_for_flow(int(fid), info, metrics)

        items = list(flow_group.items())
        flow_results = parallel_map(
            process_one_flow, items,
            max_workers=3, desc=f"获取 {name} flows"
        )

        for (fid, info), result in flow_results:
            completed += 1
            if result:
                for metric, df in result.items():
                    df['flow_id'] = int(fid)
                    df['algorithm'] = info.get('name', '')
                    df['task_type'] = info.get('task_type', name)
                    all_evals.append(df)

            log(f"    [进度] {completed}/{total_flows} flows 完成")

    if not all_evals:
        log("  [警告] 未获取到任何评估结果！")
        return pd.DataFrame()

    merged = pd.concat(all_evals, ignore_index=True)
    log(f"\n  [合并] 共 {len(merged)} 条评估记录")

    # 保存合并结果
    merged_file = os.path.join(PIPELINE_OUTPUT_DIR, "all_evaluations.parquet")
    merged.to_parquet(merged_file, index=False)
    log(f"  [保存] {merged_file}")

    # 同时保存 CSV 预览
    merged_preview = os.path.join(PIPELINE_OUTPUT_DIR, "all_evaluations_preview.csv")
    merged.head(50000).to_csv(merged_preview, index=False)
    log(f"  [保存预览] {merged_preview}")

    return merged


# ===================================================================
# Phase 4: 批量获取超参数
# ===================================================================
def fetch_hyperparameters(evals_df: pd.DataFrame, batch_size: int = 50):
    """批量获取超参数

    从评估结果中提取唯一的 setup_id，批量获取每个 setup 的超参数配置。

    Args:
        evals_df: 评估结果 DataFrame
        batch_size: 每批获取的 setup 数量

    Returns:
        {setup_id: {parameter_name: value}} 字典
    """
    log("\n" + "=" * 60)
    log("[Phase 4/4] 批量获取超参数...")
    log("=" * 60)

    if evals_df.empty or 'setup_id' not in evals_df.columns:
        log("  [跳过] 无 setup_id 列或数据为空")
        return {}

    # 获取唯一的 setup_id
    unique_setups = evals_df['setup_id'].dropna().unique()
    unique_setups = sorted([int(s) for s in unique_setups if s > 0])
    log(f"  唯一 setup 数量: {len(unique_setups)}")

    # 检查已缓存的 setups
    all_params = {}
    to_fetch = []

    for sid in unique_setups:
        cache_file = os.path.join(SETUPS_CACHE_DIR, f"setup_{sid}.json")
        cached = load_json_if_exists(cache_file)
        if cached is not None:
            all_params[sid] = cached
        else:
            to_fetch.append(sid)

    log(f"  缓存命中: {len(all_params)}/{len(unique_setups)}")
    log(f"  需要获取: {len(to_fetch)}")

    # 批量获取
    if to_fetch:
        def fetch_single_setup(sid):
            try:
                setup = retry_api_call(openml.setups.get_setup, setup_id=sid)
                if setup is not None:
                    # 提取参数 — OpenMLParameter 对象需要转换
                    params = {}
                    raw_params = {}
                    if hasattr(setup, 'parameters'):
                        raw_params = setup.parameters
                    elif isinstance(setup, dict):
                        raw_params = setup.get('parameters', setup)
                    # 转换成简单 key-value
                    # 注意: k 是 OpenML 内部参数 ID (整数)，v.parameter_name 才是人类可读的参数名
                    if isinstance(raw_params, dict):
                        for k, v in raw_params.items():
                            param_name = v.parameter_name if hasattr(v, 'parameter_name') else str(k)
                            if hasattr(v, 'value'):
                                params[param_name] = v.value
                            elif hasattr(v, '_value'):
                                params[param_name] = v._value
                            else:
                                params[param_name] = str(v)
                    # 保存缓存
                    cache_file = os.path.join(SETUPS_CACHE_DIR, f"setup_{sid}.json")
                    save_json_atomic(params, cache_file)
                    return params
            except Exception as e:
                log(f"    [失败] setup {sid}: {str(e)[:60]}")
            return None

        results = parallel_map(
            fetch_single_setup, to_fetch,
            max_workers=5, desc="获取 setups"
        )

        for sid, params in results:
            if params is not None:
                all_params[sid] = params

    log(f"  [完成] 共获取 {len(all_params)}/{len(unique_setups)} 个 setup 的超参数")

    # 统计超参数覆盖率
    n_with_params = sum(1 for p in all_params.values() if p and len(p) > 0)
    log(f"  含非空参数: {n_with_params} 个 setup")

    # 保存全集
    params_file = os.path.join(PIPELINE_OUTPUT_DIR, "all_hyperparameters.json")
    save_json_atomic(all_params, params_file)
    log(f"  [保存] {params_file}")

    return all_params


# ===================================================================
# 合并评估结果与超参数
# ===================================================================
def merge_evaluations_with_params(evals_df: pd.DataFrame,
                                   hyperparams: dict) -> pd.DataFrame:
    """将评估结果与超参数合并为 CASH 格式

    Args:
        evals_df: 评估结果 DataFrame
        hyperparams: {setup_id: {param: value}} 超参数字典

    Returns:
        CASH 格式 DataFrame
    """
    log("\n" + "=" * 60)
    log("[合并] 评估结果 × 超参数 → CASH 格式")
    log("=" * 60)

    if evals_df.empty:
        return pd.DataFrame()

    records = []
    total = len(evals_df)

    for idx, row in evals_df.iterrows():
        setup_id = int(row.get('setup_id', 0))
        params = hyperparams.get(setup_id, {}) if setup_id > 0 else {}

        # 构建 dataset_id (name_did 格式)
        data_id = row.get('data_id', '')
        data_name = row.get('data_name', '')
        if data_name and data_id:
            dataset_id = f"{data_name}_{data_id}"
        else:
            dataset_id = f"dataset_{data_id}"

        record = {
            'algorithm': str(row.get('algorithm', '')),
            'flow_id': int(row.get('flow_id', 0)),
            'configuration': params,
            'performance_score': float(row.get('value', 0)),
            'metric': str(row.get('function', '')),
            'task_type': str(row.get('task_type', '')),
            'dataset_id': dataset_id,
            'task_id': int(row.get('task_id', 0)),
            'setup_id': setup_id,
            'run_id': int(row.get('run_id', 0)),
            'data_id': int(data_id) if data_id else 0,
        }
        records.append(record)

        if (idx + 1) % 50000 == 0:
            log(f"    [进度] {idx+1}/{total}")

    result_df = pd.DataFrame(records)
    log(f"  [完成] 共 {len(result_df)} 条 CASH 格式记录")

    # 保存 CSV（configuration dict → JSON 字符串，避免 to_csv 转成 Python repr）
    csv_df = result_df.copy()
    csv_df['configuration'] = csv_df['configuration'].apply(
        lambda x: json.dumps(x) if isinstance(x, dict) else str(x)
    )
    merged_file = os.path.join(PIPELINE_OUTPUT_DIR, "merged_evaluations.csv")
    csv_df.to_csv(merged_file, index=False)
    log(f"  [保存] {merged_file}")

    # 也保存为 JSON（按 dataset_id 分组）
    grouped = {}
    for did, group in result_df.groupby('dataset_id'):
        grouped[did] = group.to_dict('records')

    json_file = os.path.join(PIPELINE_OUTPUT_DIR, "merged_evaluations.json")
    save_json_atomic(grouped, json_file)
    log(f"  [保存] {json_file}")

    return result_df


# ===================================================================
# Main
# ===================================================================
def main():
    parser = argparse.ArgumentParser(description='OpenML 评估结果获取管线')
    parser.add_argument('--quick', action='store_true',
                       help='快速测试模式：只获取 1 个 flow 的 1 个指标')
    args = parser.parse_args()
    quick = args.quick

    log("=" * 60)
    log("OpenML 评估结果获取管线 — b_fetch_evaluations.py")
    if quick:
        log("  *** 快速测试模式 ***")
    log(f"开始时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 60)
    # 自动保存日志文件
    setup_log_file("b_fetch_evaluations")
    log()

    # 加载发现结果
    flows_file = os.path.join(PIPELINE_OUTPUT_DIR, "target_flows.json")
    flows = load_json_if_exists(flows_file)
    if flows is None:
        log("[错误] 请先运行 a_discover_openml.py 进行发现！")
        sys.exit(1)
    log(f"加载 flows: {len(flows)} 个")

    if quick:
        log("[快速模式] 跳过 Phase 1/2，使用 benchmark flow 验证基本功能")
        # 来自 AMLB/OpenML benchmark 的已知工作 flow
        KNOWN_FLOWS = {
            2629: {"name": "RandomForest", "task_type": "classification",
                   "full_name": "sklearn.ensemble._forest.RandomForestClassifier"},
        }
        first_fid = list(KNOWN_FLOWS.keys())[0]
        first_info = KNOWN_FLOWS[first_fid]
        log(f"[快速模式] 使用已知工作 flow: {first_info['name']} (flow_id={first_fid})")
        selected = {str(first_fid): {
            'flow_id': first_fid, 'full_name': first_info['full_name'],
            'name': first_info['name'], 'version': 1,
            'task_type': first_info['task_type'],
        }}
        # 清除可能的空白缓存
        for f in os.listdir(RUNS_CACHE_DIR):
            if f.startswith(f"evals_{first_fid}_"):
                os.remove(os.path.join(RUNS_CACHE_DIR, f))
                log(f"  [清除缓存] {f}")
    else:
        max_flows = 10
        # Phase 1: 统计
        counts = count_flow_metric_evaluations(flows, max_flows_per_algo=max_flows)
        # Phase 2: 筛选
        selected = select_target_flows(flows, counts, max_flows_per_algo=max_flows)
        if not selected:
            log("[错误] 未筛选到任何目标 flow！")
            sys.exit(1)

    # Phase 3: 获取评估结果
    evals_df = fetch_all_evaluations(selected)

    if evals_df.empty:
        log("[错误] 未获取到任何评估结果！")
        sys.exit(1)

    # Phase 4: 获取超参数
    if quick:
        log("[快速模式] 只获取前 5 个 setup 的超参数")
    hyperparams = fetch_hyperparameters(evals_df)

    # 合并
    cash_df = merge_evaluations_with_params(evals_df, hyperparams)

    # 最终统计
    log()
    log("=" * 60)
    log("获取阶段汇总")
    log("=" * 60)
    log(f"  目标 flows:     {len(selected)}")
    log(f"  评估记录数:     {len(evals_df)}")
    log(f"  唯一 setups:    {len(hyperparams)}")
    log(f"  CASH 记录数:    {len(cash_df)}")
    if not cash_df.empty:
        log(f"  涉及数据集:     {cash_df['dataset_id'].nunique()}")
        log(f"  涉及算法:       {cash_df['algorithm'].nunique()}")
        log(f"  指标:           {cash_df['metric'].unique()}")
    log(f"完成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    if quick:
        log("[快速测试通过] b_fetch_evaluations.py 基本功能正常！")
    log(f"[提示] 运行 c_download_datasets.py 下载数据集")


if __name__ == '__main__':
    main()
