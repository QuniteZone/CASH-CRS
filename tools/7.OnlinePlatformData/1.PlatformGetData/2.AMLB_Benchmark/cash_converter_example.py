#!/usr/bin/env python3
"""
CASH 知识库数据转换脚本
将 OpenML/AMLB 数据转换为 CASH 标准格式

数据来源:
- AMLB Task Suites: OpenML Study 271 (分类), 269 (回归)
- AMLB Flow IDs: uploader=869 (AMLB 团队上传的部分 benchmark 结果)
- 算法性能数据: OpenML Evaluations API
"""

import openml
import pandas as pd
import json
import numpy as np
from pathlib import Path


# =============================================
# 已验证的 AMLB Flow 信息（uploader=869）
# =============================================
AMLB_FLOWS = {
    15509: "autosklearn",
    16114: "tpot",
    16115: "h2oautoml",
    16116: "autoweka",
    16118: "randomforest",
    16119: "tunedrandomforest",
}


# =============================================
# 1. 获取 AMLB 任务
# =============================================

def fetch_amlb_tasks(task_type='classification'):
    """获取 AMLB 任务列表"""
    suite_id = 271 if task_type == 'classification' else 269
    suite = openml.study.get_suite(suite_id)
    return suite


def fetch_task_metadata(task_ids):
    """获取任务元数据"""
    tasks_info = openml.tasks.list_tasks(output_format='dataframe')
    return tasks_info[tasks_info['tid'].isin(task_ids)]


# =============================================
# 2. 获取 AMLB 团队评估结果（策略1 - 推荐）
# =============================================

def fetch_amlb_flow_results(flow_ids=None):
    """
    从 AMLB 团队上传的 Flow 中获取评估结果

    返回 CASH 格式: (task_id, framework, task_name, performance, ...)
    """
    if flow_ids is None:
        flow_ids = AMLB_FLOWS

    all_evals = []
    for flow_id, fw_name in flow_ids.items():
        try:
            evals = openml.evaluations.list_evaluations(
                function='predictive_accuracy',
                flows=[flow_id],
                output_format='dataframe',
                size=100
            )
            if len(evals) > 0:
                evals['framework'] = fw_name
                all_evals.append(evals)
                print(f"  {fw_name} (flow {flow_id}): {len(evals)} records")
        except Exception as e:
            print(f"  Flow {flow_id} ({fw_name}): {e}")

    if not all_evals:
        return pd.DataFrame()

    df = pd.concat(all_evals, ignore_index=True)
    return df[['run_id', 'task_id', 'framework', 'data_id', 'data_name',
               'value', 'upload_time']]


def fetch_amlb_flow_results_with_params(flow_ids=None):
    """
    从 AMLB Flow 获取包含超参数设置的评估结果
    """
    if flow_ids is None:
        flow_ids = AMLB_FLOWS

    all_evals = []
    for flow_id, fw_name in flow_ids.items():
        try:
            evals = openml.evaluations.list_evaluations_setups(
                function='predictive_accuracy',
                flows=[flow_id],
                output_format='dataframe',
                size=100,
                parameters_in_separate_columns=True
            )
            if len(evals) > 0:
                evals['framework'] = fw_name
                all_evals.append(evals)
                print(f"  {fw_name}: {len(evals)} records with params")
        except Exception as e:
            print(f"  {fw_name}: {e}")

    if not all_evals:
        return pd.DataFrame()

    return pd.concat(all_evals, ignore_index=True)


# =============================================
# 3. 获取社区评估结果（策略2 - 补充数据）
# =============================================

def fetch_community_evaluations(task_ids, metric='predictive_accuracy',
                                max_per_task=200):
    """
    下载 OpenML 社区提交的评估数据

    CASH 四元组: (dataset, algorithm, hyperparameters, performance)
    """
    records = []

    for tid in task_ids:
        try:
            evals = openml.evaluations.list_evaluations(
                function=metric,
                tasks=[tid],
                output_format='dataframe',
                size=max_per_task
            )

            for _, row in evals.iterrows():
                records.append({
                    'task_id': tid,
                    'data_id': row.get('data_id'),
                    'data_name': row.get('data_name'),
                    'algorithm': row.get('flow_name'),
                    'performance': row.get('value'),
                    'metric': metric,
                    'uploader': row.get('uploader_name'),
                    'setup_id': row.get('setup_id'),
                })
        except Exception as e:
            print(f'Task {tid} failed: {e}')

    return pd.DataFrame(records)


def extract_hyperparams(setup_id):
    """从 setup 中提取超参数"""
    try:
        setup = openml.setups.get_setup(setup_id)
        params = {}
        for hp in setup.parameters:
            params[str(hp.name)] = str(hp.value)
        return json.dumps(params)
    except Exception:
        return '{}'


# =============================================
# 4. 转换为 CASH 标准格式
# =============================================

def to_cash_format(amlb_evals_df):
    """
    将 AMLB 评估结果转换为 CASH 知识库标准格式

    CASH 核心四元组:
    - problem: (task_id, data_name)  ← 问题实例
    - algorithm: framework           ← 算法选择
    - hyperparameters: N/A (需额外获取)
    - performance: value             ← 性能标签
    """
    if amlb_evals_df.empty:
        return pd.DataFrame()

    records = []
    for _, row in amlb_evals_df.iterrows():
        records.append({
            # CASH 核心四元组
            'problem_id': f"openml_task_{row['task_id']}",
            'dataset': row.get('data_name', ''),
            'algorithm': row.get('framework') or row.get('flow_name', ''),
            'hyperparameters': '{}',  # 超参数需通过 setups API 获取
            'performance': row.get('value'),
            'metric': 'predictive_accuracy',
            # 辅助信息
            'framework_version': '',  # 需额外获取
            'task_id': row.get('task_id'),
            'data_id': row.get('data_id'),
        })

    return pd.DataFrame(records)


def convert_amlb_results_to_cash(results_csv):
    """
    将 AMLB results.csv 转换为 CASH 格式
    （适用于从 MinIO 获取的完整 results.csv）
    """
    df = pd.read_csv(results_csv)

    records = []
    for _, row in df.iterrows():
        params = {}
        if pd.notna(row.get('params')):
            try:
                params = json.loads(row['params'])
            except (json.JSONDecodeError, TypeError):
                params = {'raw': str(row['params'])}

        records.append({
            'problem_id': f"task_{row.get('id', '')}",
            'dataset': row.get('task', ''),
            'algorithm': row.get('framework', ''),
            'hyperparameters': json.dumps(params),
            'performance': row.get('result'),
            'metric': row.get('metric', ''),
            'cost_seconds': row.get('duration'),
            'fold': row.get('fold'),
            'framework_version': row.get('version', ''),
            'seed': row.get('seed'),
        })

    return pd.DataFrame(records)


# =============================================
# 主流程
# =============================================

if __name__ == '__main__':
    import sys
    from datetime import datetime

    print("=" * 60)
    print("AMLB → CASH 数据转换")
    print(f"运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # Step 1: 获取套件信息
    print("\n[1/4] 获取 AMLB 任务套件...")
    cls_suite = fetch_amlb_tasks('classification')
    reg_suite = fetch_amlb_tasks('regression')
    print(f"  分类: {len(cls_suite.tasks)} 个任务")
    print(f"  回归: {len(reg_suite.tasks)} 个任务")

    # Step 2: 获取 AMLB Flow 结果
    print("\n[2/4] 获取 AMLB 团队评估结果...")
    amlb_df = fetch_amlb_flow_results()
    if not amlb_df.empty:
        print(f"\n  共 {len(amlb_df)} 条 AMLB 评估记录")
        print(f"  框架: {amlb_df['framework'].unique()}")
        print(f"  涉及任务: {amlb_df['task_id'].nunique()} 个")
        print(f"  性能范围: {amlb_df['value'].min():.4f} - {amlb_df['value'].max():.4f}")

    # Step 3: 转换为 CASH 格式
    print("\n[3/4] 转换为 CASH 格式...")
    cash_df = to_cash_format(amlb_df)

    if not cash_df.empty:
        output_path = 'cash_amlb_data.csv'
        cash_df.to_csv(output_path, index=False)
        print(f"  已保存 {len(cash_df)} 条记录到 {output_path}")
        print(f"\n  CASH 数据预览:")
        print(f"  - 唯一问题(数据集): {cash_df['dataset'].nunique()}")
        print(f"  - 唯一算法(框架):  {cash_df['algorithm'].nunique()}")
        print(f"  - 性能统计:")
        print(f"    min={cash_df['performance'].min():.4f}")
        print(f"    mean={cash_df['performance'].mean():.4f}")
        print(f"    max={cash_df['performance'].max():.4f}")

    # Step 4: 输出摘要
    print("\n[4/4] 生成摘要信息...")
    print(f"""
{'='*60}
  数据采集摘要
{'='*60}
  数据版本:    2019 AMLB Benchmark (Partial)
  数据来源:    OpenML Study 218/271 + Flow IDs
  评估指标:    predictive_accuracy
  抓取结果:
    - AMLB Flow结果: {len(amlb_df) if not amlb_df.empty else 0} 条
    - 覆盖框架:     {list(AMLB_FLOWS.values())}
    - 覆盖任务:     {amlb_df['task_id'].nunique() if not amlb_df.empty else 0} 个
  限制:
    - 仅包含 AMLB 团队上传到 OpenML 的部分 2019 数据
    - 缺少 2024 版 33 个回归任务和 AutoGluon/FLAML/LightAutoML/MLJAR 结果
    - 完整数据需访问 openml1.win.tue.nl/automlbenchmark2023/
  """
          )
