"""
_pipeline_common.py — CASH 数据处理管线共享工具模块

【功能概述】
本模块是 CASH 数据处理管线的共享工具层，为 2.0.PrecomputeDatasetScores.py 和
2.1.ProcessRecordData.py 提供公共依赖。所有归一化逻辑、metric 分类、辅助函数等
均在此处定义一次，双方通过 import 使用，实现"单一定义、零重复"的设计目标。

【核心功能】
1. Metric 极性判断 — 根据指标名称关键字（如 loss/error → 越小越好，acc/f1 → 越大越好）
   动态判断指标的优化方向（is_lower_better）
2. Metric 优先级排序 — 为多指标数据集选择最优指标（f1 > balanced_accuracy > accuracy > ...）
   （select_best_metric、get_metric_priority）
3. 配置记录归一化 — 对同一 (dataset_id, metric) 分组内的全部记录进行：
   - 极性对齐（统一为越大越好方向）
   - 按 metric 类型分治归一化（r2 / neg_log_loss+neg_rmse / other）
   - IQR 异常值过滤（Q1 - 3*IQR）
   - RankScore 排名计算
   （process_metric_group）
4. difficulty_score 归一化 — 将 XGBoost/RF 原始评估得分与配置记录在完全相同的
   归一化参考系下对齐（normalize_difficulty_score）
5. Dataset → metric_info 映射构建 — 从 6 个原始源 JSON 构建查找表
   （build_dataset_metric_from_raw）
6. 原子写入缓存工具（_save_cache_atomic）

【实现逻辑】
- 在模块加载时用带时间戳的 print 替换 builtins.print，使所有日志输出自动标注时间
- 通过 _classify_metric() 将指标分为 r2 / neg_log_loss / neg_rmse / other 四类，
  每类使用不同的归一化策略
- _normalize_r2()：负值直接删除，正值保持原值
- _normalize_neg_metric()：IQR 去异常值 → per-dataset min-max 映射到 [0,1]
- _normalize_other()：负值删除，正值保持原值（accuracy、f1 等天然在 [0,1] 区间）
- 路径配置通过 _PROJECT_ROOT 自动定位，6 个原始源 JSON 路径集中定义

2.0.PrecomputeDatasetScores.py 和 2.1.ProcessRecordData.py 的公共依赖。
归一化逻辑、metric 分类、辅助函数等均在此处定义一次，双方 import 使用。
"""

import json
import os
import time
import sys
import logging
from collections import Counter, defaultdict

import numpy as np

# 替换 builtins.print — 所有 print 自动带时间戳 + flush
# 放在最前，确保后续所有 import 后的 print 也被覆盖
import builtins as _builtins
_original_print = _builtins.print

def _timestamped_print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    _original_print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}]', *args, **kwargs)

_builtins.print = _timestamped_print

# 导出一个 log 别名（与 print 相同行为），方便代码自文档化
log = _timestamped_print


# ===================================================================
# 项目路径
# ===================================================================
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

OUTPUT_DIR = os.path.join(_PROJECT_ROOT, "DATA/raw_sources", "data")

# 源记录数据文件列表（原始 — 1.VerifyDocumentConsistency.py 产物）
SourceRecordDatasetsPathLists = [
    os.path.join(_PROJECT_ROOT, "tools/1.AutoSklearn/data/1AutoSklearn.json"),
    os.path.join(_PROJECT_ROOT, "tools/2.Exploring One Million/data/1ExploringOne.json"),
    os.path.join(_PROJECT_ROOT, "tools/3.PMLB/data/1PMLB.json"),
    os.path.join(_PROJECT_ROOT, "tools/4.HPOBench/data/1hpobench.json"),
    os.path.join(_PROJECT_ROOT, "tools/5.TabRepo/data/1TabRepo.json"),
    os.path.join(_PROJECT_ROOT, "tools/6.why/data/1WHY.json"),
]

# 源记录数据文件列表（过滤后 — 1.3.FilterRecords.py 产物）
SourceRecordDatasetsPathLists_Filtered = [
    os.path.join(_PROJECT_ROOT, "DATA/raw_sources/data/1AutoSklearn_Filtered.json"),
    os.path.join(_PROJECT_ROOT, "DATA/raw_sources/data/1ExploringOne_Filtered.json"),
    os.path.join(_PROJECT_ROOT, "DATA/raw_sources/data/1PMLB_Filtered.json"),
    os.path.join(_PROJECT_ROOT, "DATA/raw_sources/data/1hpobench_Filtered.json"),
    os.path.join(_PROJECT_ROOT, "DATA/raw_sources/data/1TabRepo_Filtered.json"),
    os.path.join(_PROJECT_ROOT, "DATA/raw_sources/data/1WHY_Filtered.json"),
    # 9_02_RunResult_exchange.py 产物：rs_balancing 的 SUCCESS trial
    # 每个数据集只保留一个指标（分类 roc_auc > f1 > accuracy；
    # 回归 neg_rmse > r2 > neg_mae），与 1*_Filtered.json 同构。
    os.path.join(_PROJECT_ROOT, "DATA/raw_sources/data/9RunResult_Filtered.json"),
]


# ===================================================================
# Metric 极性判断关键字
# ===================================================================
LOWER_IS_BETTER_KEYWORDS = ['loss', 'error', 'mse', 'rmse', 'mae', 'deviance', 'log']
HIGHER_IS_BETTER_KEYWORDS = [
    'acc', 'f1', 'precision', 'recall', 'auc', 'r2',
    'score', 'balanced', 'average_precision',
]

# 指标优先级（数字越小越优先）
METRIC_PRIORITY = [
    ("f1",                 1),
    ("balanced_accuracy",  2),
    ("accuracy",           3),
    ("precision",          4),
    ("recall",             5),
    ("roc_auc",            6),
    ("auc",                7),
    ("average_precision",  8),
    ("neg_log_loss",      20),
    ("neg_rmse",          31),
    ("neg_mse",           32),
    ("neg_mae",           33),
    ("r2",                40),
]
# 按 key 长度降序排列，确保长 key（如 balanced_accuracy）优先于短 key（如 accuracy）匹配
_PRIORITY_SORTED = sorted(METRIC_PRIORITY, key=lambda x: (-len(x[0]), x[1]))


# ===================================================================
# Metric 辅助函数
# ===================================================================

def is_lower_better(metric_name):
    """
    动态判断一个指标是否是"越小越好"。
    neg_ 前缀 → 已被 sklearn 转成越大越好，返回 False。
    """
    metric_lower = str(metric_name).lower()

    if metric_lower.startswith('neg_'):
        return False

    for kw in LOWER_IS_BETTER_KEYWORDS:
        if kw in metric_lower:
            return True

    for kw in HIGHER_IS_BETTER_KEYWORDS:
        if kw in metric_lower:
            return False

    raise ValueError(
        f"【致命错误】遇到未知指标: '{metric_name}'，"
        f"无法判断其极性。请人工修改关键字列表后重试！"
    )


def get_metric_priority(metric_name):
    """返回指标的优先级编号（数字越小越优先），未知返回 999。"""
    name = str(metric_name).lower()
    for key, priority in _PRIORITY_SORTED:
        if key in name:
            return priority
    return 999


def select_best_metric(metric_records_dict):
    """从 {metric_name: [records]} 中选出优先级最高的指标。"""
    best_metric = min(metric_records_dict.keys(), key=get_metric_priority)
    return best_metric, metric_records_dict[best_metric]


def _classify_metric(metric_lower):
    """
    判断 metric 属于哪一类处理策略。

    注意：分类结果只决定**归一化策略**，不决定极性。
    指标名 'log'（AutoSklearn）存的是正的 log-loss（越小越好），
    必须归入 neg_log_loss 走 IQR + min-max；否则会落入 other，
    极性对齐后 _cs < 0 被整组删除。
    """
    _m = str(metric_lower).strip()
    if 'r2' in _m:
        return 'r2'
    if 'log_loss' in _m or _m == 'log':
        return 'neg_log_loss'
    if _m.startswith('neg_') and any(kw in _m for kw in ['rmse', 'mse', 'mae']):
        return 'neg_rmse'
    return 'other'


# 指标名 → 任务类型（用于 2.0 为每个指标选择正确的评估器）
# 顺序有意义：先匹配回归关键字，再匹配分类关键字。
_REGRESSION_METRIC_KEYWORDS = (
    'r2', 'rmse', 'mse', 'mae', 'medae', 'mape',
    'max_error', 'explained_variance',
)
_CLASSIFICATION_METRIC_KEYWORDS = (
    'log_loss', 'accuracy', 'f1', 'precision', 'recall',
    'auc', 'balanced', 'log',
)


def metric_task_type(metric_name, default_task_type=None):
    """
    推断某个指标适用的任务类型。

    同一个数据集可能同时带有分类指标和回归指标（如 cpu_act_761 同时有
    f1_macro / roc_auc / r2）。2.0 必须按**指标**而不是按数据集选择
    评估器，否则回归指标会被送进分类器（或反之），评估器只能静默回退
    到默认指标，导致 difficulty_score 与配置记录不同量纲。

    Parameters
    ----------
    metric_name : str
    default_task_type : str | None
        'other' 类指标无法从名称判断时使用的数据集任务类型。

    Returns
    -------
    str | None
        'classification' / 'regression' / default_task_type
    """
    m = str(metric_name).lower().replace('-', '_').strip()
    if any(k in m for k in _REGRESSION_METRIC_KEYWORDS):
        return 'regression'
    if any(k in m for k in _CLASSIFICATION_METRIC_KEYWORDS):
        return 'classification'
    return default_task_type


def _clamp01(value):
    """把任意浮点值夹到 [0.0, 1.0]。NaN → 0.0。"""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(v):
        return 0.0
    return max(0.0, min(1.0, v))


def iqr_lower_fence(scores):
    """计算 IQR 下界（公式: Q1 - 3 * IQR）。"""
    arr = np.array(scores)
    q1 = float(np.percentile(arr, 25))
    q3 = float(np.percentile(arr, 75))
    iqr = q3 - q1
    return q1 - 3.0 * iqr


# ===================================================================
# 归一化函数
# ===================================================================

def _normalize_r2(records):
    """R²: < 0 删除, ≥ 0 保持原值（并夹到 [0, 1]）。"""
    kept = []
    for rec in records:
        s = rec['_cs']
        if s < 0:
            continue
        rec['NormalizedPerformanceScore'] = round(_clamp01(s), 6)
        kept.append(rec)
    return kept


def _normalize_neg_metric(records):
    """
    neg_log_loss / neg_rmse/neg_mse/neg_mae:
    IQR 去异常值 → per-dataset min-max → NPS
    """
    scores = np.array([rec['_cs'] for rec in records])
    fence = iqr_lower_fence(scores)
    valid_mask = scores >= fence
    kept = [records[i] for i in range(len(records)) if valid_mask[i]]

    if not kept:
        return []

    vals = np.array([rec['_cs'] for rec in kept])
    min_s = float(vals.min())
    max_s = float(vals.max())
    diff = max_s - min_s

    if diff > 0:
        for rec in kept:
            nps = (rec['_cs'] - min_s) / diff
            rec['NormalizedPerformanceScore'] = round(_clamp01(nps), 6)
    else:
        for rec in kept:
            rec['NormalizedPerformanceScore'] = 0.5

    return kept


def _normalize_other(records):
    """
    其他指标（accuracy、f1、precision、roc_auc 等）:
      < 0 → 删除; ≥ 0 → 保持原值，并夹到 [0, 1]。

    这些指标天然位于 [0, 1]，clamp 只用于防御脏数据（例如
    roc_auc 的微小数值误差或异常记录），不改变正常记录。
    """
    kept = []
    for rec in records:
        s = rec['_cs']
        if s < 0:
            continue
        rec['NormalizedPerformanceScore'] = round(_clamp01(s), 6)
        kept.append(rec)
    return kept


def compute_normalization_params(records):
    """
    为 (dataset_id, metric) 组计算归一化参数。

    对 neg_rmse / neg_log_loss 类型返回 IQR 过滤后的 min/max；
    对 r2 / other 类型返回 None（归一化规则固定，无需参数）。

    Returns
    -------
    dict or None
        {classify_type, lower_better, min_valid, max_valid} 或 None
    """
    if not records:
        return None

    metric_raw = str(records[0].get('metric', ''))
    classify = _classify_metric(metric_raw.lower())
    lower_better = is_lower_better(metric_raw)

    # 极性对齐
    for rec in records:
        score = float(rec['performance_score'])
        rec['_cs'] = -score if lower_better else score

    _cs_values = np.array([rec['_cs'] for rec in records])

    if classify in ('neg_log_loss', 'neg_rmse'):
        fence = iqr_lower_fence(_cs_values)
        valid = _cs_values[_cs_values >= fence]
        if len(valid) == 0:
            return None
        return {
            'classify_type': classify,
            'lower_better': lower_better,
            'min_valid': float(valid.min()),
            'max_valid': float(valid.max()),
        }
    else:
        # r2 / other: 规则固定，无需参数
        return None


def process_metric_group(records):
    """
    对同一个 (dataset_id, metric) 分组内的所有记录进行：
      1. 极性对齐
      2. NPS 计算（按 metric 类型分治）
      3. 异常值/负值过滤
      4. RankScore 排名
    """
    if not records:
        return []

    metric_raw = str(records[0].get('metric', ''))
    metric_lower = metric_raw.lower()

    # ---- Step 1: 极性对齐 ----
    for rec in records:
        score = float(rec['performance_score'])
        rec['_cs'] = -score if is_lower_better(metric_raw) else score

    classify = _classify_metric(metric_lower)

    # ---- Step 2: 按类型计算 NPS ----
    if classify == 'r2':
        records = _normalize_r2(records)
    elif classify in ('neg_log_loss', 'neg_rmse'):
        records = _normalize_neg_metric(records)
    else:
        records = _normalize_other(records)

    if not records:
        return []

    # ---- Step 3: 排名 ----
    records.sort(key=lambda r: r['NormalizedPerformanceScore'], reverse=True)
    n = len(records)
    for rank, rec in enumerate(records, 1):
        if n <= 3:
            rec['RankScore'] = round(0.8 * (n - rank + 1) / n, 6)
        else:
            rec['RankScore'] = round((n - rank + 1) / n, 6)

    # 清理临时字段
    for rec in records:
        rec.pop('_cs', None)

    return records


# ===================================================================
# 通用工具
# ===================================================================

def _save_cache_atomic(cache_dict, cache_path):
    """原子写入缓存文件。"""
    tmp_path = cache_path + ".tmp"
    try:
        with open(tmp_path, 'w', encoding='utf-8') as f:
            json.dump(cache_dict, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, cache_path)
    except Exception as e:
        print(f"    [警告] 保存缓存失败: {e}")


# ===================================================================
# Dataset → metric_info 构建（从原始源 JSON）
# ===================================================================

def build_dataset_metric_from_raw(use_filtered=True):
    """
    从 6 个原始/过滤后源 JSON 构建 {dataset_id: metric_info} 查找表。

    与旧版的区别：
      - 返回一个数据集下的**全部**指标（而非仅选出最优指标）
      - 新增 use_filtered 参数：True → 使用 1*_Filtered.json（默认）；
        False → 使用原始 1*.json（兼容旧管线）

    metric_info 结构（全新）:
      {dataset_id: {
          'task_type': str | None,   # 源记录自带的权威任务类型
          'metrics': {metric_name: {
              'metric_name': str,
              'metric_type': str,       # r2 / neg_log_loss / neg_rmse / other
              'lower_better': bool,
              'config_raw_scores': [float, ...],
          }}
      }}

    Returns
    -------
    dict {dataset_id: {task_type: str | None, metrics: {...}}}
    """
    path_list = SourceRecordDatasetsPathLists_Filtered if use_filtered else SourceRecordDatasetsPathLists
    all_groups = defaultdict(lambda: defaultdict(list))
    task_type_votes = defaultdict(Counter)

    for filepath in path_list:
        fname = os.path.basename(filepath)
        if not os.path.exists(filepath):
            # 9RunResult_Filtered.json 由 9_02_RunResult_exchange.py 生成；
            # 尚未生成时跳过，避免整条管线因可选数据源中断。
            log(f"    [跳过] {fname} 不存在")
            continue
        log(f"    [读取] {fname} ...")
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for rec in data:
            ds_id = rec.get('dataset_id')
            metric = rec.get('metric', '')
            if ds_id:
                all_groups[ds_id][metric].append(rec)
                tt = rec.get('task_type')
                if tt in ('classification', 'regression'):
                    task_type_votes[ds_id][tt] += 1

    log(f"    从源 JSON 读取到 {len(all_groups)} 个数据集。")

    cache = {}
    skip_count = 0
    for ds_id, metric_groups in all_groups.items():
        metrics_dict = {}
        for metric_name, records in metric_groups.items():
            try:
                metric_lower = metric_name.lower()
                mtype = _classify_metric(metric_lower)
                lb = is_lower_better(metric_name)
                config_raw_scores = [float(r['performance_score']) for r in records]
                metrics_dict[metric_name] = {
                    'metric_name': metric_name,
                    'metric_type': mtype,
                    'lower_better': lb,
                    'config_raw_scores': config_raw_scores,
                }
            except Exception as e:
                skip_count += 1
                log(f"    [警告] 跳过 {ds_id}/{metric_name}: {e}")
                continue

        if metrics_dict:
            votes = task_type_votes.get(ds_id)
            cache[ds_id] = {
                'task_type': votes.most_common(1)[0][0] if votes else None,
                'metrics': metrics_dict,
            }

    log(f"    完成! 构建 {len(cache)} 个数据集映射" +
        (f"，跳过 {skip_count} 个指标" if skip_count else ""))
    return cache


# ===================================================================
# difficulty_score 归一化（与 config NPS 完全一致的逻辑）
# ===================================================================

def normalize_difficulty_score(raw_value, metric_info):
    """
    对 XGBoost/RF 原始评估得分应用与配置记录完全相同的归一化方法。

    确保 difficulty_score 和 NormalizedPerformanceScore 在相同量纲上可比。
    使用 metric_info 中的 config_raw_scores 推导 IQR fence / min / max 参数。

    Parameters
    ----------
    raw_value : float
        模型原始输出值（如 -15.2 neg_rmse, 0.85 accuracy 等）
    metric_info : dict
        {metric_name, metric_type, lower_better, config_raw_scores}

    Returns
    -------
    float
        归一化后的 difficulty_score，值域 [0, 1]
    """
    mtype = metric_info["metric_type"]
    lower_better = metric_info["lower_better"]
    config_raw = metric_info.get("config_raw_scores") or []

    # ---- Step 1: 极性对齐（同 process_metric_group） ----
    cs = -raw_value if lower_better else raw_value

    # ---- Step 2: 按 metric 类型归一化 ----
    if mtype == "r2":
        return _clamp01(cs)

    elif mtype in ("neg_log_loss", "neg_rmse"):
        if not config_raw:
            # 没有配置记录参考系时无法做 min-max；返回中性值而不是猜 0/1
            return 0.5
        config_cs = np.array([-s if lower_better else s for s in config_raw])
        fence = iqr_lower_fence(config_cs)
        valid = config_cs[config_cs >= fence]
        if len(valid) == 0:
            return 0.5
        min_s = float(valid.min())
        max_s = float(valid.max())
        diff = max_s - min_s
        if diff > 0:
            nps = (cs - min_s) / diff
            return round(_clamp01(nps), 6)
        else:
            return 0.5

    else:  # 'other'
        return round(_clamp01(cs), 6)


def to_bounded_score(raw_value, metric_name):
    """
    把任意量纲的原始得分转换为 [0, 1] 且**越大越好**的分数。

    用于 KB 中的 performance_score 字段。它与 NormalizedPerformanceScore
    不同：NPS 是数据集内相对排名（会拉满 0/1），而本函数是绝对分数，
    只做单调映射，不改变同一数据集内配置之间的相对顺序。

    - neg_rmse / neg_log_loss（极性对齐后 cs ≤ 0）: exp(cs)
      原始 -RMSE = -0.1 → 0.905；-RMSE = -5 → 0.0067。
      数值更差时单调趋近 0，天然落在 (0, 1]。
    - r2 / other: clip(cs, 0, 1)。accuracy、f1、roc_auc 等本就在 [0,1]；
      R² < 0 视为 0（不比均值模型好）。

    Parameters
    ----------
    raw_value : float
        源记录/评估器输出的原始得分（未归一化）
    metric_name : str
        指标名，用于判断极性

    Returns
    -------
    float
        [0, 1] 区间内、越大越好的分数
    """
    try:
        v = float(raw_value)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(v):
        return 0.0

    lower_better = is_lower_better(metric_name)
    cs = -v if lower_better else v
    mtype = _classify_metric(str(metric_name).lower())

    if mtype in ("neg_log_loss", "neg_rmse"):
        # exp 只接受 ≤0 的值；理论上有噪声时按 0 处理（对应满分 1）
        return round(float(np.exp(min(cs, 0.0))), 6)

    return round(_clamp01(cs), 6)
