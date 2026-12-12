"""
LLM-CASH —— 论文 "LLMs as In-Context Meta-Learners for Model and Hyperparameter
Selection"（arXiv:2510.26510, ICLR 2026 投稿）在本项目统一协议下的复现。

官方 demo
---------
``Methods/1.基线相关论文及阅读报告/LLMs as In-Context Meta-Learners for
Model and Hyperparameter Selection.pdf-*/LLM_CASH_demo-main/``

调用方式与 RS / BO / HB / AC / AMG 完全一致（见 ``LLM-CASH/run.py``）::

    optimizer = load_hpo_method("LLMCASH", history=history, cs=cs,
                               exp_config=exp_config)

运行期开关是**本模块的模块级常量**：examples 脚本先给它们赋值、再由工厂在实例化
:class:`LLMCASH` 时读取（与 ``run_amg.py`` 改 ``amg.LLM_*`` 同一套路）。
LLM 的底层调用（OpenAI 兼容接口 + 重试 + JSON 抽取）复用
:func:`baselines.core.llm_client.call_llm`，本文件不再自带一份。

当前状态
--------
历史输入支持显式 ``HistoryPool``、只读 SQLite 转换或 CQ 任务 JSON。
SQLite 转换需要已核实的 dataset_catalog 和 configuration_adapter；不能将
原始 SQLite 目录当作任务 JSON 目录。空历史输入报错，不自动降级 zero-shot。

════════════════════════════════════════════════════════════════════════
  与官方 demo 的差异（必读；论文中应如实说明，而不是当作等价复现）
════════════════════════════════════════════════════════════════════════

1. 【去 Kaggle 化】demo 的 22 个数据集是 Kaggle 任务，元信息来自任务目录下的
   ``metadata.json``，支撑池来自 ``tasks/*/top_10_submissions.json``（含 Kaggle
   私有排行榜的 ``prank`` 列）。本复现改为：目标数据集是本项目统一的本地 CSV
   （``exp_config.csv_path``），任务元信息由 :func:`compute_task_metadata` 从
   CSV **实时提取**（字段结构对齐论文 Appendix C.1）；不存在任何 Kaggle 任务
   目录 / 排行榜 / 提交文件。

2. 【历史 CQ 适配】历史配置仅提供 ``config_quality``（CQ），越大越好；
   不提供历史 loss 或百分位，不保证 CQ 在不同数据集/来源/协议间严格同尺度。
   当前任务仍按 runner 的 loss 评估和选优，不转为 CQ。下方百分位分析工具
   仅用于在线结果的后处理，不参与历史案例构造。这不是原论文评分协议的等价复现。

3. 【搜索空间替换】demo 的网格是 4 个算法族（CatBoost / LGBM / XGBoost / SKMLP）
   的**离散**超参数表（``models/*/hyperparameter_grid.json``）。本项目统一使用
   ``baselines/core/search_space.py`` 的 ``ConfigurationSpace``（23 个算法，含
   连续区间、参数间条件依赖与禁止组合），渲染为"类型 + 区间 + 条件 + 禁止组合"
   （见 :func:`describe_search_space`）；但**输出格式保持论文原样**：
   ``{"models": {算法名: {"columns": [...], "values": [[...], ...]}}}``，每次给出
   恰好 ``N_CONFIGS_PER_QUERY``（默认 10）组不同配置。

4. 【评估协议适配】论文的流水线是"LLM 一次给 10 个模型 → CV bagging → 前馈贪心
   融合 → 一个 blend"。本项目所有基线统一走
   ``baselines/evaluation/runner.py`` 的 ask/tell 单配置循环，因此本实现把
   "一次问 10 个配置"保留下来（存进队列逐条喂给评估循环），使 LLM-CASH 与
   RS / BO / HB / AMG 在**相同评估预算**下可比；**不做融合**（融合是论文的实验
   后处理，不应塞进 ask/tell）。论文每个数据集只查询一次 LLM，本实现因预算对齐
   需要查询 ``ceil(max_iterations / N_CONFIGS_PER_QUERY)`` 次，每次提示词与论文
   一致（不追加"已推荐过 XX 算法"之类的自适应提示 —— 那是 AMG 的做法）。多样性
   由 ``LLM_TEMPERATURE=1.0`` 提供，故默认 ``llm_seed=None``。

5. 【API Key】凭据只从**环境变量或上述模块常量**读取，源码中不硬编码任何密钥：
   ``LLM_CASH_API_KEY`` / ``OPENAI_API_KEY``、``LLM_CASH_BASE_URL`` /
   ``OPENAI_BASE_URL``、``LLM_CASH_MODEL``。

此外，相对 demo 的必要增强（只影响"能否用"，不改变方法本身）：system prompt 的
错别字修正；JSON 修复增加思维链剥离与括号计数匹配；数值越界投影到边界
（**demo 并未实现论文 §3 的这条后处理规则**，本复现补上并在此声明）。

════════════════════════════════════════════════════════════════════════
  降级路径（全部计数、可审计）
════════════════════════════════════════════════════════════════════════

在**连续区间 + 23 个算法**上，LLM 的非法推荐（越界 / 未知类别 / 条件不成立 /
禁止组合）无法完全避免，因此每次查询的 10 个槽位中：LLM 行可用则用 LLM 的配置
（被投影或丢参数的记为 ``partial``）；行缺失/不可用则该槽位用
``cs.sample_configuration()`` 随机兜底。:meth:`LLMCASH.stats` 给出
``llm_config_rate``（最终被评估的配置中真正来自 LLM 的比例），论文中必须如实报告
—— 这与 AMG 的 ``random_fallback_rate`` 同一用意。

════════════════════════════════════════════════════════════════════════
  历史任务池文件格式（meta-informed / Context-Random 的前提）
════════════════════════════════════════════════════════════════════════

每个任务一个 ``*.json``，放在 ``HISTORY_POOL_DIR`` 下（**知识库由用户提供**）::

    {
      "schema_version": 1,
      "task_id": "wine",
      "task_type": "classification",          // classification | regression
      "metric_name": "roc_auc",               // 该任务评估用的指标名
      "metadata": {"dataset": { ... }},       // 与 compute_task_metadata 同构
      "configs": [
        {
          "model": "random_forest",
          "hyperparameters": {"n_estimators": 300, "criterion": "gini"},
          "config_quality": 0.12              // 源任务历史质量，越大越好
        }
      ]
    }

``configs`` 是该任务的"最佳配置"列表（对应 demo 的 ``top_10_submissions.json``；
论文里它们是最终集成的成员，**不是**按分数排序的前 10 名 —— 阅读报告 §二.8 已核实
demo 的 abalone 池里含 ``prank=15.54`` 的成员）。``schema_version`` 不匹配时
:meth:`HistoryPool.from_dir` 会明确报错，而不是静默少加载数据。

**接口预留**：知识库格式若与上表不同，只需写一个
``adapter(raw_dict) -> TaskRecord`` 传给 ``HistoryPool.from_dir``，无需改动本文件。

--------------------------------------------------------------------------
  文件构成（原先的 9 个模块已折叠为一个文件，按下列分区查找）
--------------------------------------------------------------------------
  1. 模块常量（LLM / 运行模式 / 历史池 / 可观测性）
  2. 任务元信息提取        ← 原 metadata.py
  3. 搜索空间桥接          ← 原 space_bridge.py
  4. 提示词构建与回复解析  ← 原 prompt.py
  5. 历史任务池            ← 原 history_pool.py
  6. 百分位排名（p_rank 替代品）← 原 ranking.py
  7. 算法名解析
  8. 主类 LLMCASH          ← 原 llm_cash.py
"""

from __future__ import annotations

import dataclasses
import glob
import json
import os
import random
import re
import time
import sqlite3
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from ConfigSpace import (
    CategoricalHyperparameter,
    Configuration,
    ConfigurationSpace,
    Constant,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
    UnParametrizedHyperparameter,
)
from ConfigSpace.conditions import AndConjunction, OrConjunction

from baselines.core.data import resolve_task_type
from baselines.core.llm_client import call_llm
from baselines.core.search_space import _build_model_subspace, build_search_space
from baselines.core.types import ExperimentConfig, TrialInfo, TrialValue
from baselines.core.utils import derive_dataset_seed, get_logger
from baselines.hpo.base import HPO
from baselines.hpo.ac_repro.transfer import (
    ADAPTER_VERSION, adapt_configuration, adaptation_status, canonical_algorithm,
)

log = get_logger()


# ══════════════════════════════════════════════════════════════════════════
#  1. 模块常量
#     examples 脚本按 ``run_amg.py`` 的套路改这些常量，再由工厂统一实例化。
# ══════════════════════════════════════════════════════════════════════════

# ── LLM 客户端 ──

#: OpenAI 兼容 API 的密钥。留空则由 ``LLM_CASH_API_KEY`` / ``OPENAI_API_KEY`` 兜底。
LLM_API_KEY: str = os.environ.get("LLM_CASH_API_KEY", "")

#: OpenAI 兼容 API 的 base_url。留空则由 ``LLM_CASH_BASE_URL`` /
#: ``OPENAI_BASE_URL`` 兜底；都为空时 SDK 连官方端点（此时 api_key 必须是官方 key）。
LLM_BASE_URL: str = os.environ.get("LLM_CASH_BASE_URL", "")

#: 模型名。论文主实验用 ``deepseek-reasoner``，合成实验用 ``qwen2.5-72b-instruct``。
LLM_MODEL_NAME: str = os.environ.get("LLM_CASH_MODEL", "deepseek-reasoner")

#: 生成温度。demo 的 ``generate_models.py`` 默认 1.0（鼓励一批配置多样化）。
LLM_TEMPERATURE: float = 1.0

#: 单次回复的最大 token 数。demo 未显式设置（依赖服务端默认值）；但一次要输出
#: 10 组配置，过小的上限会截断 JSON，因此显式给一个较大值。
LLM_MAX_TOKENS: int = 8192

#: 请求超时（秒）与重试次数。
LLM_TIMEOUT: int = 300
LLM_MAX_RETRIES: int = 3

#: 每次 ask() 之外，一次 LLM 查询要求给出的配置数量（论文：恰好 10 个）。
N_CONFIGS_PER_QUERY: int = 10

# ── 运行模式 ──

#: 零样本：提示词中不含任何历史任务（k = 0）。
MODE_ZERO_SHOT = "zero_shot"

#: 元信息提示：提示词中注入同类历史任务的元信息 + 其最佳配置（k > 0）。
MODE_META_INFORMED = "meta_informed"

#: Context-Random 消融：注入的历史配置从同一个融合池中**均匀随机**抽取，
#: 与任务相似度无关（论文 Appendix G.1 的对照方法）。
MODE_CONTEXT_RANDOM = "context_random"

VALID_MODES = (MODE_ZERO_SHOT, MODE_META_INFORMED, MODE_CONTEXT_RANDOM)

#: 默认运行模式。**当前复现阶段为 zero-shot**（k = 0）。
#: :meth:`LLMCASH.__post_init__` 在**构造时**读取它，因此 examples 脚本改了立即生效。
DEFAULT_MODE: str = MODE_ZERO_SHOT

# ── 历史任务池 ──

#: 历史任务池目录（内文件格式见模块 docstring）。位置选在
#: ``Methods/data/llm_cash_history_pool/`` 而不是包内，是为了避免与同名模块
#: 形成"同名目录 + 模块"的歧义。该目录默认**不存在**：zero-shot 从不读它。
_HERE = os.path.dirname(os.path.abspath(__file__))          # <Methods>/baselines/hpo
HISTORY_POOL_DIR: str = os.path.join(
    os.path.dirname(os.path.dirname(_HERE)), "data", "llm_cash_history_pool",
)

#: 检索策略：
#:   - ``"all"``        论文原做法：使用**全部**同类任务（不做相似度筛选）
#:   - ``"similarity"`` 按元信息相似度取 top-k（本项目 CRS 方向的接入口）
#:   - ``"random"``     随机取 k 个同类任务（Context-Random 的检索侧对照）
RETRIEVAL_ALL = "all"
RETRIEVAL_SIMILARITY = "similarity"
RETRIEVAL_RANDOM = "random"

VALID_RETRIEVAL_STRATEGIES = (RETRIEVAL_ALL, RETRIEVAL_SIMILARITY, RETRIEVAL_RANDOM)

#: 默认检索条数。论文用"所有同类任务"（主实验中实际 k ≈ 4-5，见阅读报告 §二.8）。
DEFAULT_RETRIEVAL_K: int = 5

#: Context-Random 每次注入的历史配置条数（论文 Appendix G.1：n = 10）。
DEFAULT_CONTEXT_RANDOM_N: int = 10

# ── 可观测性 ──

#: 是否把最终提示词写入 ``outputs/prompts/``（便于论文附录与复核）。
SAVE_PROMPT: bool = True


# ══════════════════════════════════════════════════════════════════════════
#  2. 任务元信息提取（原 metadata.py）
#
#  从本地 CSV 实时生成"任务描述"，替代 demo 的 Kaggle metadata.json，输出字段
#  结构对齐论文 Appendix C.1。元信息描述的是**原始 CSV**（与论文一致），因此本
#  分区自行判定数值/类别列，不依赖 core/data.py 的预处理细节；但 n_train / n_test
#  与 runner.py 实际使用的划分严格一致（同样 test_size / random_state / stratify）。
# ══════════════════════════════════════════════════════════════════════════

#: 兜底测试集比例；正式路径由 ``exp_config.test_size`` 显式传入。
TEST_SIZE = 0.2


def _split_columns(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """把原始特征列分为 (数值列, 类别列)。

    判定规则与 ``core/data.py: _detect_categorical_columns`` 同源：
    object/string/category dtype 视为类别列；数值列中唯一值 ≤ 10 的也视为类别列
    （如 0/1 标记列）—— 这样提示词里报告的就是"真正当作类别用的列"。
    """
    num_cols: list[str] = []
    cat_cols: list[str] = []
    for col in X.columns:
        dtype = X[col].dtype
        if (pd.api.types.is_object_dtype(dtype)
                or pd.api.types.is_string_dtype(dtype)
                or isinstance(dtype, pd.CategoricalDtype)):
            cat_cols.append(col)
        elif pd.api.types.is_numeric_dtype(dtype):
            if X[col].nunique(dropna=False) <= 10:
                cat_cols.append(col)
            else:
                num_cols.append(col)
        else:
            cat_cols.append(col)
    return num_cols, cat_cols


def _split_sizes(
    n_samples: int, y: pd.Series, task_type: str, seed: int,
    test_size: Optional[float] = None,
) -> tuple[int, int]:
    """复算 runner 的 train/test 划分规模（保证与真实评估一致）。"""
    split = TEST_SIZE if test_size is None else float(test_size)
    try:
        from sklearn.model_selection import train_test_split

        stratify = None
        if task_type == "classification":
            y_arr = np.asarray(y)
            if len(np.unique(y_arr)) <= 10:
                stratify = y_arr
        idx = np.arange(n_samples)
        idx_train, idx_test = train_test_split(
            idx, test_size=split, random_state=seed, stratify=stratify,
        )
        return int(len(idx_train)), int(len(idx_test))
    except Exception as exc:  # noqa: BLE001 - 仅用于元信息，不应让实验崩溃
        log.warning("Metadata: could not recompute split sizes (%s); "
                    "falling back to ceil approximation", exc)
        n_test = int(np.ceil(n_samples * split))
        return n_samples - n_test, n_test


def _round(value: Any, ndigits: int = 4) -> Optional[float]:
    """把 numpy 标量安全地转成四舍五入后的 python float。"""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(f):
        return None
    return round(f, ndigits)


def compute_task_metadata(exp_config: ExperimentConfig) -> dict[str, Any]:
    """从 CSV 提取任务元信息（提示词中的"新任务描述"）。

    参数
    ----------
    exp_config : ExperimentConfig
        需包含 ``csv_path``；``dataset`` / ``metric`` / ``target_col`` /
        ``drop_cols`` 可选（缺失时给出与 ``core/data.py`` 一致的兜底行为）。

    返回
    -------
    dict
        ``{"dataset": {...}}`` —— 可直接交给 :func:`json_to_markdown` 渲染。
    """
    csv_path = getattr(exp_config, "csv_path", None)
    if not csv_path:
        raise ValueError(
            "LLM-CASH 需要 ``exp_config.csv_path`` 指向本地 CSV 数据集 "
            "（Kaggle 任务目录已在本复现中移除）。"
        )

    df = pd.read_csv(csv_path)

    drop_cols = getattr(exp_config, "csv_drop_cols", None) or []
    cols_to_drop = [c for c in drop_cols if c in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    target_col = getattr(exp_config, "csv_target_col", None)
    if target_col is None or target_col not in df.columns:
        target_col = df.columns[-1]

    y = df[target_col]
    X = df.drop(columns=[target_col])

    task_type = resolve_task_type(
        csv_path=csv_path,
        task_type=getattr(exp_config, "task_type", "auto"),
        target_col=target_col,
    )

    n_samples = int(len(df))
    n_train, n_test = _split_sizes(
        n_samples, y, task_type,
        seed=int(exp_config.random_state) + int(exp_config.fold_index),
        test_size=getattr(exp_config, "test_size", None),
    )

    # ── 特征统计 ──
    num_cols, cat_cols = _split_columns(X)

    num_ranges: list[float] = []
    for col in num_cols:
        col_num = pd.to_numeric(X[col], errors="coerce")
        if col_num.notna().any():
            num_ranges.append(float(col_num.max() - col_num.min()))
    numerical_range_avg = float(np.mean(num_ranges)) if num_ranges else 0.0

    cat_unique = [int(X[c].nunique(dropna=True)) for c in cat_cols]
    if cat_unique:
        unique_stats = {
            "min": int(np.min(cat_unique)),
            "max": int(np.max(cat_unique)),
            "median": int(np.median(cat_unique)),
            "mode": int(pd.Series(cat_unique).mode().iloc[0]),
        }
    else:
        unique_stats = {"min": 0, "max": 0, "median": 0, "mode": 0}

    # ── 缺失值 ──
    total_missing = int(df.isna().sum().sum())
    total_cells = int(df.shape[0] * df.shape[1])
    missing_data = {
        "has_missing": bool(total_missing > 0),
        "total_missing_values": total_missing,
        "data_density": round(
            1.0 - (total_missing / total_cells) if total_cells else 1.0, 6,
        ),
    }

    dataset_meta: dict[str, Any] = {
        "name": getattr(exp_config, "dataset", "") or "local_dataset",
        "prediction_type": task_type,
        "score_name": getattr(exp_config, "metric", ""),
        "n_train": n_train,
        "n_test": n_test,
        "total_samples": n_samples,
        "train_test_ratio": round(n_train / n_test, 4) if n_test else 0.0,
        "features": {
            "total": int(X.shape[1]),
            "numeric_features": int(len(num_cols)),
            "numerical_range_avg": round(numerical_range_avg, 4),
            "categorical_features": int(len(cat_cols)),
            "unique_values_per_categorical": unique_stats,
        },
        "missing_data": missing_data,
    }

    # ── 目标分布 ──
    if task_type == "regression":
        y_num = pd.to_numeric(y, errors="coerce").dropna()
        dataset_meta["target_values"] = {
            "target_min": _round(y_num.min()),
            "target_max": _round(y_num.max()),
            "target_mean": _round(y_num.mean()),
            "target_median": _round(y_num.median()),
            "target_std": _round(y_num.std()),
            "target_skewness": _round(y_num.skew()),
            "target_kurtosis": _round(y_num.kurtosis()),
        }
    else:
        # 注意：分类时 ``y`` 可能是字符串标签，统计量一律基于"标签"本身，
        # 不含任何排他性的编码假设。
        counts = y.value_counts(dropna=True)
        props = y.value_counts(normalize=True, dropna=True)
        probs = props.to_numpy(dtype=float)
        entropy = float(-np.sum(probs * np.log(probs))) if len(probs) else 0.0
        dataset_meta["target_distribution"] = {
            "n_classes": int(counts.size),
            "min_class_count": int(counts.min()) if len(counts) else 0,
            "max_class_count": int(counts.max()) if len(counts) else 0,
            "median_class_count": int(counts.median()) if len(counts) else 0,
            "majority_class_ratio": round(float(props.max()), 6) if len(props) else 0.0,
            "minority_class_ratio": round(float(props.min()), 6) if len(props) else 0.0,
            "class_entropy": round(entropy, 6),
            "missing_in_target": int(y.isna().sum()),
        }

    log.info(
        "LLM-CASH task metadata: dataset=%s type=%s n_train=%d n_test=%d "
        "features=%d (num=%d, cat=%d)",
        dataset_meta["name"], task_type, n_train, n_test,
        dataset_meta["features"]["total"],
        dataset_meta["features"]["numeric_features"],
        dataset_meta["features"]["categorical_features"],
    )
    return {"dataset": dataset_meta}


def compute_task_metadata_from_training_data(
    exp_config: ExperimentConfig,
    raw_training_data: tuple[pd.DataFrame, pd.Series],
) -> dict[str, Any]:
    """从 runner 提供的原始训练集提取当前任务元信息。"""
    X, y = raw_training_data
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series):
        raise TypeError("raw_training_data 必须是 (DataFrame, Series)")
    if len(X) != len(y) or len(X) == 0:
        raise ValueError("raw_training_data 的特征和目标必须非空且长度一致")
    task_type = getattr(exp_config, "task_type", None)
    if task_type not in {"classification", "regression"}:
        raise ValueError("正式训练元信息需要明确的 task_type")

    num_cols, cat_cols = _split_columns(X)
    num_ranges = []
    for col in num_cols:
        col_num = pd.to_numeric(X[col], errors="coerce")
        if col_num.notna().any():
            num_ranges.append(float(col_num.max() - col_num.min()))
    numerical_range_avg = float(np.mean(num_ranges)) if num_ranges else 0.0
    cat_unique = [int(X[c].nunique(dropna=True)) for c in cat_cols]
    unique_stats = ({
        "min": int(np.min(cat_unique)), "max": int(np.max(cat_unique)),
        "median": int(np.median(cat_unique)),
        "mode": int(pd.Series(cat_unique).mode().iloc[0]),
    } if cat_unique else {"min": 0, "max": 0, "median": 0, "mode": 0})
    total_missing = int(X.isna().sum().sum() + y.isna().sum())
    total_cells = int(len(X) * (X.shape[1] + 1))
    dataset_meta: dict[str, Any] = {
        "name": getattr(exp_config, "dataset", "") or "local_dataset",
        "prediction_type": task_type,
        "score_name": getattr(exp_config, "metric", ""),
        "n_train": int(len(X)), "total_samples": int(len(X)),
        "features": {
            "total": int(X.shape[1]), "numeric_features": int(len(num_cols)),
            "numerical_range_avg": round(numerical_range_avg, 4),
            "categorical_features": int(len(cat_cols)),
            "unique_values_per_categorical": unique_stats,
        },
        "missing_data": {
            "has_missing": bool(total_missing > 0),
            "total_missing_values": total_missing,
            "data_density": round(1.0 - total_missing / total_cells, 6) if total_cells else 1.0,
        },
    }
    if task_type == "regression":
        y_num = pd.to_numeric(y, errors="coerce").dropna()
        dataset_meta["target_values"] = {
            "target_min": _round(y_num.min()), "target_max": _round(y_num.max()),
            "target_mean": _round(y_num.mean()), "target_median": _round(y_num.median()),
            "target_std": _round(y_num.std()), "target_skewness": _round(y_num.skew()),
            "target_kurtosis": _round(y_num.kurtosis()),
        }
    else:
        counts = y.value_counts(dropna=True)
        props = y.value_counts(normalize=True, dropna=True)
        probs = props.to_numpy(dtype=float)
        entropy = float(-np.sum(probs * np.log(probs))) if len(probs) else 0.0
        dataset_meta["target_distribution"] = {
            "n_classes": int(counts.size),
            "min_class_count": int(counts.min()) if len(counts) else 0,
            "max_class_count": int(counts.max()) if len(counts) else 0,
            "median_class_count": int(counts.median()) if len(counts) else 0,
            "majority_class_ratio": round(float(props.max()), 6) if len(props) else 0.0,
            "minority_class_ratio": round(float(props.min()), 6) if len(props) else 0.0,
            "class_entropy": round(entropy, 6),
            "missing_in_target": int(y.isna().sum()),
        }
    return {"dataset": dataset_meta}


# ══════════════════════════════════════════════════════════════════════════
#  3. 搜索空间桥接（原 space_bridge.py）
#
#  LLM-CASH 与统一搜索空间之间的**唯一**接口：
#    出（渲染）→ 提示词里可读的空间描述 + LLM 必须填写的 JSON 骨架；
#    入（构造）→ 把 LLM 返回的每一行数值映射回合法 Configuration。
#
#  "入"要处理三类"非法但常见"的推荐：
#    数值越界              投影到最近的合法边界（论文 §3 后处理规则①；
#                          **官方 demo 并未实现该规则**，本复现补上并在此声明）
#    类别取值不在候选中    丢弃该参数（回退默认值），并计入 rejected 审计
#    条件不成立/禁止组合   条件不成立的参数整体省略；禁止组合把违规参数回退默认值
#    LLM 未给出的参数      填默认值（**必需**：ConfigSpace 的
#                          ``Configuration(cs, values=...)`` 不自动补默认值，只要有
#                          一个激活的参数缺取值就抛 ActiveHyperparameterNotSetError；
#                          demo 的离散网格每行都是全量参数，所以没遇到这个问题）
#
#  **不硬编码任何算法名 / 参数名 / 取值范围**：算法集合取自 ``__choice__``，参数与
#  区间、条件与禁止组合均取自调用方实际传入的 ``ConfigurationSpace``，
#  因此公共空间或调用方限制变化时，本分区与提示词自动跟随。
# ══════════════════════════════════════════════════════════════════════════

#: 由空间固定、LLM 不可更改的超参数类型（``Constant`` 是
#: ``UnParametrizedHyperparameter`` 的子类）。
_FIXED_TYPES = (UnParametrizedHyperparameter, Constant)

#: ``_match_categorical_choice`` 的"未命中"哨兵（不能用 None，None 可能是合法值）。
_NO_MATCH = object()


def get_model_subspace(
    model_name: str, task_type: Optional[str] = None,
) -> ConfigurationSpace:
    """返回规范空间中任务相关的未加前缀子空间。"""
    return _build_model_subspace(model_name, task_type)


def is_tunable(hp: Any) -> bool:
    """该超参数是否可由 LLM 指定（``Constant`` / 固定值不算）。"""
    return not isinstance(hp, _FIXED_TYPES)


def _describe_hyperparameter(hp: Any, name: str) -> str:
    """把传入空间的单个超参数渲染成一行可读描述。"""
    if isinstance(hp, UniformFloatHyperparameter):
        log_flag = ",log" if hp.log else ""
        return f"{name}(float,{hp.lower}-{hp.upper}{log_flag})"
    if isinstance(hp, UniformIntegerHyperparameter):
        log_flag = ",log" if hp.log else ""
        return f"{name}(int,{hp.lower}-{hp.upper}{log_flag})"
    if isinstance(hp, CategoricalHyperparameter):
        return f"{name}(categorical:{','.join(str(c) for c in hp.choices)})"
    return f"{name}(fixed={hp.default_value})"


def _condition_children(cond: Any) -> list[Any]:
    """返回条件（或合取条件）的子超参数，兼容 ConfigSpace 新旧 API。

    ConfigSpace 1.x 移除了 ``Condition.get_children()``，叶条件与合取条件
    都只暴露单数属性 ``.child``；旧版则通过 ``get_children()`` 返回列表。
    合取条件在语义上也只有唯一子参数，因此两种 API 结果一致。
    """
    child = getattr(cond, "child", None)
    if child is not None:
        return [child]
    return list(cond.get_children())


def _forbidden_literals(clause: Any) -> list[Any]:
    """返回禁止子句中的原子条件，兼容 ConfigSpace 新旧 API。

    ConfigSpace 1.x 用 ``.dlcs`` 取代 ``get_descendant_literal_clauses()``；
    单条原子禁止条件本身没有子条件，直接返回自身。
    """
    dlcs = getattr(clause, "dlcs", None)
    if dlcs is not None:
        return list(dlcs)
    if hasattr(clause, "get_descendant_literal_clauses"):
        return list(clause.get_descendant_literal_clauses())
    return [clause]


def _is_forbidden(clause: Any, values: dict) -> bool:
    """判断取值是否违反禁止子句，兼容 ConfigSpace 新旧 API。

    ConfigSpace 1.x 将 ``is_forbidden(values, strict=False)`` 改为
    ``is_forbidden_value(values)``，两者对未知取值的处理一致（不判违规）。
    """
    if hasattr(clause, "is_forbidden_value"):
        return clause.is_forbidden_value(values)
    return clause.is_forbidden(values, strict=False)


def describe_search_space(cs: ConfigurationSpace, model_names: list[str]) -> str:
    """描述实际传入的空间，不重建规范子空间或修改参数定义域。"""
    lines: list[str] = []
    for model_name in model_names:
        prefix = model_name + "__"
        hp_desc = [
            _describe_hyperparameter(hp, hp.name[len(prefix):])
            for hp in cs.values() if hp.name.startswith(prefix)
        ]
        conditions = [str(cond) for cond in cs.get_conditions()
                      if any(child.name.startswith(prefix)
                             for child in _condition_children(cond))]
        forbidden = [str(clause) for clause in _relevant_forbidden(cs, model_name)]
        line = f"the hyperparameters of {model_name} are: " + "; ".join(hp_desc) + ";"
        if conditions:
            line += "\n  conditions: " + "; ".join(conditions) + ";"
        if forbidden:
            line += "\n  forbidden combinations: " + "; ".join(forbidden) + ";"
        lines.append(line)
    return "\n".join(lines)


def build_models_skeleton(cs: ConfigurationSpace, model_names: list[str]) -> dict[str, Any]:
    """从实际空间生成输出骨架；固定参数保留在描述中，但不作为可调列。"""
    models: dict[str, dict[str, Any]] = {}
    for model_name in model_names:
        prefix = model_name + "__"
        columns = [hp.name[len(prefix):] for hp in cs.values()
                   if hp.name.startswith(prefix) and is_tunable(hp)]
        models[model_name] = {"columns": columns, "values": []}
    return {"models": models}


def format_columns_per_model(models_skeleton: dict) -> str:
    """直接使用输出骨架的列顺序，避免提示词各部分采用不同空间。"""
    return "\n".join(
        f"{model}: {json.dumps(spec['columns'], ensure_ascii=False)}"
        for model, spec in models_skeleton['models'].items()
    )


def _match_categorical_choice(hp: CategoricalHyperparameter, llm_val: Any) -> Any:
    """在类别超参数的合法取值中匹配 LLM 返回值，返回**原始取值对象**。

    统一空间的类别取值类型不一定是字符串（如 ``k_nearest_neighbors.p`` 的取值是整数
    1/2）。若把匹配结果统一转成字符串再塞回 Configuration，ConfigSpace 会因类型不符
    抛 ``IllegalValueError``。
    """
    for choice in hp.choices:
        if str(choice) == str(llm_val):
            return choice
    return _NO_MATCH


def _coerce_value(hp: Any, llm_val: Any) -> tuple[Any, Optional[str]]:
    """把 LLM 给出的单个取值强制转换到超参数定义域。

    返回 ``(value, rejection_reason)``；``value is _NO_MATCH`` 表示无法使用 LLM 的
    取值（调用方回退默认值并记录原因）。
    """
    if not is_tunable(hp):
        return (getattr(hp, "value", getattr(hp, "default_value", None)), None)

    if isinstance(hp, UniformFloatHyperparameter):
        try:
            val = float(llm_val)
        except (TypeError, ValueError):
            return _NO_MATCH, f"{hp.name}: 非数值 {llm_val!r}"
        if not np.isfinite(val):
            return _NO_MATCH, f"{hp.name}: 非有限值 {llm_val!r}"
        if val < hp.lower:
            return hp.lower, f"{hp.name}: {val} < {hp.lower} 投影到下界"
        if val > hp.upper:
            return hp.upper, f"{hp.name}: {val} > {hp.upper} 投影到上界"
        return val, None

    if isinstance(hp, UniformIntegerHyperparameter):
        try:
            val = int(round(float(llm_val)))
        except (TypeError, ValueError, OverflowError):
            return _NO_MATCH, f"{hp.name}: 非整数 {llm_val!r}"
        if val < hp.lower:
            return hp.lower, f"{hp.name}: {val} < {hp.lower} 投影到下界"
        if val > hp.upper:
            return hp.upper, f"{hp.name}: {val} > {hp.upper} 投影到上界"
        return val, None

    if isinstance(hp, CategoricalHyperparameter):
        matched = _match_categorical_choice(hp, llm_val)
        if matched is _NO_MATCH:
            return _NO_MATCH, f"{hp.name}: {llm_val!r} 不在候选 {list(hp.choices)} 中"
        return matched, None

    return _NO_MATCH, f"{hp.name}: 未知超参数类型 {type(hp).__name__}"


def _condition_satisfied(cond: Any, values: dict) -> bool:
    """保留 AND/OR 语义；已失活或缺失的父参数不满足叶条件。"""
    if isinstance(cond, AndConjunction):
        return all(_condition_satisfied(c, values) for c in cond.components)
    if isinstance(cond, OrConjunction):
        return any(_condition_satisfied(c, values) for c in cond.components)
    if hasattr(cond, "satisfied_by_value"):
        # ConfigSpace 1.x：Condition.evaluate() 已由 satisfied_by_value() 取代
        return cond.parent.name in values and cond.satisfied_by_value(values)
    return cond.parent.name in values and cond.evaluate(values)


def _inactive_hyperparameters(cs: ConfigurationSpace, values: dict) -> set[str]:
    """移除失活父参数后继续求解，直到所有后代的激活状态稳定。"""
    remaining = dict(values)
    inactive: set[str] = set()
    while True:
        newly_inactive = {
            child.name
            for cond in cs.get_conditions()
            if not _condition_satisfied(cond, remaining)
            for child in _condition_children(cond)
        } - inactive
        if not newly_inactive:
            return inactive
        inactive.update(newly_inactive)
        for name in newly_inactive:
            remaining.pop(name, None)


def _relevant_forbidden(cs: ConfigurationSpace, model_name: str) -> list[Any]:
    """保留原生禁止子句，包含单值、集合与算法选择门控的组合。"""
    prefix = f"{model_name}__"
    return [
        clause for clause in cs.get_forbiddens()
        if all(literal.hyperparameter.name == '__choice__'
               or literal.hyperparameter.name.startswith(prefix)
               for literal in _forbidden_literals(clause))
    ]


def _fill_active_defaults(
    cs: ConfigurationSpace, values: dict, default_by_name: dict[str, Any],
) -> set[str]:
    """补齐默认值并移除失活参数，返回被移除的参数名供审计。"""
    for name, default in default_by_name.items():
        values.setdefault(name, default)
    inactive = _inactive_hyperparameters(cs, values)
    for name in inactive:
        values.pop(name, None)
    return inactive


def build_configuration(
    full_cs: ConfigurationSpace,
    model_name: str,
    columns: list[str],
    row: list[Any],
) -> tuple[Optional[Configuration], str, list[str]]:
    """把 LLM 给出的一行取值构造成 ``full_cs``（统一空间）中的 Configuration。

    必须在**完整空间**中构造：``TrialHistory.get_array_history()`` 会对 Configuration
    调用 ``get_array()``，只有同一空间的配置才有一致的向量长度。

    参数
    ----------
    full_cs : ConfigurationSpace
        runner 传给优化器的统一空间。
    model_name : str
        ``__choice__`` 的取值（算法名）。
    columns : list of str
        该行对应的参数名（顺序与 ``row`` 一致）。
    row : list
        与 ``columns`` 等长的取值。

    返回
    -------
    (config, status, rejected)
        ``status`` ∈ ``{"ok", "partial", "build_fail"}``；``rejected`` 记录被抛弃/
        投影的取值原因（用于审计与论文中如实报告降级情况）。
    """
    prefix = f"{model_name}__"
    values: dict[str, Any] = {"__choice__": model_name}
    rejected: list[str] = []

    # ── 1. 逐列映射（按超参数定义域强制转换）──
    for index, col in enumerate(columns):
        if index >= len(row):
            break
        hp_name = f"{prefix}{col}"
        hp = full_cs.get_hyperparameter(hp_name) if hp_name in full_cs.get_hyperparameter_names() else None
        if hp is None:
            rejected.append(f"{col}: 不在 {model_name} 的参数表中")
            continue

        value, reason = _coerce_value(hp, row[index])
        if reason:
            rejected.append(reason)
        if value is _NO_MATCH:
            continue  # 该参数缺取值，交由 _fill_active_defaults 补默认值
        if not is_tunable(hp):
            # 该参数在统一空间里被固定（Constant / UnParametrized），LLM 改不了它。
            # 骨架里不会列出这些列；LLM 若仍给了值，如实记录而不是静默改写。
            rejected.append(
                f"{col}: 统一空间中该参数固定为 {value!r}，LLM 的取值被忽略"
            )
        values[hp_name] = value

    # ── 2. 补齐默认值 / 省略条件不成立的参数（见分区顶部说明）──
    default_by_name = {
        hp.name: hp.default_value
        for hp in full_cs.get_hyperparameters()
        if hp.name.startswith(prefix)
    }
    supplied = set(values) - {'__choice__'}
    discarded = _fill_active_defaults(full_cs, values, default_by_name) & supplied

    # ── 3. 禁止组合修复：把违规参数回退默认值后重新求解 ──
    forbidden = _relevant_forbidden(full_cs, model_name)
    for _ in range(len(forbidden) + 1):
        violated = [
            clause for clause in forbidden
            if _is_forbidden(clause, values)
        ]
        if not violated:
            break
        for clause in violated:
            for literal in _forbidden_literals(clause):
                name = literal.hyperparameter.name
                if name in default_by_name:
                    values[name] = default_by_name[name]
                    rejected.append(f"{name}: 违反禁止组合，回退默认值")
        # 回退默认值可能又让某些条件不成立（或让别的参数变为激活），重新求解
        discarded.update(_fill_active_defaults(full_cs, values, default_by_name) & supplied)
    rejected.extend(f"{name}: 条件不成立，忽略推荐值" for name in sorted(discarded))

    # ── 4. 构造 ──
    try:
        config = Configuration(full_cs, values=values)
    except Exception as exc:  # noqa: BLE001 - 非法推荐由调用方随机兜底
        return None, "build_fail", rejected + [f"Configuration 构造失败: {exc}"]

    status = "partial" if rejected else "ok"
    return config, status, rejected


# ══════════════════════════════════════════════════════════════════════════
#  4. 提示词构建与回复解析（原 prompt.py）
#
#  对官方 demo 的忠实移植：
#    demo tabular/prompts/utils.py          → json_to_markdown
#    demo tabular/prompts/create_prompt.py  → create_user_prompt
#    demo tabular/prompts/*_system_prompt.txt → ZERO_SHOT/META_INFORMED_SYSTEM_PROMPT
#    demo tabular/generate_models.py        → extract_models_json
#  必要改动：去 Kaggle 网格、去 prank/mean_score、system prompt 错别字修正、
#  JSON 修复增强（见模块 docstring 的差异 2/3/5）。
# ══════════════════════════════════════════════════════════════════════════


def json_to_markdown(json_data: Union[Dict, List, str], title: str = "JSON Data") -> str:
    """把 JSON 数据渲染成 Markdown（论文所谓"Markdown 编码"的真实实现）。

    层级规则（与 demo 完全一致）：
      - 第 0 层标量 → ``## key`` + 值另起一段
      - 第 1 层及以下标量 → ``**key**: value``
      - 嵌套 dict → ``{"#" * (level+2)} key``
      - list[dict] → Markdown 表格
    """
    if isinstance(json_data, str):
        try:
            json_data = json.loads(json_data)
        except json.JSONDecodeError:
            return "Error: Invalid JSON string provided."

    markdown = f"# {title}\n\n"
    if isinstance(json_data, dict):
        markdown += _process_dict(json_data)
    elif isinstance(json_data, list):
        markdown += _process_list(json_data)
    else:
        markdown += f"{json_data}\n"
    return markdown


def _process_dict(data: Dict, level: int = 0) -> str:
    """把字典转换成 Markdown（demo: ``_process_dict``）。"""
    result = ""
    for key, value in data.items():
        header = "#" * (level + 2) if level < 4 else "######"
        if isinstance(value, dict):
            result += f"{header} {key}\n\n"
            result += _process_dict(value, level + 1)
        elif isinstance(value, list):
            result += f"{header} {key}\n\n"
            result += _process_list(value, level + 1)
        else:
            if level == 0:
                result += f"{header} {key}\n\n{value}\n\n"
            else:
                result += f"**{key}**: {value}\n\n"
    return result


def _process_list(data: List, level: int = 0) -> str:
    """把列表转换成 Markdown（dict 列表 → 表格）（demo: ``_process_list``）。"""
    result = ""
    if data and all(isinstance(item, dict) for item in data):
        all_keys: set = set()
        for item in data:
            all_keys.update(item.keys())
        header = "| " + " | ".join(str(k) for k in all_keys) + " |\n"
        separator = "| " + " | ".join(["---" for _ in all_keys]) + " |\n"
        rows = ""
        for item in data:
            row = "| "
            for key in all_keys:
                cell = str(item.get(key, "")) if item.get(key, "") is not None else ""
                row += cell + " | "
            rows += row + "\n"
        result += header + separator + rows + "\n"
        return result

    for item in data:
        if isinstance(item, dict):
            result += "- " + _process_dict(item, level + 1).replace("\n", "\n  ").strip() + "\n"
        elif isinstance(item, list):
            result += "- " + _process_list(item, level + 1).replace("\n", "\n  ").strip() + "\n"
        else:
            result += f"- {item}\n"
    result += "\n"
    return result


ZERO_SHOT_SYSTEM_PROMPT = """You are a data science expert specializing in model selection and hyperparameter tuning.
You will receive a description of a machine learning task and dataset.
Your task is to propose exactly {n_configs} candidate model configurations by completing a given JSON file that describes the search space, maintaining the same format.
You must output the json with {n_configs} different choices of models and "models" as a key, following exactly the input format JSON: keep each algorithm's "columns" list unchanged, and fill its "values" list with the configurations you propose.
Each row in "values" must contain exactly the values of that algorithm's "columns", in the same order. Do not add any extra column (no scores, no ranks, no ids).
Select models and hyperparameters considering factors such as dataset characteristics and task type.
Don't forget to give exactly {n_configs} different variations and use the given format for the output adding the needed values lists.
A predefined search space (algorithms, hyperparameter types, ranges, conditions and forbidden combinations) will be provided beforehand. Ensure your selections of the {n_configs} configurations adhere to the available hyperparameter choices, respect every listed condition, never produce a forbidden combination, and that the total number of configurations given is {n_configs}."""

META_INFORMED_SYSTEM_PROMPT = """You are a data science expert specializing in model selection and hyperparameter tuning.
You will receive historical task descriptions and configurations with config_quality (CQ). Higher CQ is better on the source task. CQ is historical evidence, not measured performance on the current task, and is not guaranteed to be calibrated across datasets, metrics or protocols. This is a project-specific CQ adaptation. Current-task evaluation still uses loss; do not infer current-task loss from historical CQ.
CQ refers to the original historical configuration and pipeline and was not remeasured after adaptation or omission. Optional provenance fields describe sources, adaptations and omitted preprocessing; they are not tunable parameters. Historical source parameters may differ from the recommendation space; every new candidate must satisfy the supplied target search space.
Your task is to propose exactly {n_configs} candidate model configurations for the new task by completing a given JSON file that describes the search space, maintaining the same format.
You must output the json with {n_configs} different choices of models and "models" as a key, following exactly the input format JSON: keep each algorithm's "columns" list unchanged, and fill its "values" list with the configurations you propose.
Each row in "values" must contain exactly the values of that algorithm's "columns", in the same order. Do not add any extra column (no scores, no ranks, no ids).
Select models and hyperparameters based on the similarity between the new task and previous ones, considering factors such as dataset characteristics, task type, and model performance trends.
Don't forget to give exactly {n_configs} different variations and use the same format as the input.
A predefined search space (algorithms, hyperparameter types, ranges, conditions and forbidden combinations) will be provided beforehand. Ensure your selections of the {n_configs} configurations adhere to the available hyperparameter choices, respect every listed condition, never produce a forbidden combination, and that the total number of configurations given is {n_configs}."""


def get_system_prompt(mode: str, n_configs: int) -> str:
    """按运行模式返回 system prompt（zero-shot / meta-informed 共用模板）。"""
    if mode in (MODE_META_INFORMED, MODE_CONTEXT_RANDOM):
        return META_INFORMED_SYSTEM_PROMPT.format(n_configs=n_configs)
    return ZERO_SHOT_SYSTEM_PROMPT.format(n_configs=n_configs)


def create_user_prompt(
    current_task_meta: dict,
    search_space_desc: str,
    models_skeleton: dict,
    model_names: List[str],
    task_type: Optional[str] = None,
    meta_tasks: Optional[List[dict]] = None,
    n_configs: int = 10,
) -> str:
    """构造 user prompt（demo ``create_prompt.create_user_prompt`` 的移植）。

    参数
    ----------
    current_task_meta : dict
        新任务的元信息（:func:`compute_task_metadata` 的输出，形如
        ``{"dataset": {...}}``）。
    search_space_desc : str
        搜索空间描述（:func:`describe_search_space` 的输出）。
    models_skeleton : dict
        LLM 需要填写的 JSON 骨架（:func:`build_models_skeleton`）。
    model_names : list of str
        该任务下可用的算法名（用于提示列顺序）。
    task_type : str 或 None
        ``"classification"`` / ``"regression"``。
    meta_tasks : list of dict 或 None
        **meta-informed 的预留接口**：历史任务记录列表，每项形如
        ``{"metadata": {...}, "configs": [...]}``（见 :class:`TaskRecord`）。
        为 None 或空表示 zero-shot（k = 0）。
    n_configs : int
        要求 LLM 给出的配置数量（论文：恰好 10）。

    返回
    -------
    str
        完整的 user prompt 文本。
    """
    parts: List[str] = []

    # ── 1. 搜索空间（替代 demo 的"hyperparameter grid"）──
    parts.append("Here is the search space:")
    parts.append(search_space_desc)
    parts.append("")
    parts.append("For each algorithm, the JSON \"columns\" you must provide are:")
    parts.append(format_columns_per_model(models_skeleton))
    parts.append("")

    # ── 2. 历史任务（仅 meta-informed / Context-Random）──
    if meta_tasks:
        # meta-informed 与 Context-Random 共用同一渲染，差别只在"历史记录从融合池里
        # 怎么挑"（见 HistoryPool.retrieve / sample_configs_context_random）。
        parts.append(
            "Here are the descriptions of the past tasks with historical "
            "model configurations and their source-task config_quality (higher is better):"
        )
        for record in meta_tasks:
            task_meta = record.get("metadata") if isinstance(record, dict) else None
            configs = record.get("configs") if isinstance(record, dict) else None
            if task_meta is None or configs is None:
                continue
            parts.append(json_to_markdown(task_meta))
            # demo 用 ``str(models)``（Python repr）注入；此处改用 JSON，
            # 内容等价但更利于模型解析。
            parts.append(json.dumps({"models": configs}, ensure_ascii=False))
            parts.append("")

    # ── 3. 新任务描述 ──
    parts.append("Here is a description of the new task:")
    parts.append(json_to_markdown(current_task_meta))

    # ── 4. 输出格式（给出骨架，要求恰好 n_configs 组）──
    parts.append(
        f"\nHere is the format you must complete "
        f"(fill each algorithm's \"values\" list; give exactly {n_configs} "
        f"configurations in total):"
    )
    parts.append(json.dumps(models_skeleton, indent=2, ensure_ascii=False))

    return "\n".join(parts)


def extract_models_json(text: str) -> Optional[Dict[str, Any]]:
    """从 LLM 回复中抽取 ``{"models": {...}}``。

    解析策略（按顺序尝试，全部失败返回 ``None``）：
      1. 剥离 ``deepseek-reasoner`` 的思维链（取最后一个 ``<｜end▁of▁thinking｜>`` 之后）
      2. ```` ```json ... ``` ```` 围栏（demo 的做法）
      3. 括号计数匹配最外层花括号（demo 的贪婪正则的稳健版本）
      4. 贪婪 ``{...}`` 正则（demo 的兜底做法）

    同时复刻 demo 的小数修复 ``.5`` → ``0.5``（LLM 常给出 ``"alpha": .001`` 这类非法
    JSON）。修复作用于 JSON 文本，可能轻微影响字符串字面量，但 demo 也是这么做的。
    """
    if not text:
        return None

    # ── 1. 剥离思维链 ──
    if "<｜end▁of▁thinking｜>" in text:
        text = text.rsplit("<｜end▁of▁thinking｜>", 1)[-1]

    candidates: List[str] = []

    # ── 2. ```json 围栏 ──
    fenced = re.search(r"```json\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        candidates.append(fenced.group(1))

    # ── 3. 括号计数匹配 ──
    outer = _extract_outer_braces(text)
    if outer:
        candidates.append(outer)

    # ── 4. 贪婪正则（demo 兜底）──
    greedy = re.search(r"(\{.*\})", text, flags=re.DOTALL)
    if greedy:
        candidates.append(greedy.group(1))

    for json_str in candidates:
        fixed = re.sub(r"(?<![\d])\.(\d)", r"0.\1", json_str)
        try:
            parsed = json.loads(fixed)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and isinstance(parsed.get("models"), dict):
            return parsed
    return None


def _extract_outer_braces(text: str) -> Optional[str]:
    """用括号计数取出最外层的 ``{...}``（字符串内的括号做简单跳过）。"""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


# ══════════════════════════════════════════════════════════════════════════
#  5. 历史任务池（原 history_pool.py）
#
#  meta-informed 与 Context-Random 的共同前提。demo 的支撑池来自 Kaggle 任务目录的
#  top_10_submissions.json（含 prank）；本复现整体替换为**用户提供的历史任务池**
#  （知识库），其格式见模块 docstring。
# ══════════════════════════════════════════════════════════════════════════

#: 当前支持的池文件格式版本（见模块 docstring）。
SCHEMA_VERSION = 1


class HistoryPoolError(ValueError):
    """历史任务池缺失或格式不符时抛出（含可操作的修复提示）。"""


@dataclasses.dataclass
class ConfigRecord:
    """CQ 历史证据；来源信息不作为可调参数。"""

    model: str
    hyperparameters: dict[str, Any] = dataclasses.field(default_factory=dict)
    config_quality: Optional[float] = None
    provenance: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_prompt_dict(self) -> dict[str, Any]:
        quality = _as_float(self.config_quality)
        if quality is None or quality < 0 or isinstance(self.config_quality, bool):
            raise HistoryPoolError("历史配置需要有限、非负的 config_quality（允许 0）")
        result = {
            "model": self.model,
            "hyperparameters": self.hyperparameters,
            "config_quality": quality,
        }
        if self.provenance:
            result["provenance"] = dict(self.provenance)
        return result


@dataclasses.dataclass
class TaskRecord:
    """一个历史任务：元信息 + 通过语义核验的历史配置列表。"""

    task_id: str
    task_type: str
    metadata: dict[str, Any]
    configs: list[ConfigRecord] = dataclasses.field(default_factory=list)
    metric_name: str = ""

    def to_prompt_record(self) -> dict[str, Any]:
        """转成 :func:`create_user_prompt` 需要的 ``meta_tasks`` 项。"""
        return {
            "metadata": self.metadata,
            "configs": [c.to_prompt_dict() for c in self.configs],
        }


def _select_history_configs(
    configs: Sequence[ConfigRecord], limit: int, diagnostics: Optional[Counter] = None,
) -> list[ConfigRecord]:
    """按 CQ 降序去重后截断；同分保留输入顺序，重复配置保留最高 CQ 的来源。"""
    ranked = sorted(configs, key=lambda c: c.to_prompt_dict()["config_quality"], reverse=True)
    unique = []
    for config in ranked:
        if any(c.model == config.model and c.hyperparameters == config.hyperparameters
               for c in unique):
            if diagnostics is not None:
                diagnostics["duplicate_configuration"] += 1
            continue
        unique.append(config)
    if diagnostics is not None:
        diagnostics["config_limit"] += max(0, len(unique) - limit)
        diagnostics["accepted"] += min(len(unique), limit)
    return unique[:limit]


def _history_identity(value: str) -> str:
    name = Path(str(value)).stem.casefold()
    name = re.sub(r"_\d+$", "", name)
    previous = None
    while name != previous:
        previous = name
        name = re.sub(r"(?:[-_][a-z]*\d+[a-z]*|\d+)$", "", name)
    return name


def build_local_history_pool(
    kb_path: str, dataset_dir: str, *, task_type: str,
    excluded_task_ids: Iterable[str], max_records: int = 10000,
    max_tasks: int = 5, max_configs_per_task: int = 10,
) -> HistoryPool:
    """只读选择 CASH 案例，逐次从真实 CSV 计算元信息，不读取缓存统计。

    按数据库键确定性有界扫描；任务内按 CQ 降序去重后截断，不保证全库最优。
    保留源算法参数的原始含义和取值，不投影到当前搜索空间、不补默认值。
    源参数允许与推荐空间不同。
    """
    if task_type not in ("classification", "regression"):
        raise ValueError("非法 task_type")
    if min(max_records, max_tasks, max_configs_per_task) <= 0:
        raise ValueError("历史读取和案例上限必须为正数")
    root = Path(dataset_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    excluded = {_history_identity(name) for name in excluded_task_ids}
    counts: Counter = Counter()
    tasks: dict[str, TaskRecord] = {}
    rejected: set[str] = set()
    preprocessing = ("categorical_encoding", "category_coalescence", "imputation",
                     "rescaling", "feature_preprocessor", "data_preprocessor")
    connection = sqlite3.connect(Path(kb_path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        # Project only necessary fields: embedded Meta_Features are never consumed.
        cursor = connection.execute(
            "SELECT key, json_extract(value, '$.Dataset_Meta_Info.Name'), "
            "json_extract(value, '$.Algorithm_Configuration'), "
            "json_extract(value, '$.Performance_Outcomes'), "
            "json_extract(value, '$.Source') FROM kv_store "
            "WHERE json_valid(value) ORDER BY key LIMIT ?", (max_records,))
        for key, name, configuration_json, outcomes_json, source in cursor:
            counts["scanned"] += 1
            if not isinstance(name, str) or Path(name).name != name:
                counts["invalid_dataset_name"] += 1
                continue
            if _history_identity(name) in excluded:
                counts["excluded_task"] += 1
                continue
            if name in rejected:
                continue
            if name not in tasks and len(tasks) >= max_tasks:
                counts["task_limit"] += 1
                continue
            try:
                configuration = json.loads(configuration_json)
                outcomes = json.loads(outcomes_json)
                cq = outcomes.get("Config_Quality")
                quality = _as_float(cq)
                if isinstance(cq, bool) or quality is None or quality < 0:
                    counts["invalid_cq"] += 1
                    continue
                model = configuration["Algorithm"]
                params = configuration["Hyperparameters"]
                if not isinstance(model, str) or not model or not isinstance(params, dict):
                    raise ValueError("invalid configuration")
            except (TypeError, ValueError, KeyError, AttributeError):
                counts["malformed_record"] += 1
                continue
            omitted_preprocessing = {
                k: v for k, v in params.items()
                if any(k == p or k.startswith(p + "_") or k.startswith(p + ":")
                       for p in preprocessing)
            }
            params = {k: v for k, v in params.items() if k not in omitted_preprocessing}
            if name not in tasks:
                path = root / (name if name.endswith(".csv") else name + ".csv")
                if not path.is_file() or path.resolve().parent != root:
                    rejected.add(name)
                    counts["missing_raw_dataset"] += 1
                    continue
                try:
                    columns = pd.read_csv(path, nrows=0).columns
                    target = next((c for c in columns if c.lower() in ("class", "target")), columns[-1])
                    inferred = resolve_task_type(str(path), target_col=target)
                    if inferred != task_type:
                        rejected.add(name)
                        counts["task_type_mismatch"] += 1
                        continue
                    metadata = compute_task_metadata(SimpleNamespace(
                        csv_path=str(path), csv_target_col=target, dataset=name,
                        task_type=inferred, metric="config_quality", random_state=0, fold_index=0,
                    ))
                except (ValueError, KeyError, IndexError, OSError) as exc:
                    rejected.add(name)
                    counts["metadata_error"] += 1
                    log.warning("历史数据 %s 无法提取元信息: %s", name, exc)
                    continue
                # Full-data statistics do not establish the historical train/test split.
                for field in ("n_train", "n_test", "train_test_ratio"):
                    metadata["dataset"].pop(field, None)
                tasks[name] = TaskRecord(name, inferred, metadata, [])
                counts["metadata_extractions"] += 1
            config = ConfigRecord(model, params, quality, {
                "record_id": str(key), "source": source,
                "metric_name": outcomes.get("Original_Metric", ""),
            })
            if omitted_preprocessing:
                config.provenance["omitted_preprocessing"] = omitted_preprocessing
            tasks[name].configs.append(config)
    finally:
        connection.close()
    for task in tasks.values():
        task.configs = _select_history_configs(task.configs, max_configs_per_task, counts)
    pool = HistoryPool(tasks.values())
    pool.diagnostics = dict(counts)
    pool.diagnostics["scan_limit_reached"] = counts["scanned"] == max_records
    log.info("LLM-CASH 历史知识读取: %s", pool.diagnostics)
    return pool


def build_history_pool_from_kb(
    kb_path: str,
    *,
    task_type: str,
    excluded_task_ids: Iterable[str],
    dataset_catalog: dict[str, dict],
    configuration_adapter: Callable[[dict], Optional[ConfigRecord]],
    max_records: int = 10000,
    max_tasks: int = 50,
    max_configs_per_task: int = 10,
) -> HistoryPool:
    """只读、有界转换；adapter 只接受已核实的源流水线映射，否则返回 None。

    catalog 每项显式提供 task_type、metadata、source、metric_name、protocol。
    protocol 是调用方核实的支持组说明，不根据 Source 字符串猜测评估协议。
    在有界扫描内按任务内 CQ 降序去重后截断，不声称全库最优或代表全库覆盖率。
    """
    if task_type not in ("classification", "regression"):
        raise ValueError("非法 task_type")
    if min(max_records, max_tasks, max_configs_per_task) <= 0:
        raise ValueError("历史读取和案例上限必须为正数")
    excluded = {_history_identity(x) for x in excluded_task_ids}
    counts: Counter = Counter()
    tasks: dict[str, TaskRecord] = {}
    uri = Path(kb_path).resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        cursor = connection.execute("SELECT key, value FROM kv_store ORDER BY key LIMIT ?", (max_records,))
        for key, value in cursor:
            counts["scanned"] += 1
            try:
                raw = json.loads(value)
                name = raw["Dataset_Meta_Info"]["Name"]
                if _history_identity(name) in excluded:
                    counts["excluded_task"] += 1
                    continue
                entry = dataset_catalog.get(name)
                if not entry or entry.get("task_type") != task_type:
                    counts["missing_catalog_or_task_type"] += 1
                    continue
                outcomes = raw["Performance_Outcomes"]
                if (not entry.get("protocol") or not entry.get("source")
                        or not entry.get("metric_name")
                        or raw.get("Source") != entry["source"]
                        or outcomes.get("Original_Metric") != entry["metric_name"]):
                    counts["unsupported_source_metric_protocol"] += 1
                    continue
                cq = outcomes.get("Config_Quality")
                quality = _as_float(cq)
                if isinstance(cq, bool) or quality is None or quality < 0:
                    counts["invalid_cq"] += 1
                    continue
                if name not in tasks and len(tasks) >= max_tasks:
                    counts["task_limit"] += 1
                    continue
                metadata = entry["metadata"]
                if not isinstance(metadata.get("dataset"), dict) or not metadata["dataset"]:
                    counts["missing_metadata"] += 1
                    continue
            except (ValueError, TypeError, KeyError, AttributeError):
                counts["malformed_record"] += 1
                continue
            # Adapter errors are programming errors, not silently rejected data.
            config = configuration_adapter(raw)
            if config is None:
                counts["unverified_configuration"] += 1
                continue
            config = dataclasses.replace(config, config_quality=quality, provenance={
                **config.provenance,
                "record_id": str(key), "source": raw["Source"],
                "metric_name": entry["metric_name"], "protocol": entry["protocol"],
            })
            config.to_prompt_dict()
            if name not in tasks:
                task_metadata = dict(metadata)
                task_metadata["historical_quality"] = {
                    "score_name": "config_quality", "direction": "higher_is_better",
                    "source_metric": entry["metric_name"], "source": entry["source"],
                    "protocol": entry["protocol"],
                    "scope": "source task only; not measured target performance",
                }
                tasks[name] = TaskRecord(name, task_type, task_metadata, [], entry["metric_name"])
            tasks[name].configs.append(config)
    finally:
        connection.close()
    for task in tasks.values():
        task.configs = _select_history_configs(task.configs, max_configs_per_task, counts)
    pool = HistoryPool(tasks.values())
    pool.diagnostics = dict(counts)
    pool.diagnostics["scan_limit_reached"] = counts["scanned"] == max_records
    return pool


class HistoryPool:
    """历史任务池：按任务类型过滤 + 检索 + Context-Random 采样。

    **零样本模式不需要本类**。真正的零样本提示词里没有任何历史任务，与论文一致
    （k = 0）。
    """

    def __init__(self, records: Iterable[TaskRecord]):
        self.records: list[TaskRecord] = list(records)

    # ── 构造 ──

    @classmethod
    def from_records(
        cls, raw_records: Iterable[dict], adapter: Optional[Callable] = None,
    ) -> HistoryPool:
        """从字典列表构造（便于用别处的知识库直接适配）。

        参数
        ----------
        raw_records : iterable of dict
            每个元素是一个任务（格式见模块 docstring）。
        adapter : callable 或 None
            ``adapter(raw_dict) -> TaskRecord``。知识库格式与文档不同时传入。
        """
        records: list[TaskRecord] = []
        for raw in raw_records:
            records.append(adapter(raw) if adapter else _parse_task_record(raw))
        return cls(records)

    @classmethod
    def from_dir(
        cls,
        pool_dir: str,
        adapter: Optional[Callable] = None,
        pattern: str = ".json",
        strict: bool = False,
    ) -> HistoryPool:
        """从目录读取全部 ``*.json`` 任务文件。

        参数
        ----------
        pool_dir : str
            任务池目录（默认 :data:`HISTORY_POOL_DIR`）。
        adapter : callable 或 None
            见 :meth:`from_records`。
        pattern : str
            文件后缀过滤。
        strict : bool
            True 时任何一个文件解析失败都会抛异常；False（默认）则跳过并记 warning
            —— 但**目录不存在或一个任务都没读到**时始终抛
            :class:`HistoryPoolError`，避免"以为用了知识库其实没用"。

        异常
        ------
        HistoryPoolError
            目录不存在、为空、或没有任何合法任务文件。
        """
        if not pool_dir or not os.path.isdir(pool_dir):
            raise HistoryPoolError(
                f"历史任务池目录不存在: {pool_dir!r}。\n"
                f"meta-informed / Context-Random 都需要历史任务池；请把知识库放到该"
                f"目录（格式见 baselines/hpo/llm_cash.py 模块 docstring），或改用 "
                f"zero_shot 模式（不需要任务池）。"
            )

        files = sorted(f for f in os.listdir(pool_dir) if f.endswith(pattern))
        if not files:
            raise HistoryPoolError(
                f"历史任务池目录为空: {pool_dir!r}（未找到 *{pattern}）。"
                f"请检查知识库是否已导出为该格式。"
            )

        records: list[TaskRecord] = []
        for fname in files:
            path = os.path.join(pool_dir, fname)
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    raw = json.load(fh)
                records.append(adapter(raw) if adapter else _parse_task_record(raw))
            except Exception as exc:  # noqa: BLE001
                if strict:
                    raise
                log.warning("HistoryPool: 跳过无法解析的任务文件 %s (%s)", path, exc)

        if not records:
            raise HistoryPoolError(
                f"历史任务池 {pool_dir!r} 中没有任何合法任务记录。"
                f"请对照 llm_cash.py 模块 docstring 的格式检查文件内容。"
            )

        log.info("HistoryPool: 载入 %d 个历史任务（%s）", len(records), pool_dir)
        return cls(records)

    # ── 查询 ──

    def tasks_for(self, task_type: Optional[str]) -> list[TaskRecord]:
        """返回指定任务类型的全部历史任务（论文的"所有同类任务"）。"""
        if task_type is None:
            return list(self.records)
        return [r for r in self.records if r.task_type == task_type]

    def __len__(self) -> int:
        return len(self.records)

    # ── 检索（CRS 接入口）──

    def retrieve(
        self,
        current_metadata: dict,
        task_type: Optional[str],
        k: Optional[int] = None,
        strategy: str = RETRIEVAL_ALL,
        rng: Optional[random.Random] = None,
        similarity_fn: Optional[Callable[[dict, dict], float]] = None,
        exclude_task_id: Optional[str] = None,
    ) -> list[TaskRecord]:
        """按策略检索历史任务。

        参数
        ----------
        current_metadata : dict
            新任务的元信息（``{"dataset": {...}}`` 形式）。
        task_type : str
            只在该类型内检索（论文的硬过滤）。
        k : int 或 None
            取前 k 个；None 表示用 :data:`DEFAULT_RETRIEVAL_K`。
            ``strategy="all"`` 时忽略 k，返回全部同类任务。
        strategy : str
            ``"all"`` / ``"similarity"`` / ``"random"``。
        rng : random.Random 或 None
            ``"random"`` 策略的随机源（保证可重复）。
        similarity_fn : callable 或 None
            ``fn(meta_a, meta_b) -> float``（越大越相似）。为本项目 CRS 方向预留的
            替换点；默认用 :func:`default_similarity`。
        exclude_task_id : str 或 None
            排除自身（demo 的 ``if name != current_task``）。

        返回
        -------
        list of TaskRecord
        """
        if strategy not in VALID_RETRIEVAL_STRATEGIES:
            raise ValueError(
                f"未知检索策略 {strategy!r}；可选 {list(VALID_RETRIEVAL_STRATEGIES)}"
            )

        candidates = self.tasks_for(task_type)
        if exclude_task_id is not None:
            candidates = [r for r in candidates if r.task_id != exclude_task_id]

        if strategy == RETRIEVAL_ALL:
            # 论文做法：不做相似度筛选，同类任务全给（阅读报告 §二.8 已核实 demo 的
            # create_prompt.py 只有 "prediction_type 硬过滤 + 排除自身"）。
            return candidates

        if not candidates:
            return []

        k = DEFAULT_RETRIEVAL_K if k is None else k
        if k <= 0 or k >= len(candidates):
            if strategy == RETRIEVAL_RANDOM and rng is not None and k < len(candidates):
                return rng.sample(candidates, k) if k > 0 else []
            return candidates

        if strategy == RETRIEVAL_RANDOM:
            rng = rng or random.Random(0)
            return rng.sample(candidates, k)

        # ── 相似度检索 ──
        fn = similarity_fn or default_similarity
        scored = [(fn(current_metadata, r.metadata), r) for r in candidates]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [r for _, r in scored[:k]]

    # ── Context-Random（Appendix G.1 消融）──

    def sample_configs_context_random(
        self,
        task_type: Optional[str],
        n: int = DEFAULT_CONTEXT_RANDOM_N,
        rng: Optional[random.Random] = None,
    ) -> list[dict]:
        """从"同一先验任务融合池"中**均匀随机**抽 n 个配置并分组返回。

        对应论文 Appendix G.1：Context-Random 使用与 Meta-Informed 相同的融合池，
        只把"按任务相似度挑选"换成"均匀随机采样"，用于隔离"元信息本身有用"与
        "LLM 只靠先验知识"这两种解释。

        返回
        -------
        list of dict
            可直接作为 ``meta_tasks`` 传给 :func:`create_user_prompt`；形如
            ``[{"metadata": ..., "configs": [...]}, ...]``（按来源任务分组）。
        """
        rng = rng or random.Random(0)
        pool: list[tuple[TaskRecord, ConfigRecord]] = [
            (record, config)
            for record in self.tasks_for(task_type)
            for config in record.configs
        ]
        if not pool:
            return []

        n = min(n, len(pool))
        sampled = rng.sample(pool, n)

        grouped: dict[str, dict] = {}
        for record, config in sampled:
            bucket = grouped.setdefault(
                record.task_id,
                {"metadata": record.metadata, "configs": []},
            )
            bucket["configs"].append(config.to_prompt_dict())

        log.info(
            "Context-Random: 从融合池的 %d 个配置中均匀抽了 %d 个，覆盖 %d 个历史任务",
            len(pool), n, len(grouped),
        )
        return list(grouped.values())


def _parse_task_record(raw: dict) -> TaskRecord:
    """把池文件里的一个任务字典解析成 :class:`TaskRecord`（含格式校验）。"""
    if not isinstance(raw, dict):
        raise HistoryPoolError(f"任务记录应为 JSON 对象，实际为 {type(raw).__name__}")

    version = raw.get("schema_version", SCHEMA_VERSION)
    if int(version) != SCHEMA_VERSION:
        raise HistoryPoolError(
            f"任务池 schema_version={version} 与当前实现（{SCHEMA_VERSION}）不符；"
            f"请对照 llm_cash.py 模块 docstring 迁移，或传入自定义 adapter。"
        )

    metadata = raw.get("metadata")
    if not isinstance(metadata, dict) or "dataset" not in metadata:
        raise HistoryPoolError(
            "任务记录缺少 'metadata'（格式应为 {\"dataset\": {...}}，"
            "与 compute_task_metadata 同构）。"
        )

    dataset_meta = metadata["dataset"]
    task_type = raw.get("task_type") or dataset_meta.get("prediction_type")
    if task_type not in ("classification", "regression"):
        raise HistoryPoolError(
            f"任务记录缺少合法的 task_type / metadata.dataset.prediction_type"
            f"（得到 {task_type!r}）。"
        )

    configs: list[ConfigRecord] = []
    for item in raw.get("configs", []) or []:
        if not isinstance(item, dict) or "model" not in item:
            continue
        configs.append(ConfigRecord(
            model=str(item["model"]),
            hyperparameters=dict(item.get("hyperparameters") or {}),
            config_quality=item.get("config_quality"),
            provenance=dict(item.get("provenance") or {}),
        ))
        configs[-1].to_prompt_dict()
    if not configs:
        raise HistoryPoolError("历史任务必须包含有效 CQ 配置")

    return TaskRecord(
        task_id=str(raw.get("task_id") or dataset_meta.get("name") or "unknown"),
        task_type=str(task_type),
        metadata=metadata,
        configs=configs,
        metric_name=str(raw.get("metric_name") or dataset_meta.get("score_name") or ""),
    )


def _as_float(value: Any) -> Optional[float]:
    """把可选的数值字段安全转换（缺失 → None）。"""
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _flatten_numeric(meta: Any, prefix: str = "") -> dict[str, float]:
    """把嵌套元信息展平成 ``{路径: 数值}``，字符串/None 跳过。"""
    flat: dict[str, float] = {}
    if isinstance(meta, dict):
        for key, value in meta.items():
            flat.update(_flatten_numeric(value, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(meta, bool):
        flat[prefix] = 1.0 if meta else 0.0
    elif isinstance(meta, (int, float)) and not isinstance(meta, bool):
        flat[prefix] = float(meta)
    return flat


def default_similarity(meta_a: dict, meta_b: dict) -> float:
    """默认元信息相似度：共有数值字段上的相对距离的补（越大越相似）。

    .. math::
        sim = 1 - \\frac{1}{|K|}\\sum_{k \\in K}
              \\frac{|a_k - b_k|}{|a_k| + |b_k| + \\epsilon}

    规模无关（相对差），因此样本量、特征数、目标均值等不同量纲的字段可以直接混用。
    **这是本项目 CRS 方向的替换点**：真实方法可以直接把 ``similarity_fn`` 换成学习到
    的度量或 Δ 排序模型，本函数只作为可运行的默认实现与消融基线。
    """
    fa = _flatten_numeric(meta_a)
    fb = _flatten_numeric(meta_b)
    shared = sorted(set(fa) & set(fb))
    if not shared:
        return 0.0
    eps = 1e-9
    total = 0.0
    for key in shared:
        a, b = fa[key], fb[key]
        total += abs(a - b) / (abs(a) + abs(b) + eps)
    return float(1.0 - total / len(shared))


# ══════════════════════════════════════════════════════════════════════════
#  6. 百分位排名（原 ranking.py）—— 论文 ``p_rank`` 的本地替代品
#
#  论文的 p_rank 是 Kaggle 私有排行榜百分位（0-100，越大越好，尺度不变，故可跨
#  数据集求平均）。本复现把"排行榜"换成"**同一数据集、同一指标**的参考池"，即该
#  数据集上所有基线方法评估过的**全部 trial**（来自 outputs/ 下的结果文件）：
#
#      score_percentile = 100 × #{l' ∈ 参考池 : l' ≥ l} / |参考池|
#
#  含义是"该配置击败（或并列）了参考池里百分之多少的配置"。
#
#  可以直接用 ``RunValue.default``（= 结果表的 ``score`` 列）：本项目所有指标都被
#  core/metrics.py 统一成了"最小化的损失"（roc_auc/f1/r2 等越大越好的取负号），
#  因此参考池的"方向"对分类、回归完全一致，不需要、也不应该再区分任务类型。
#
#  本分区是**离线后处理**的：它读 outputs/**/*.csv.gz，不参与在线搜索（参考池必须
#  包含"所有方法在同一数据集上的全部 trial"，只有实验跑完才知道）。在线场景只需要
#  ``loss`` 本身，由 TrialValue.cost 传递；历史 ConfigRecord 仅使用 config_quality。
# ══════════════════════════════════════════════════════════════════════════

#: 参考池分组键：**必须**同时含数据集与指标，否则不同量纲的损失会混进同一个池。
POOL_GROUP_KEYS = ("dataset", "metric")

#: 结果文件里代表"最小化损失"的列（= ``RunValue.default``）。
LOSS_COL = "score"


def percentile_rank(pool_losses: Sequence[float], loss: float) -> float:
    """单个损失值在同池中的百分位（0-100，越大越好）。

    .. math::
        \\mathrm{pct}(l) = 100 \\times
            \\frac{|\\{\\,l' \\in \\text{pool} : l' \\ge l\\,\\}|}{|\\text{pool}|}

    参数
    ----------
    pool_losses : sequence of float
        参考池内全部损失（**越小越好**）。NaN / inf 会被忽略。
    loss : float
        待测量的损失。

    返回
    -------
    float
        0-100；参考池为空或 ``loss`` 非有限值时返回 ``float("nan")``。
    """
    pool = np.asarray(list(pool_losses), dtype=float)
    pool = pool[np.isfinite(pool)]
    if pool.size == 0 or not np.isfinite(loss):
        return float("nan")
    n_beaten_or_tied = int(np.count_nonzero(pool >= loss))
    return 100.0 * n_beaten_or_tied / float(pool.size)


def add_score_percentiles(
    df: pd.DataFrame,
    loss_col: str = LOSS_COL,
    group_keys: Iterable[str] = POOL_GROUP_KEYS,
    out_col: str = "score_percentile",
) -> pd.DataFrame:
    """给结果表逐行加上 ``score_percentile``（池按 ``group_keys`` 分组）。

    参数
    ----------
    df : DataFrame
        ``outputs/`` 汇总后的结果表（至少含 ``loss_col`` 与 ``group_keys``）。
    loss_col : str
        损失列名。
    group_keys : iterable of str
        参考池分组键（默认 ``("dataset", "metric")``）。
    out_col : str
        新增列名。

    返回
    -------
    DataFrame
        副本，新增 ``out_col`` 列。
    """
    group_keys = list(group_keys)
    missing = [c for c in [loss_col, *group_keys] if c not in df.columns]
    if missing:
        raise KeyError(f"结果表缺少列 {missing}；现有列 {list(df.columns)}")

    out = df.copy()
    out[out_col] = np.nan
    for _, idx in out.groupby(group_keys, dropna=False).groups.items():
        pool = out.loc[idx, loss_col].to_numpy(dtype=float)
        out.loc[idx, out_col] = [
            percentile_rank(pool, v) for v in out.loc[idx, loss_col].to_numpy(dtype=float)
        ]
    return out


def load_trial_results(
    outputs_dir: str,
    pattern: str = "**/*.csv.gz",
    columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """把 ``outputs_dir`` 下的全部结果文件读成一张表。

    ``core.history.TrialHistory.save`` 写出的是
    ``{config_name}_{cfg_id}_{timestamp}.csv.gz``，因此用 ``**/*.csv.gz`` 递归收集
    即可（``outputs/`` 下可能存在按数据集分的子目录）。
    """
    paths = sorted(glob.glob(os.path.join(outputs_dir, pattern), recursive=True))
    if not paths:
        raise FileNotFoundError(
            f"{outputs_dir!r} 下没有找到 *{pattern} 结果文件；"
            f"请先跑基线（见 baselines/evaluation/runner.py 与 examples/）。"
        )

    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        frame["source_file"] = os.path.basename(path)
        frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    if columns is not None:
        keep = [c for c in columns if c in out.columns]
        out = out[keep]
    log.info(
        "ranking: 载入 %d 个结果文件、%d 行 trial（%s）",
        len(paths), len(out), outputs_dir,
    )
    return out


def summarize_by_method(
    df: pd.DataFrame,
    group_keys: Iterable[str] = POOL_GROUP_KEYS,
    method_col: str = "hpo_method",
    loss_col: str = LOSS_COL,
    percentile_col: str = "score_percentile",
) -> pd.DataFrame:
    """每个 (数据集, 指标, 方法) 汇总一行。

    列：``n_trials`` / ``n_distinct_algorithms`` / ``best_loss`` / ``mean_loss``
    / ``best_score_percentile`` / ``mean_score_percentile``。

    ``best_score_percentile`` 可以粗略理解为"该方法的最好配置在参考池里排第几百分
    位"，``mean_score_percentile`` 则反映**整体**效率（论文里报告的是融合后单点得分，
    本项目按单配置报告，这一列更接近"搜索质量"）。
    """
    group_keys = list(group_keys)
    if percentile_col not in df.columns:
        df = add_score_percentiles(df, loss_col=loss_col, group_keys=group_keys)

    grouped = df.groupby([*group_keys, method_col], dropna=False)
    summary = grouped.agg(
        n_trials=(loss_col, "count"),
        n_distinct_algorithms=("algorithm", "nunique"),
        best_loss=(loss_col, "min"),
        mean_loss=(loss_col, "mean"),
        best_score_percentile=(percentile_col, "max"),
        mean_score_percentile=(percentile_col, "mean"),
    ).reset_index()
    return summary


def cross_dataset_summary(
    per_task: pd.DataFrame,
    method_col: str = "hpo_method",
    group_keys: Iterable[str] = POOL_GROUP_KEYS,
) -> pd.DataFrame:
    """把 :func:`summarize_by_method` 的结果在数据集上求平均。

    这就是论文"平均 ``p_rank``"的对应物：先在同一数据集内算出百分位（尺度归一），
    再跨数据集取平均，使不同量纲的任务可比。**只在两个方向上平均**：

      - ``mean_best_score_percentile``：先取每个数据集上该方法的最好百分位，再跨
        数据集平均（等价于论文的"每任务一个数 → 平均"）；
      - ``mean_mean_score_percentile``：每数据集内的平均百分位再跨数据集平均
        （衡量该方法的平均搜索质量）。

    未被评估的数据集不参与平均（``groupby`` 天然处理），因此 ``n_datasets`` 应作为
    一并报告的样本量。
    """
    group_keys = list(group_keys)
    grouped = per_task.groupby(method_col, dropna=False)
    out = grouped.agg(
        n_datasets=(group_keys[0], "nunique"),
        n_trials=("n_trials", "sum"),
        mean_best_score_percentile=("best_score_percentile", "mean"),
        mean_mean_score_percentile=("mean_score_percentile", "mean"),
    ).reset_index()
    return out.sort_values("mean_best_score_percentile", ascending=False)


# ══════════════════════════════════════════════════════════════════════════
#  7. 算法名解析（LLM 输出的键名 → 统一空间的标准算法名）
# ══════════════════════════════════════════════════════════════════════════

def _normalize_key(name: str) -> str:
    """归一化算法名用于比较：小写 + 去掉所有非字母数字字符。

    ``"RandomForestClassifier"`` / ``"random_forest"`` / ``"random forest"`` 都归一为
    ``"randomforestclassifier"`` / ``"randomforest"``，从而统一空间 ``random_forest``
    可以被识别。这是**保守的确定性别名**（不含任何"猜测最近邻"的模糊匹配）。
    """
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _build_alias_map(known_models: list[str]) -> dict[str, str]:
    """基于统一空间实际算法集构建 归一化名 → 标准名 的映射。"""
    alias: dict[str, str] = {}
    for name in known_models:
        alias[_normalize_key(name)] = name
        alias[str(name).lower()] = name
    return alias


def _resolve_model(raw_name: Any, alias_map: dict[str, str]) -> Optional[str]:
    """把 LLM 返回的算法名解析为统一空间的标准算法名（失败返回 None）。"""
    if raw_name is None:
        return None
    text = str(raw_name)
    for key in (text, text.lower(), _normalize_key(text)):
        if key in alias_map:
            return alias_map[key]
    # 去掉常见的类名后缀/前缀后再试一次（LLM 常写 "sklearn.ensemble.RandomForest"）
    tail = _normalize_key(text).split(".")[-1]
    tail = re.sub(r"(classifier|regressor|model)$", "", tail)
    if tail and tail in alias_map:
        return alias_map[tail]
    return None


# ══════════════════════════════════════════════════════════════════════════
#  8. 主类
# ══════════════════════════════════════════════════════════════════════════

def _config_key(cs, config) -> tuple:
    """Fingerprint a configuration by its *active* values only."""
    try:
        values = dict(config)
    except (TypeError, ValueError):
        # Not a Configuration (only happens with test doubles); keep it unique.
        return ("__non_config__", id(config))
    try:
        active = cs.get_active_hyperparameters(config)
    except Exception:  # pragma: no cover - ConfigSpace API guard
        active = values.keys()
    return tuple(sorted((str(name), repr(values[name])) for name in active))


@dataclasses.dataclass
class LLMCASH(HPO):
    """LLM 上下文内元学习 CASH（论文方法在本项目协议下的适配实现）。

    参数
    ----------
    **所有运行期选项都可省略**：省略时在**构造时**读取本模块对应常量的当前值，
    因此 ``LLM-CASH/run.py`` 只要先改本模块的常量、再由
    ``load_hpo_method`` 统一实例化即可，无需绕过工厂。

    mode : str 或 None
        ``"zero_shot"``（默认，k = 0）/ ``"meta_informed"``（k > 0）/
        ``"context_random"``（Appendix G.1 消融）。后两者需要显式历史池、
        经 catalog/adapter 核验的只读 SQLite 输入，或历史任务 JSON 目录。
    n_configs_per_query : int 或 None
        每次 LLM 查询要求给出的配置数（论文：恰好 10）。
    llm_model : str 或 None
        LLM 模型名；None 取 :data:`LLM_MODEL_NAME`。
    temperature : float 或 None
        None 取 :data:`LLM_TEMPERATURE`（1.0）。
    max_tokens : int 或 None
        None 取 :data:`LLM_MAX_TOKENS`。
    llm_seed : int 或 None
        传给 LLM 的 ``seed``。默认 None：多次查询需要靠 temperature 产生多样性，
        固定种子会让每次查询输出相同内容（只用于单查询调试）。
    history_pool_dir : str 或 None
        历史任务池目录；None 取 :data:`HISTORY_POOL_DIR`。仅 meta-informed /
        Context-Random 使用；zero-shot 传 None 也不会读盘。
    retrieval_k : int 或 None
        meta-informed 取前 k 个历史任务；None 取 :data:`DEFAULT_RETRIEVAL_K`。
        两种历史模式都限制为至多 k 个任务；``retrieval_strategy="all"`` 也受此限制。
    retrieval_strategy : str 或 None
        ``"all"``（论文原做法）/ ``"similarity"``（本项目 CRS 方向的接入口）/
        ``"random"``。**zero-shot 下不生效**。
    context_random_n : int 或 None
        Context-Random 注入的历史配置条数（论文 Appendix G.1：n = 10）。

    ----------
    可观测性
    ----------
    :meth:`stats` 给出累计计数与派生比例；:meth:`audit_records` 给出逐 ``ask()``
    的审计记录（来源 = LLM 还是随机兜底、算法名、参数被投影/丢弃的原因）。
    """

    mode: Optional[str] = None
    n_configs_per_query: Optional[int] = None
    llm_model: Optional[str] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    llm_seed: Optional[int] = None
    history_pool_dir: Optional[str] = None
    history_pool: Optional[HistoryPool] = None
    history_kb_path: Optional[str] = None
    history_dataset_dir: Optional[str] = None
    require_llm_candidates: bool = False
    # 不足配额时，允许用“已用配置”约束提示词重查的次数；默认 0 保持旧的
    # 非严格补齐行为，论文模式在 Config/methods/llm_cash.yaml 显式设 2。
    duplicate_retry: int = 0
    # 是否允许随机补齐。默认 True 保持旧行为；论文模式显式设 false。
    random_fill: bool = True
    history_dataset_catalog: Optional[dict] = None
    history_configuration_adapter: Optional[Callable] = None
    history_excluded_task_ids: Sequence[str] = ()
    history_max_records: int = 10000
    history_max_configs_per_task: int = 10
    history_max_chars: int = 40000
    retrieval_k: Optional[int] = None
    retrieval_strategy: Optional[str] = None
    context_random_n: Optional[int] = None
    save_prompt: Optional[bool] = None
    raw_training_data: Optional[tuple[pd.DataFrame, pd.Series]] = None

    # ── 内部状态 ──
    _task_meta: dict = dataclasses.field(default_factory=dict)
    _task_type: str = "classification"
    _model_names: list[str] = dataclasses.field(default_factory=list)
    _alias_map: dict = dataclasses.field(default_factory=dict)
    _skeleton: dict = dataclasses.field(default_factory=dict)
    _system_prompt: str = ""
    _user_prompt: str = ""
    _meta_tasks: Optional[list] = None
    _pool_note: str = ""
    _queue: list = dataclasses.field(default_factory=list)
    _seen_configs: set = dataclasses.field(default_factory=set)
    # 已接受的 LLM 原始行，用于“不要重复”约束下的重查提示词。
    _llm_seen_rows: list = dataclasses.field(default_factory=list)
    _stats: dict = dataclasses.field(default_factory=lambda: {
        "n_ask": 0,
        "n_query": 0,
        "llm_call_fail": 0,
        "parse_fail": 0,
        "model_unknown": 0,
        "build_ok": 0,
        "build_partial": 0,
        "build_fail": 0,
        "n_configs_from_llm": 0,
        "random_fallback": 0,
        "duplicate_skipped": 0,
        "duplicate_retry": 0,
        "random_refill_exhausted": 0,
    })
    _audit: list = dataclasses.field(default_factory=list)

    # ──────────────────────────────────────────────
    #  初始化
    # ──────────────────────────────────────────────

    def __post_init__(self) -> None:
        # 未显式指定的运行期选项一律在**构造时**取本模块常量的当前值，这样 examples
        # 脚本可以像 run_amg.py 那样先改模块级常量、再由工厂统一实例化。
        if self.mode is None:
            self.mode = DEFAULT_MODE
        if self.n_configs_per_query is None:
            self.n_configs_per_query = N_CONFIGS_PER_QUERY
        if self.retrieval_k is None:
            self.retrieval_k = DEFAULT_RETRIEVAL_K
        if self.retrieval_strategy is None:
            self.retrieval_strategy = RETRIEVAL_ALL
        if self.context_random_n is None:
            self.context_random_n = DEFAULT_CONTEXT_RANDOM_N
        if self.save_prompt is None:
            self.save_prompt = SAVE_PROMPT

        if self.mode not in VALID_MODES:
            raise ValueError(
                f"未知运行模式 {self.mode!r}；可选 {list(VALID_MODES)}"
            )
        if self.n_configs_per_query <= 0:
            raise ValueError(
                f"n_configs_per_query 必须为正，得到 {self.n_configs_per_query}"
            )
        if int(self.duplicate_retry) < 0:
            raise ValueError(
                f"duplicate_retry 必须 >= 0，得到 {self.duplicate_retry}"
            )

        csv_path = getattr(self.exp_config, "csv_path", None)
        if self.raw_training_data is None and (not csv_path or not os.path.exists(csv_path)):
            raise FileNotFoundError(
                f"LLM-CASH 需要 ``exp_config.csv_path`` 指向本地 CSV 数据集 "
                f"（Kaggle 任务目录已在本复现中移除）。Got: {csv_path!r}"
            )

        # 目标任务正式路径只使用 runner 已经划出的原始训练集；历史 CSV 仍由
        # build_local_history_pool 单独现场读取完整数据集。
        if self.raw_training_data is not None:
            self._task_meta = compute_task_metadata_from_training_data(
                self.exp_config, self.raw_training_data,
            )
        else:
            log.warning(
                "LLM-CASH 未提供 raw_training_data，兼容路径将读取完整目标 CSV；"
                "此路径不适用于正式隔离实验，请通过 runner 运行或显式传入原始训练集。"
            )
            self._task_meta = compute_task_metadata(self.exp_config)
        self._task_type = self._task_meta["dataset"]["prediction_type"]

        # 2. 统一空间里的算法集合。直接读 runner 传进来的 ``self.cs``，而不是另建
        #    一份空间：这样提示词里列的算法与真正构造 Configuration 用的是**同一个**
        #    空间对象，不可能出现"提示词里有的算法 cs 里没有"。
        choice_hp = self.cs.get_hyperparameter("__choice__")
        self._model_names = sorted(str(c) for c in choice_hp.choices)
        self._alias_map = _build_alias_map(self._model_names)

        # 3. 提示词的三个静态部分（不随 trial 变化）
        self._skeleton = build_models_skeleton(self.cs, self._model_names)
        search_space_desc = describe_search_space(self.cs, self._model_names)
        columns_desc = format_columns_per_model(self._skeleton)

        # 4. 历史任务（仅 meta-informed / Context-Random；zero-shot 恒为 None）
        self._meta_tasks = self._prepare_meta_tasks()

        # 5. 完整 user prompt。超出单批预算时复用静态提示词，不注入验证反馈；
        # 多次查询是本项目的预算适配，不等同于论文的单次推理设置。
        self._user_prompt = create_user_prompt(
            current_task_meta=self._task_meta,
            search_space_desc=f"{search_space_desc}\n\n{columns_desc}",
            models_skeleton=self._skeleton,
            model_names=self._model_names,
            task_type=self._task_type,
            meta_tasks=self._meta_tasks,
            n_configs=self.n_configs_per_query,
        )
        self._system_prompt = get_system_prompt(self.mode, self.n_configs_per_query)

        n_meta = len(self._meta_tasks) if self._meta_tasks else 0
        log.info(
            "LLM-CASH 初始化完成：mode=%s 任务类型=%s 算法数=%d "
            "历史任务数=%d 提示词字符数=%d%s",
            self.mode, self._task_type, len(self._model_names), n_meta,
            len(self._user_prompt),
            f" [历史池: {self._pool_note}]" if self._pool_note else "",
        )
        self._save_prompt_if_enabled()

    # ──────────────────────────────────────────────
    #  Ask / Tell
    # ──────────────────────────────────────────────

    def ask(self) -> TrialInfo:
        """弹出一个待评估配置；队列空则先向 LLM 查询一批。"""
        self._stats["n_ask"] += 1
        iteration = self._stats["n_ask"]

        if not self._queue:
            self._refill_queue()

        config, source, meta = self._queue.pop(0)
        if source == "llm":
            self._stats["n_configs_from_llm"] += 1
        else:
            self._stats["random_fallback"] += 1
            log.warning(
                "LLM-CASH[iter=%d] 使用随机兜底配置（原因：%s）",
                iteration, meta.get("reason", "unknown"),
            )

        self._audit.append({"iteration": iteration, "source": source, **meta})
        return TrialInfo(config=config, seed=self.exp_config.random_state)

    def tell(self, info: TrialInfo, value: TrialValue, save: bool = True) -> None:
        """本方法不增量学习（与论文一致，``tell`` 为空操作）。

        仅输出累计统计，使"LLM 实际贡献率"在实验日志中始终可读。
        """
        s = self._stats
        log.info(
            "LLM-CASH 累计统计：ask=%d query=%d llm_call_fail=%d parse_fail=%d "
            "model_unknown=%d build_ok=%d partial=%d build_fail=%d "
            "llm_config_rate=%.3f",
            s["n_ask"], s["n_query"], s["llm_call_fail"], s["parse_fail"],
            s["model_unknown"], s["build_ok"], s["build_partial"],
            s["build_fail"], self._llm_config_rate(),
        )

    # ──────────────────────────────────────────────
    #  可观测性
    # ──────────────────────────────────────────────

    def stats(self) -> dict:
        """累计统计 + 派生比例（论文中应如实报告的降级信息）。"""
        s = dict(self._stats)
        s["mode"] = self.mode
        s["llm_config_rate"] = self._llm_config_rate()
        s["n_meta_tasks"] = len(self._meta_tasks) if self._meta_tasks else 0
        s["pool_note"] = self._pool_note
        return s

    def audit_records(self) -> list:
        """逐 ``ask()`` 审计记录：来源、算法名、参数投影/丢弃原因。"""
        return list(self._audit)

    def prompt_text(self) -> tuple[str, str]:
        """返回 ``(system_prompt, user_prompt)``（便于复核提示词内容）。"""
        return self._system_prompt, self._user_prompt

    # ──────────────────────────────────────────────
    #  内部：历史任务池（meta-informed / Context-Random）
    # ──────────────────────────────────────────────

    def _prepare_meta_tasks(self) -> Optional[list]:
        """初始化一次历史输入；空知识池报错，不静默降级。"""
        if self.mode == MODE_ZERO_SHOT:
            return None
        if min(self.retrieval_k, self.context_random_n,
               self.history_max_configs_per_task, self.history_max_chars) <= 0:
            raise HistoryPoolError("历史任务、配置和字符上限必须为正数")
        excluded_ids = list(self.history_excluded_task_ids)
        target = getattr(self.exp_config, "dataset", None)
        if target:
            excluded_ids.append(target)
        if self.history_pool is not None:
            pool = self.history_pool
        elif self.history_kb_path is not None and self.history_dataset_dir is not None:
            pool = build_local_history_pool(
                self.history_kb_path, self.history_dataset_dir,
                task_type=self._task_type, excluded_task_ids=excluded_ids,
                max_records=self.history_max_records, max_tasks=self.retrieval_k,
                max_configs_per_task=self.history_max_configs_per_task,
            )
        elif self.history_kb_path is not None:
            if self.history_dataset_catalog is None or self.history_configuration_adapter is None:
                raise HistoryPoolError("SQLite 接入需要已核实的 dataset_catalog 和 configuration_adapter")
            pool = build_history_pool_from_kb(
                self.history_kb_path, task_type=self._task_type,
                excluded_task_ids=excluded_ids,
                dataset_catalog=self.history_dataset_catalog,
                configuration_adapter=self.history_configuration_adapter,
                max_records=self.history_max_records,
                max_tasks=max(self.retrieval_k, self.context_random_n),
                max_configs_per_task=self.history_max_configs_per_task,
            )
        else:
            pool = HistoryPool.from_dir(self.history_pool_dir or HISTORY_POOL_DIR, strict=True)
        self.history_diagnostics = dict(getattr(pool, "diagnostics", {}))
        excluded = {_history_identity(x) for x in excluded_ids}
        records = [dataclasses.replace(r, configs=_select_history_configs(
                       r.configs, self.history_max_configs_per_task))
                   for r in pool.tasks_for(self._task_type)
                   if _history_identity(r.task_id) not in excluded and r.configs]
        if not records:
            raise HistoryPoolError("隔离目标及同系列任务后没有可用历史案例；不会回退 zero-shot")
        if len({r.task_id for r in records}) != len(records):
            raise HistoryPoolError("历史 task_id 重复；请先按来源和协议组织唯一任务")
        for record in records:
            record.to_prompt_record()
        rng = random.Random(derive_dataset_seed(
            self.exp_config.random_state, self.exp_config.dataset,
        ))
        if self.mode == MODE_CONTEXT_RANDOM:
            candidates = [(r, c) for r in records for c in r.configs]
            selected = rng.sample(candidates, min(self.context_random_n, len(candidates)))
        else:
            selected_records = HistoryPool(records).retrieve(
                current_metadata=self._task_meta, task_type=self._task_type,
                k=self.retrieval_k, strategy=self.retrieval_strategy, rng=rng,
            )[:self.retrieval_k]  # CQ 预算受限适配：all 也受任务上限约束。
            selected = [(r, c) for r in selected_records for c in r.configs]
        grouped = {}
        injected_sources = []
        for record, config in selected:
            if record.task_id not in grouped and len(grouped) >= self.retrieval_k:
                continue
            bucket = grouped.setdefault(record.task_id, {
                "metadata": record.to_prompt_record()["metadata"], "configs": [],
            })
            bucket["configs"].append(config.to_prompt_dict())
            injected_sources.append({
                **config.provenance,
                "task_id": record.task_id, "model": config.model,
                "hyperparameters": dict(config.hyperparameters),
                "config_quality": config.config_quality,
            })
        # 字符预算不足时明确失败，不静默删减已选案例；这不是 token 上限。
        history_chars = len(json.dumps(list(grouped.values()), ensure_ascii=False))
        if history_chars > self.history_max_chars:
            raise HistoryPoolError(
                f"历史输入需要 {history_chars} 字符，超过 history_max_chars={self.history_max_chars}；"
                "不会截断已选案例，请增加字符预算或显式减少历史任务数"
            )
        self.history_injected_sources = injected_sources
        support_counts = {task_id: len(bucket["configs"]) for task_id, bucket in grouped.items()}
        if self.mode == MODE_META_INFORMED:
            for task_id, count in support_counts.items():
                if count < self.history_max_configs_per_task:
                    log.warning("LLM-CASH: 历史任务 %s 仅有 %d/%d 条可用去重配置，不补造案例",
                                task_id, count, self.history_max_configs_per_task)
        self._pool_note = (f"CQ 历史适配：{len(grouped)} 个任务，"
                           f"{len(injected_sources)} 个配置；各任务配置数={support_counts}；"
                           f"字符上限={self.history_max_chars}")
        return list(grouped.values())

    # ──────────────────────────────────────────────
    #  内部：查询与配置构造
    # ──────────────────────────────────────────────

    def _llm_config_rate(self) -> float:
        """最终被评估的配置里真正来自 LLM 的比例。"""
        s = self._stats
        return s["n_configs_from_llm"] / max(s["n_ask"], 1)

    def _refill_queue(self) -> None:
        """查询并暂存一批配置。

        首次查询不足 10 条时，不立刻随机补齐；先用“已评估配置清单”约束提示词
        重查（``duplicate_retry`` 次）。论文模式应设 ``random_fill=false``，
        这样随机配置永远不会冒充 LLM-CASH；若重查后仍不足，只接收可用的 LLM
        配置并记录，交由下一次 ``ask`` 继续查询。
        """
        quota = int(self.n_configs_per_query)
        batch: list = []
        n_from_llm = 0
        reason = "quota"
        retries = 0
        # 兼容测试/旧对象：允许未走 dataclass __post_init__ 的实例。
        self._llm_seen_rows = getattr(self, "_llm_seen_rows", [])
        self._stats = getattr(self, "_stats", {
            "n_ask": 0, "n_query": 0, "llm_call_fail": 0, "parse_fail": 0,
            "model_unknown": 0, "build_ok": 0, "build_partial": 0,
            "build_fail": 0, "n_configs_from_llm": 0, "random_fallback": 0,
            "duplicate_skipped": 0, "duplicate_retry": 0,
            "random_refill_exhausted": 0,
        })
        self._stats.setdefault("duplicate_retry", 0)

        while True:
            self._stats["n_query"] += 1
            prompt = self._user_prompt if retries == 0 else self._retry_user_prompt()
            parsed = self._query_llm(prompt=prompt)
            rows = self._collect_rows(parsed) if parsed is not None else []

            for raw_model, columns, row in rows:
                if n_from_llm >= quota:
                    log.warning(
                        "LLM-CASH: LLM 返回的行数多于请求的 %d 个，多余部分被忽略",
                        quota,
                    )
                    break
                built = self._build_one(raw_model, columns, row)
                if built is None:
                    continue
                config, meta = built
                key = _config_key(self.cs, config)
                if key in self._seen_configs:
                    self._stats["duplicate_skipped"] += 1
                    continue
                self._seen_configs.add(key)
                # 保存原始行，供“不要重复”重查提示词使用。
                self._llm_seen_rows.append((str(raw_model), list(row)))
                batch.append((config, "llm", meta))
                n_from_llm += 1

            if n_from_llm >= quota:
                reason = "quota"
                break
            reason = (
                "llm_call_fail_or_parse_fail"
                if parsed is None
                else "llm_rows_insufficient_or_unusable"
            )
            if retries >= int(self.duplicate_retry):
                break
            retries += 1
            self._stats["duplicate_retry"] += 1
            log.info(
                "LLM-CASH: 首次查询仅 %d/%d 条可用，带“已用配置”约束重查（%d/%d）",
                n_from_llm, quota, retries, int(self.duplicate_retry),
            )

        if self.require_llm_candidates and n_from_llm < quota:
            raise RuntimeError(
                f"LLM 仅返回 {n_from_llm}/{quota} 条可用配置；严格模式整批拒绝，"
                "不修改队列且不使用随机配置补齐"
            )

        if n_from_llm < quota and self.random_fill:
            while len(batch) < quota:
                config = None
                for _ in range(1000):
                    candidate = self.cs.sample_configuration()
                    key = _config_key(self.cs, candidate)
                    if key not in self._seen_configs:
                        config = candidate
                        break
                if config is None:
                    # The discrete space is effectively exhausted at this budget;
                    # keep the queue moving rather than crashing the run.
                    config = self.cs.sample_configuration()
                    key = _config_key(self.cs, config)
                    self._stats["random_refill_exhausted"] += 1
                self._seen_configs.add(key)
                batch.append((
                    config, "random",
                    {"model": None, "status": "random", "reason": reason},
                ))
        elif n_from_llm < quota:
            if not batch:
                raise RuntimeError(
                    "LLM-CASH: 重查后仍没有可用 LLM 配置；"
                    "random_fill=false，拒绝用随机配置冒充 LLM-CASH。"
                )
            log.warning(
                "LLM-CASH: 重查后仅 %d/%d 条可用 LLM 配置；"
                "random_fill=false，先接收可用配置，剩余槽位留待下一次查询",
                n_from_llm, quota,
            )

        self._queue.extend(batch)
        log.info(
            "LLM-CASH: 第 %d 次查询（重查 %d 次）→ %d/%d 个槽位由 LLM 配置填充",
            self._stats["n_query"], retries, n_from_llm, quota,
        )

    def _retry_user_prompt(self) -> str:
        """在原始 user prompt 后附加“已评估配置”约束，供重复查询使用。"""
        rows = getattr(self, "_llm_seen_rows", [])
        if not rows:
            return self._user_prompt
        lines = [
            f"- {model}: {json.dumps(row, ensure_ascii=False)}"
            for model, row in rows[-30:]
        ]
        return (
            self._user_prompt
            + "\n\n=== ADDITIONAL CONSTRAINT ===\n"
            + "The following configurations have already been evaluated in this run; "
              "do not propose them again:\n"
            + "\n".join(lines)
            + f"\nPropose {int(self.n_configs_per_query)} new, distinct configurations "
              "not in this list."
        )

    def _query_llm(self, prompt: Optional[str] = None) -> Optional[dict]:
        """调用 LLM 并解析出 ``{"models": {...}}``（失败返回 None 并计数）。"""
        try:
            raw = call_llm(
                self._user_prompt if prompt is None else prompt,
                model=self.llm_model or LLM_MODEL_NAME,
                system_prompt=self._system_prompt,
                api_key=LLM_API_KEY,
                base_url=LLM_BASE_URL,
                temperature=(
                    LLM_TEMPERATURE if self.temperature is None else self.temperature
                ),
                max_tokens=(
                    LLM_MAX_TOKENS if self.max_tokens is None else self.max_tokens
                ),
                seed=self.llm_seed,
                timeout=LLM_TIMEOUT,
                max_retries=LLM_MAX_RETRIES,
                key_env=("LLM_CASH_API_KEY", "OPENAI_API_KEY"),
                url_env=("LLM_CASH_BASE_URL", "OPENAI_BASE_URL"),
            )
        except Exception as exc:  # noqa: BLE001 - 网络/超时/额度/凭据各类错误
            self._stats["llm_call_fail"] += 1
            log.warning("LLM-CASH: LLM 调用失败：%s", exc)
            return None

        parsed = extract_models_json(raw)
        if parsed is None:
            self._stats["parse_fail"] += 1
            log.warning(
                "LLM-CASH: LLM 回复无法解析为 {\"models\": {...}}（前 200 字符：%r）",
                raw[:200],
            )
            return None
        return parsed

    @staticmethod
    def _collect_rows(parsed: dict) -> list[tuple[str, Optional[list], list]]:
        """把解析结果展开成 ``[(算法名, 列名, 一行取值), ...]``。

        同时容忍两种行格式：论文/demo 的 ``values: [[...], ...]`` 与部分模型爱写的
        ``values: [{"param": val, ...}, ...]``（后者自带列名，更不易错位）。
        """
        rows: list[tuple[str, Optional[list], list]] = []
        models = parsed.get("models")
        if not isinstance(models, dict):
            return rows
        for raw_model, spec in models.items():
            if not isinstance(spec, dict):
                continue
            values = spec.get("values")
            if not isinstance(values, list):
                continue
            declared = spec.get("columns")
            declared = list(declared) if isinstance(declared, list) else None
            for entry in values:
                if isinstance(entry, dict):
                    rows.append((raw_model, list(entry.keys()), list(entry.values())))
                elif isinstance(entry, list):
                    rows.append((raw_model, declared, list(entry)))
        return rows

    def _build_one(
        self, raw_model: Any, columns: Optional[list], row: list,
    ) -> Optional[tuple[Configuration, dict]]:
        """把 LLM 的一行取值构造成 ``self.cs`` 中的 Configuration。"""
        model_name = _resolve_model(raw_model, self._alias_map)
        if model_name is None:
            self._stats["model_unknown"] += 1
            log.warning(
                "LLM-CASH: 算法名 %r 不在统一空间的 %d 个算法中，该候选已拒绝",
                raw_model, len(self._model_names),
            )
            return None

        skel_columns = self._skeleton["models"][model_name]["columns"]
        rejected: list[str] = []
        # 优先用 LLM 自报的列名（name→value 配对最不易错位）；缺失或长度不符时才退回
        # 骨架列顺序，并把差异记入审计而不是静默处理。
        if not columns or len(columns) != len(row):
            if columns:
                rejected.append(
                    f"columns 长度 {len(columns)} 与取值长度 {len(row)} 不符，"
                    f"改用骨架列顺序"
                )
            columns = skel_columns
        elif [str(c) for c in columns] != [str(c) for c in skel_columns]:
            rejected.append(
                f"LLM 自报列名 {list(map(str, columns))} 与骨架 "
                f"{list(skel_columns)} 不同，按 LLM 列名映射"
            )

        config, status, build_rejected = build_configuration(
            self.cs, model_name, [str(c) for c in columns], row,
        )
        rejected.extend(build_rejected)

        if config is None:
            self._stats["build_fail"] += 1
            log.warning(
                "LLM-CASH: 算法 %s 的推荐无法构造为合法配置（%s），该候选已拒绝",
                model_name, "; ".join(rejected[-3:]) or "unknown",
            )
            return None

        if status == "partial":
            self._stats["build_partial"] += 1
        self._stats["build_ok"] += 1
        return config, {
            "model": model_name,
            "raw_model": raw_model,
            "status": status,
            "rejected": rejected,
        }

    # ──────────────────────────────────────────────
    #  内部：提示词落盘
    # ──────────────────────────────────────────────

    def _save_prompt_if_enabled(self) -> None:
        """把 system/user 提示词写入 ``outputs/prompts/``（便于论文附录复核）。"""
        if not self.save_prompt:
            return
        try:
            out_dir = os.environ.get("LLM_CASH_PROMPT_DIR") or os.path.join(
                os.getcwd(), "outputs", "prompts"
            )
            os.makedirs(out_dir, exist_ok=True)
            dataset = getattr(self.exp_config, "dataset", "dataset")
            stamp = time.strftime("%Y%m%d_%H%M%S")
            path = os.path.join(
                out_dir, f"llm_cash_{dataset}_{self.mode}_{stamp}.txt",
            )
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("=== SYSTEM PROMPT ===\n")
                fh.write(self._system_prompt + "\n\n")
                fh.write("=== USER PROMPT ===\n")
                fh.write(self._user_prompt + "\n")
            log.info("LLM-CASH: 提示词已保存到 %s", path)
        except Exception as exc:  # noqa: BLE001 - 落盘失败不应影响实验
            log.warning("LLM-CASH: 提示词落盘失败：%s", exc)
