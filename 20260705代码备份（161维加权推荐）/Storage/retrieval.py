"""
retrieval.py — CRS 检索引擎（加权线性差分版）

提供基于加权线性差分的相似度计算核心功能：
- compute_sim_weighted: 对每个元特征计算 Src-Target 差值，
  乘以对应系数权重后求和（+ intercept），直接得到 Sim 值。
- 算法-任务类型兼容性过滤
- 基线配置生成
"""
import math
import logging

from Utils.algorithm_registry import get_registry
from Utils.data_utils import get_dataset_series

logger = logging.getLogger(__name__)


def _safe_float(v):
    """将值安全转为 float，None/NaN 转为 0.0。"""
    if v is None:
        return 0.0
    if isinstance(v, float) and math.isnan(v):
        return 0.0
    return float(v)


def compute_sim_weighted(target_features, dataset_features, coefficients, intercept,
                              excluded_names=None, excluded_series=None):
    """计算加权线性差分相似度。

    对 KB 中每个数据集：
        diff_i = Src_i - Target_i                 （每个元特征一一作差）
        sim    = Σ(coeff_i × diff_i) + intercept  （加权求和）

    权重系数来自 model_weight_coeff.json 中的 OLS 回归系数，
    系数 key 为 "diff_xxx" 格式，函数自动剥离 "diff_" 前缀以匹配元特征名。

    Parameters
    ----------
    target_features : dict
        目标数据集的元特征字典 {feature_name: value}。
    dataset_features : dict
        KB 数据集特征映射 {ds_name: {feature_name: value}}。
    coefficients : dict
        权重系数字典，key 为 "diff_xxx" 格式，value 为 float 权重。
    intercept : float
        模型截距项。
    excluded_names : set or None
        需要排除的数据集名集合（留一法排除自身）。
    excluded_series : set or None
        需要排除的数据集系列名集合（留一法排除同系列）。

    Returns
    -------
    dataset_sim_list : list of (ds_name, sim, empty_dict)
        按 sim 降序排列的列表，与旧版 dataset_sim_list 格式兼容：
        [(ds_name, sim_value, {}), ...]

    Notes
    -----
    - 系数中某个 diff_* 特征在目标/KB 中缺失时，该特征贡献为 0（跳过）
    - 单个特征值为 None 或 NaN → 当作 0.0 处理
    - 极端情况：没有任何特征可用于计算 → sim = intercept
    """
    dataset_sim = {}

    for ds_name, ds_feat in dataset_features.items():
        if excluded_names and ds_name in excluded_names:
            continue
        if excluded_series and get_dataset_series(ds_name) in excluded_series:
            continue

        sim = intercept  # 从截距开始累加

        for coeff_key, coeff_val in coefficients.items():
            # 剥离 "diff_" 前缀得到原始特征名
            base_name = coeff_key[5:] if coeff_key.startswith("diff_") else coeff_key

            target_val = _safe_float(target_features.get(base_name))
            kb_val = _safe_float(ds_feat.get(base_name))

            diff = kb_val - target_val  # KB - Target
            sim += coeff_val * diff

        dataset_sim[ds_name] = sim

    # 按 sim 降序排列，保持与旧版 (ds_name, value, dict) 三元素格式兼容
    dataset_sim_list = [(ds_name, sim, {}) for ds_name, sim in dataset_sim.items()]
    dataset_sim_list.sort(key=lambda x: -x[1])

    return dataset_sim_list


def csv_name_to_kb_name(file_name):
    """kropt_184.csv → kropt_184（匹配 KB 中的 Dataset_Meta_Info.Name）"""
    return file_name.replace(".csv", "")


def build_compatible_algos(algo_types_list, task_type=None, has_classification=True):
    """返回与 task_type 兼容的 algo_types_list 索引集合。

    通过算法注册表判断每个算法是否有对应任务类型的实现。

    Parameters
    ----------
    algo_types_list : list[str]
        算法类型列表。
    task_type : str or None
        任务类型（"classification" / "regression"），为 None 时返回全部。
    has_classification : bool
        当 task_type 未指定时，根据此参数判断分类/回归。

    Returns
    -------
    set
        兼容的算法索引集合。
    """
    registry, alias_map = get_registry()
    is_cls = (task_type == "classification") if task_type else has_classification
    compatible = set()
    for idx, algo in enumerate(algo_types_list):
        canonical = alias_map.get(algo, algo)
        if canonical not in registry:
            continue
        cls_clf, cls_rgr, _ = registry[canonical]
        if is_cls:
            if cls_clf is not None:
                compatible.add(idx)
        else:
            if cls_rgr is not None:
                compatible.add(idx)
    return compatible


def generate_baselines(records_by_ds, algo_types_list, exclude_kb_name, cfg,
                       kb_storage=None, excluded_series=None, task_type=None):
    """生成默认参数基线 + 随机采样基线配置。

    Parameters
    ----------
    records_by_ds : OrderedDict
        KB 记录分组索引。
    algo_types_list : list[str]
        算法类型列表。
    exclude_kb_name : str
        留一法排除的数据集名。
    cfg : dict
        实验配置。
    kb_storage : KnowledgeBaseStorage or None
        知识库实例（用于获取随机采样的超参数）。
    excluded_series : set or None
        留一法排除的系列名。
    task_type : str or None
        任务类型。

    Returns
    -------
    list[dict]
        基线配置列表。
    """
    baselines = []
    rng = __import__("random").Random(cfg["datasets"]["random_seed"])

    algo_configs = cfg.get("baseline", {}).get("algorithm_configs", {})
    for algo in cfg["baseline"]["default_algorithms"]:
        hp = algo_configs.get(algo, {})
        baselines.append({
            "config_id": f"BASELINE_{algo}",
            "algorithm_type": algo,
            "hyperparams": hp,
            "dataset_name": None,
            "source_dataset_id": None,
            "source_type": "baseline_default",
            "recommended_by": [],
        })

    compatible_algos = (build_compatible_algos(algo_types_list, task_type=task_type)
                       if task_type else None)
    candidates = []
    for ds_name, ds_recs in records_by_ds.items():
        if ds_name == exclude_kb_name:
            continue
        if excluded_series and get_dataset_series(ds_name) in excluded_series:
            continue
        for j in range(len(ds_recs["ids"])):
            algo_idx = ds_recs["algos"][j]
            if compatible_algos is not None and algo_idx not in compatible_algos:
                continue
            candidates.append((ds_recs["ids"][j], algo_idx, ds_name))

    n_random = cfg["baseline"]["random_samples"]
    sampled = rng.sample(candidates, min(n_random, len(candidates))) if candidates else []

    for i, (rid, algo_idx, ds_name) in enumerate(sampled):
        hp = {}
        if kb_storage:
            rec_full = kb_storage.get(rid)
            if rec_full:
                hp = rec_full.get("Algorithm_Configuration", {}).get("Hyperparameters", {})
        baselines.append({
            "config_id": f"RANDOM_{i+1:02d}",
            "algorithm_type": algo_types_list[algo_idx],
            "hyperparams": hp,
            "dataset_name": ds_name,
            "source_dataset_id": ds_name,
            "source_type": "baseline_random",
            "recommended_by": [],
        })

    return baselines
