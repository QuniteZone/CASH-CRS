"""
retrieval.py — CRS 检索引擎（多视图相似度版）

提供基于多视图元特征相似度的核心检索功能：
- compute_sim: 将35维元特征按6个视图分别计算欧氏距离，
  经指数归一化后加权融合得到综合相似度 S_sim。
- 算法-任务类型兼容性过滤
- 基线配置生成
"""
import json
import math
import logging

from Utils.algorithm_registry import get_registry
from Utils.config_loader import load_config
from Utils.data_utils import get_dataset_series

logger = logging.getLogger(__name__)

# 多视图相似度 D_max^v 全局缓存（懒计算，每个视图一个 float）
_DMAX_CACHE = None


def _safe_float(v):
    """将值安全转为 float，None/NaN 转为 0.0。"""
    if v is None:
        return 0.0
    if isinstance(v, float) and math.isnan(v):
        return 0.0
    return float(v)


def compute_sim(target_features, dataset_features,
                excluded_names=None, excluded_series=None,
                weights=None):
    """基于多视图元特征的相似度检索。

    将 Config/default.yaml → meta_features.feature_views 中定义的35个元特征，
    按6个视图分别计算欧氏距离，经指数归一化后加权融合：

        Dist_v(T, D_i) = sqrt( Σ (kb_val - target_val)² )    # 视图v的欧氏距离
        S_v(T, D_i)    = exp(-Dist_v / (0.1 * D_max^v))       # 指数归一化到 (0, 1]
        S_sim(T, D_i)  = Σ w_v × S_v(T, D_i)                  # 加权融合

    D_max^v 在首次调用时从 KB 全库懒计算并缓存到模块级全局变量 _DMAX_CACHE。

    Parameters
    ----------
    target_features : dict
        目标数据集的元特征字典 {feature_name: value}。
    dataset_features : dict
        KB 数据集特征映射 {ds_name: {feature_name: value}}。
    excluded_names : set or None
        需要排除的数据集名集合（留一法排除自身）。
    excluded_series : set or None
        需要排除的数据集系列名集合（留一法排除同系列）。
    weights : list[float] or None
        6个视图的权重列表。为 None 时从 Config 加载默认权重。

    Returns
    -------
    dataset_sim_list : list of (ds_name, sim, empty_dict)
        按 S_sim 降序排列，与旧版 dataset_sim_list 格式兼容：
        [(ds_name, sim_value, {}), ...]

    Notes
    -----
    - 仅使用 feature_views 中定义的35个特征，其他特征忽略
    - 特征缺失时，该特征贡献为 0（视为值与目标相同）
    - 单个特征值为 None 或 NaN → 当作 0.0 处理
    - 如果 D_max^v = 0（视图内所有特征值相同），该视图 S_v = 1.0
    """
    # ── 1. 加载视图配置 ──
    cfg = load_config()
    mf = cfg["meta_features"]
    if weights is None:
        weights = mf["weights"]

    # 从 default.yaml → meta_features.feature_views 动态构建视图
    feature_views_cfg = mf["feature_views"]
    views = []
    vi = 0  # weights 索引
    for key, val in feature_views_cfg.items():
        if key == "feature_nums":
            continue  # 跳过总特征数说明字段
        feats = [f.strip() for f in val["feature"].split(",")]
        views.append((key, feats, weights[vi]))
        vi += 1

    logger.debug("compute_sim: 加载 %d 个视图, 权重=%s, 总特征数=%d",
                 len(views), weights, sum(len(v[1]) for v in views))

    # ── 2. 懒计算 D_max^v（每个视图在 KB 中的最大欧氏距离） ──
    global _DMAX_CACHE
    if _DMAX_CACHE is None:
        _DMAX_CACHE = {}
        ds_list = list(dataset_features.values())
        n = len(ds_list)

        for view_name, feats, _ in views:
            max_dist = 0.0
            for i in range(n):
                fi = ds_list[i]
                for j in range(i + 1, n):
                    fj = ds_list[j]
                    sq_sum = 0.0
                    for feat in feats:
                        vi = _safe_float(fi.get(feat))
                        vj = _safe_float(fj.get(feat))
                        diff = vi - vj
                        sq_sum += diff * diff
                    dist = math.sqrt(sq_sum)
                    if dist > max_dist:
                        max_dist = dist
            _DMAX_CACHE[view_name] = max_dist if max_dist > 0 else 1.0

        logger.debug("compute_sim: D_max^v = %s",
                     {k: f"{v:.6f}" for k, v in _DMAX_CACHE.items()})

    # ── 3. 核心计算：对每个 KB 数据集计算多视图相似度 ──
    dataset_sim = {}

    for ds_name, ds_feat in dataset_features.items():
        if excluded_names and ds_name in excluded_names:
            continue
        if excluded_series and get_dataset_series(ds_name) in excluded_series:
            continue

        s_sim = 0.0

        for view_name, feats, weight in views:
            dmax_v = _DMAX_CACHE[view_name]

            # 计算该视图的欧氏距离
            sq_sum = 0.0
            for feat in feats:
                tv = _safe_float(target_features.get(feat))
                kv = _safe_float(ds_feat.get(feat))
                diff = tv - kv
                sq_sum += diff * diff

            dist = math.sqrt(sq_sum)
            s_v = math.exp(-dist / (0.1 * dmax_v))
            s_sim += weight * s_v

        dataset_sim[ds_name] = s_sim

    # 按 S_sim 降序排列（高到低，値越大越相似）
    dataset_sim_list = [(ds_name, sim, {}) for ds_name, sim in dataset_sim.items()]
    dataset_sim_list.sort(key=lambda x: x[1], reverse=True) # 按 S_sim 降序排列

    return dataset_sim_list


def compute_sim1(target_features, dataset_features,
                              excluded_names=None, excluded_series=None):
    """备份：计算加权线性差分相似度（自动加载 Config/default.yaml 中的权重配置）。

    内部从 default.yaml 读取 model_weight_coeff 路径，加载 OLS 回归系数，
    对 KB 中每个数据集计算：
        sim = intercept + Σ(coeff_i × |kb_val_i - target_val_i|)

    系数 key 为 "diff_xxx" 格式，函数自动剥离 "diff_" 前缀以匹配元特征名。

    Parameters
    ----------
    target_features : dict
        目标数据集的元特征字典 {feature_name: value}。
    dataset_features : dict
        KB 数据集特征映射 {ds_name: {feature_name: value}}。
    excluded_names : set or None
        需要排除的数据集名集合（留一法排除自身）。
    excluded_series : set or None
        需要排除的数据集系列名集合（留一法排除同系列）。

    Returns
    -------
    dataset_sim_list : list of (ds_name, sim, empty_dict)
        按 sim 升序排列的列表，与旧版 dataset_sim_list 格式兼容：
        [(ds_name, sim_value, {}), ...]

    Notes
    -----
    - 系数中某个 diff_* 特征在目标/KB 中缺失时，该特征贡献为 0（跳过）
    - 单个特征值为 None 或 NaN → 当作 0.0 处理
    - 极端情况：没有任何特征可用于计算 → sim = intercept
    """
    # ── 内部加载权重系数 ──
    cfg = load_config()
    coeff_path = cfg["paths"]["model_weight_coeff"]
    with open(coeff_path, "r", encoding="utf-8") as f:
        coeff_raw = json.load(f)
    model_key = list(coeff_raw.keys())[0]
    model_data = coeff_raw[model_key]
    coefficients = model_data["coefficients"]
    intercept = model_data.get("intercept", 0.0)

    logger.debug("compute_sim_weighted: 加载模型 '%s', %d 个系数, intercept=%.6f",
                 model_data.get("name", model_key), len(coefficients), intercept)

    # ── 核心计算 ──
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

            diff = abs(kb_val - target_val)  # |KB - Target|
            sim += coeff_val * diff

        dataset_sim[ds_name] = sim

    # 按 sim 升序排列（即从低到高排序），保持与旧版 (ds_name, value, dict) 三元素格式兼容
    dataset_sim_list = [(ds_name, sim, {}) for ds_name, sim in dataset_sim.items()]
    dataset_sim_list.sort(key=lambda x: x[1])  # 从低到高排序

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
