"""
2.6.FeatureJsonNormalize.py — 元特征 Per-Feature 归一化 (SymLog + IQR + MinMax)

【功能概述】
对 2.5.Extract_Data_FE.py 生成的原始元特征 JSON 缓存进行三阶段归一化处理，
消除不同特征之间量纲差异和极端值的影响。输出归一化后的特征缓存，供
3.Build_CASH_KB.py 构建知识库使用。

【三阶段处理流程】
阶段1 — SymLog 压缩:
  对称 log 变换: sign(x) * log(1 + |x|)
  保留正负号，压缩极端动态范围（可处理 10^30 级别的离群值）

阶段2 — IQR 边界判定:
  在 SymLog 空间对每个特征独立计算 Q1/Q3/IQR
  使用 Tukey's fences 确定正常值边界: [Q1 - k*IQR, Q3 + k*IQR]（k 默认 1.5）
  IQR=0 的退化特征做特殊处理（用中位数 ± spread 作为边界）

阶段3 — MinMax 归一化:
  正常值 → MinMax 映射到 [0, 1]（默认 clip_min/clip_max 可配置）
  低于下限 clip 到 0，高于上限 clip 到 1

【实现逻辑】
- 从 Config 读取输入缓存路径 meta_cache 和归一化参数
- 归一化统计参数 Normalization_Stats_iqr.json 支持复用：
  ├── 存在 → 直接加载（复用 SymLog 空间计算的 IQR 参数）
  └── 不存在 → 对每个特征: 原始值 → SymLog → 计算 Q1/Q3/IQR → 保存
- 使用 ProcessPoolExecutor 并行对每个数据集应用归一化
- compute_per_feature_stats() 遍历所有数据集，计算各特征在 SymLog 空间的统计量
- _normalize_batch() 子进程 worker 执行实际的归一化操作
- 退化处理: 当 IQR=0（超过 50% 数据值相同），使用中位数 ± 1% 范围作为边界
- 输出 Meta_Features_Norm_Cache_{timestamp}.json

2.6.FeatureJsonNormalize.py — 元特征 Per-Feature 归一化 (SymLog + IQR + MinMax)

对 2.5.Extract_Data_FE.py 生成的原始元特征 JSON 缓存进行三阶段处理:
  阶段1: SymLog 压缩 — 压缩极端动态范围 (可处理 10^30 级别的离群值)
  阶段2: IQR 边界判定 — 在 SymLog 空间计算 Q1/Q3/IQR, outlier = Q1-1.5*IQR ~ Q3+1.5*IQR
  阶段3: MinMax 归一化 — 正常值映射到 [0, 1], 异常值 clip 到 0/1

处理流程:
  1. 从 Config 读取输入缓存路径 (meta_cache)
  2. 检查是否已有 Normalization_Stats_iqr.json
     ├── 有 → 直接加载 (复用在 SymLog 空间计算的 IQR 参数)
     └── 无 → 对每个特征: 原始值 → SymLog → 计算 Q1/Q3/IQR/边界, 保存统计参数
  3. 使用 ProcessPoolExecutor 并行对每个数据集应用: 原始值 → SymLog → IQR 判断 → MinMax
  4. 保存归一化后的特征缓存 (meta_norm_cache)

配置来源: Config/default.yaml (paths.*, normalization.*, processing.n_workers)
"""

import json
import os
import sys
import time
import logging
import warnings
import concurrent.futures
import datetime

import numpy as np


warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------------
# 1. 路径配置 (全部从 Config/default.yaml 读取)
# --------------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.append(PROJECT_ROOT)

from Utils.config_loader import load_config

cfg = load_config()
current_time_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

# 输入缓存 (Config 中已指定具体文件)
CACHE_FILE = cfg["paths"]["meta_cache"]

# 输出目录 (Config 中指定)
RAW_DATA_DIR = cfg["paths"]["raw_sources_data"]
os.makedirs(RAW_DATA_DIR, exist_ok=True)

STATS_FILE = os.path.join(RAW_DATA_DIR, "Normalization_Stats_iqr.json")
NORM_FILE  = os.path.join(RAW_DATA_DIR, f"Meta_Features_Norm_Cache_{current_time_str}.json")
LOG_FILE   = os.path.join(RAW_DATA_DIR, f"Normalize_FE_{current_time_str}.log")

# 归一化参数
CLIP_MIN = cfg.get("normalization", {}).get("clip_min", 0.0)
CLIP_MAX = cfg.get("normalization", {}).get("clip_max", 1.0)
N_WORKERS = cfg.get("processing", {}).get("n_workers", 8)
IQR_MULTIPLIER = 1.5  # IQR 倍数, 标准 Tukey's fences

# --------------------------------------------------------------------------------
# 2. 日志配置
# --------------------------------------------------------------------------------
class DualLogger:
    def __init__(self, filepath, stream):
        self.terminal = stream
        self.log_file = open(filepath, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        clean_msg = message.replace('\r', '')
        if clean_msg:
            self.log_file.write(clean_msg)
            self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def close(self):
        self.log_file.close()

sys.stdout = DualLogger(LOG_FILE, sys.stdout)
sys.stderr = DualLogger(LOG_FILE, sys.stderr)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------------
# 3. 工具函数
# --------------------------------------------------------------------------------
def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def symlog(x):
    """对称 log 压缩: sign(x) * log(1 + |x|), 保留正负号"""
    return np.sign(x) * np.log1p(np.abs(x))


# --------------------------------------------------------------------------------
# 4. Phase 1: 计算每个特征在 SymLog 空间的 IQR 边界参数
# --------------------------------------------------------------------------------
def compute_per_feature_stats(raw_cache):
    """
    遍历所有特征，先对原始值做 SymLog 压缩，再在 SymLog 空间计算 Q1/Q3/IQR，
    然后用 Tukey's fences 确定边界: [Q1 - k*IQR, Q3 + k*IQR]。

    Returns
    -------
    dict: {feature_name: {lower, upper, q1, q3, iqr, raw_min, raw_max, n_valid}}
          lower/upper 位于 SymLog 空间，用于 MinMax 边界。
          raw_min/raw_max 为原始值空间（仅供参考）。
    """
    all_features = None
    for ds_name, features in raw_cache.items():
        if isinstance(features, dict) and "error" not in features:
            all_features = list(features.keys())
            break
    if all_features is None:
        raise ValueError("缓存中无有效数据集。")

    n_datasets = sum(1 for v in raw_cache.values()
                     if isinstance(v, dict) and "error" not in v)
    logger.info(f"检测到 {len(all_features)} 个特征, "
                f"基于 {n_datasets} 个数据集计算统计 "
                f"(SymLog → IQR(k={IQR_MULTIPLIER}) → 边界确定)")

    stats = {}
    for feat_name in all_features:
        vals = []
        for features in raw_cache.values():
            if isinstance(features, dict) and "error" not in features:
                v = features.get(feat_name)
                if v is not None:
                    vals.append(float(v))

        if len(vals) == 0:
            stats[feat_name] = {"lower": 0.0, "upper": 1.0,
                                "q1": 0.0, "q3": 0.0, "iqr": 0.0,
                                "raw_min": 0.0, "raw_max": 0.0,
                                "n_valid": 0}
            continue

        vals_sorted = sorted(vals)
        n = len(vals_sorted)
        raw_min = vals_sorted[0]
        raw_max = vals_sorted[-1]

        # 先 SymLog，在压缩后的空间计算 Q1/Q3/IQR
        symlog_vals = sorted(symlog(np.array(vals_sorted)))

        # 四分位位置
        q1_idx = int(n * 0.25)
        q3_idx = int(n * 0.75)
        q1 = symlog_vals[max(0, q1_idx)]
        q3 = symlog_vals[min(n - 1, q3_idx)]
        iqr = q3 - q1

        # Tukey's fences: [Q1 - k*IQR, Q3 + k*IQR]
        lower = q1 - IQR_MULTIPLIER * iqr
        upper = q3 + IQR_MULTIPLIER * iqr

        # 退化处理: 如果 IQR == 0 (超过50%的数据值相同)
        if iqr == 0.0 and n > 1:
            median_idx = n // 2
            mid = symlog_vals[median_idx]
            spread = max(abs(symlog_vals[-1] - symlog_vals[0]) * 0.01, 1e-12)
            lower = mid - spread
            upper = mid + spread

        # 确保 lower < upper (数值保护)
        if upper <= lower:
            mid = (lower + upper) / 2.0
            lower = mid - 1e-12
            upper = mid + 1e-12

        stats[feat_name] = {
            "lower": float(lower),
            "upper": float(upper),
            "q1": float(q1),
            "q3": float(q3),
            "iqr": float(iqr),
            "raw_min": raw_min,
            "raw_max": raw_max,
            "n_valid": n
        }

    # 打印 SymLog 空间 IQR 最大的 5 个特征
    iqr_list = [(fn, s["iqr"])
                for fn, s in stats.items() if s["n_valid"] > 0]
    iqr_list.sort(key=lambda x: x[1], reverse=True)
    logger.info("SymLog 空间 IQR 最大的 5 个特征:")
    for fn, iqr_val in iqr_list[:5]:
        s = stats[fn]
        logger.info(f"  {fn}: q1_symlog={s['q1']:.4g}, q3_symlog={s['q3']:.4g}, "
                    f"iqr_symlog={iqr_val:.4g}, "
                    f"raw=[{s['raw_min']:.4g}, {s['raw_max']:.4g}], "
                    f"有效值数={s['n_valid']}")

    # 打印 IQR=0 的特征
    zero_iqr = [(fn, s["n_valid"]) for fn, s in stats.items()
                if s["iqr"] == 0 and s["n_valid"] > 0]
    if zero_iqr:
        logger.info(f"SymLog 空间 IQR=0 的特征 ({len(zero_iqr)} 个, 已退化处理):")
        for fn, nv in zero_iqr[:10]:
            s = stats[fn]
            logger.info(f"  {fn}: n_valid={nv}, lower={s['lower']:.4g}, "
                        f"upper={s['upper']:.4g}")

    return stats


# --------------------------------------------------------------------------------
# 5. Phase 2 Worker: 应用 SymLog + IQR + MinMax 归一化 (子进程)
# --------------------------------------------------------------------------------
def _normalize_batch(args):
    """
    子进程 worker: 对一批数据集进行 SymLog → IQR 边界 → MinMax。

    IQR 边界: normal_range = [Q1 - k*IQR, Q3 + k*IQR], 在 SymLog 空间。
    正常值 → MinMax 到 [0,1]; 低于下限的 clip 到 0; 高于上限的 clip 到 1。

    args: (batch_datasets, stats)  其中 stats 的 lower/upper 位于 SymLog 空间。
    返回: {dataset_name: {feature: norm_value_in_[0,1], ...}}
    """
    batch_datasets, stats = args

    normalized = {}
    for ds_name, features in batch_datasets:
        norm_feat = {}
        for feat_name, value in features.items():
            # ---- 步骤 1: 空/无效值处理 ----
            if value is None:
                norm_feat[feat_name] = CLIP_MIN
                continue
            try:
                val = float(value)
            except (ValueError, TypeError):
                norm_feat[feat_name] = CLIP_MIN
                continue

            # ---- 步骤 2: SymLog 压缩 ----
            symlog_val = symlog(val)

            # ---- 步骤 3: 获取归一化参数 ----
            s = stats.get(feat_name)
            if s is None:
                # 无统计参数的特征（不常见）。SymLog 值可能超出 [0,1]，
                # 必须同样夹到 [CLIP_MIN, CLIP_MAX]，否则同一个特征缓存里
                # 会混入越界值，破坏下游按 [0,1] 设计的距离/权重计算。
                norm_feat[feat_name] = max(CLIP_MIN, min(CLIP_MAX, float(symlog_val)))
                continue

            # ---- 步骤 4: IQR 边界 MinMax (stats 的 lower/upper 在 SymLog 空间) ----
            lower, upper = s["lower"], s["upper"]
            if upper <= lower:
                norm_feat[feat_name] = (CLIP_MIN + CLIP_MAX) / 2.0
            else:
                norm_val = (symlog_val - lower) / (upper - lower)
                norm_feat[feat_name] = max(CLIP_MIN, min(CLIP_MAX, norm_val))

        normalized[ds_name] = norm_feat

    return normalized


# --------------------------------------------------------------------------------
# 6. 主流程
# --------------------------------------------------------------------------------
def main():
    t_start = time.time()
    logger.info("=" * 60)
    logger.info("2.6.FeatureJsonNormalize.py — SymLog + IQR + MinMax 归一化")
    logger.info("=" * 60)

    # ---- Step 1: 从 Config 读取输入缓存文件 ----
    cache_path = CACHE_FILE
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"配置文件指定的缓存文件不存在: {cache_path}")
    raw_cache = load_json(cache_path)

    valid_count = sum(1 for v in raw_cache.values()
                      if isinstance(v, dict) and "error" not in v)
    error_count = sum(1 for v in raw_cache.values()
                      if isinstance(v, dict) and "error" in v)
    logger.info(f"加载完成: {valid_count} 个有效数据集, "
                f"{error_count} 个错误记录")

    # ---- Step 2: 加载或计算归一化参数 ----
    if os.path.exists(STATS_FILE):
        stats = load_json(STATS_FILE)
        logger.info(f"已加载现有归一化参数: {STATS_FILE}")
        logger.info(f"  (含 {len(stats)} 个特征的 IQR 统计参数)")
    else:
        logger.info("未找到归一化参数文件，开始计算 per-feature 统计量...")
        stats = compute_per_feature_stats(raw_cache)
        save_json(STATS_FILE, stats)
        logger.info(f"归一化参数已保存: {STATS_FILE}")

    # ---- Step 3: 并行归一化 ----
    valid_datasets = [(ds_name, features)
                      for ds_name, features in raw_cache.items()
                      if isinstance(features, dict) and "error" not in features]
    n_total = len(valid_datasets)

    batch_size = max(1, (n_total + N_WORKERS - 1) // N_WORKERS)
    batches = [valid_datasets[i:i + batch_size]
               for i in range(0, n_total, batch_size)]
    logger.info(f"开始并行归一化 ({N_WORKERS} workers, "
                f"{len(batches)} 批, 每批 ~{batch_size} 个数据集)")

    norm_start = time.time()
    normalized_cache = {}
    done_count = 0

    worker_args = [(batch, stats) for batch in batches]

    with concurrent.futures.ProcessPoolExecutor(max_workers=N_WORKERS) as executor:
        fut_map = {executor.submit(_normalize_batch, a): i
                   for i, a in enumerate(worker_args)}
        try:
            for fut in concurrent.futures.as_completed(fut_map):
                done_count += 1
                try:
                    batch_result = fut.result()
                    normalized_cache.update(batch_result)
                    elapsed = time.time() - norm_start
                    logger.info(f"  进度: {done_count}/{len(batches)} 批完成, "
                                f"已处理 {len(normalized_cache)}/{n_total} 个")
                except Exception as e:
                    logger.error(f"  批次 {fut_map[fut]} 异常: {e}")

        except KeyboardInterrupt:
            logger.warning("收到 Ctrl+C，正在取消未完成的任务...")
            for f in fut_map:
                f.cancel()
            executor.shutdown(wait=False)
            raise

    # ---- Step 4: 保存归一化缓存 ----
    save_json(NORM_FILE, normalized_cache)
    total_elapsed = time.time() - t_start

    logger.info("=" * 60)
    logger.info("归一化处理完成 (SymLog → IQR → MinMax)")
    logger.info(f"  输入: {os.path.basename(cache_path)} ({n_total} 个数据集)")
    logger.info(f"  输出: {os.path.basename(NORM_FILE)}")
    logger.info(f"  参数: {os.path.basename(STATS_FILE)} ({len(stats)} 个特征)")
    logger.info(f"  流程: SymLog → IQR(k={IQR_MULTIPLIER}) → "
                f"MinMax [{CLIP_MIN}, {CLIP_MAX}] (异常值 clip 到边界)")
    logger.info(f"  总耗时: {total_elapsed:.1f} 秒")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
