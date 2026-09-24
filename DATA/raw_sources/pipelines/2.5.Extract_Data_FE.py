"""
2.5.Extract_Data_FE.py — 元特征提取流水线

【功能概述】
从 DATA/SourceDatasets 目录下读取所有 CSV 数据集文件，提取每个数据集的元特征
（Meta-Features）。具有断点续传和实时保存能力，支持单数据集测试模式和批量
并行提取模式。提取结果缓存到 JSON 文件，供 2.6.FeatureJsonNormalize.py 做归一化。

【核心功能】
1. 数据集预处理 — clean_dataset() 清洗 CSV 数据：
   - 丢弃全空列
   - 最后一列视为目标变量 y
   - 数值列用均值填充缺失值
   - 类别列用众数填充 + LabelEncoder 编码
   - y 为字符串类型时强制 LabelEncoder 编码（确保回归/分类模型可计算）
2. 元特征提取 — 通过 MetaFeatureExtractor 提取数据集的结构特征
   （如统计量、信息论特征、复杂度等）
3. 并行处理 — ProcessPoolExecutor + as_completed：
   - 多进程并行提取，限制 TF 线程数防止 oversubscription
   - 每完成一批实时落盘（断点续传机制）
   - 支持 Ctrl+C 安全取消

【实现逻辑】
- DualLogger 类同时将输出写入终端和日志文件
- load_cache() / save_cache() 实现断点续传：已提取的数据集跳过，只处理新的
- _process_batch() 子进程 worker：每个 worker 独立创建 MetaFeatureExtractor 实例，
  避免 TensorFlow 跨进程冲突
- 循环内限制 TF_NUM_INTRAOP_THREADS / OMP_NUM_THREADS 等环境变量
- 支持 RUN_SINGLE_TEST 模式：单独测试单个数据集，不保存缓存
- 特征值中的 NaN/None 统一转为 None，float/int 统一转为 float，非数值转为 str
- 启动方式 (nohup 后台运行):
nohup env \
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 \
OMP_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
BLAS_NUM_THREADS=1 \
python 2.5.Extract_Data_FE.py > "../data/2.5.Extract_Data_FE.log" 2>&1 &

    查看日志: 
tail -50f "../data/2.5.Extract_Data_FE.log"
    杀死进程: 
pkill -f "2.5.Extract_Data_FE"


【输出】
- Meta_Features_Cache_{timestamp}.json：原始元特征缓存
- Extract_FE_{timestamp}.log：运行日志

2.5.Extract_Data_FE.py

专门用于提取 DATA/SourceDatasets 目录下所有 CSV 数据集的元特征。
具有断点续传（读取现有缓存）和实时保存（提取一个保存一个）的能力，
并将执行过程记录到日志文件中。
"""

import json
import os
import sys
import time
import argparse
import logging
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import traceback
import warnings
import concurrent.futures
import multiprocessing as mp  # 仅用于 cpu_count()

# 屏蔽常规警告
warnings.filterwarnings("ignore")

import datetime

# --------------------------------------------------------------------------------
# 1. 路径配置 (全部从 Config/default.yaml 读取)
# --------------------------------------------------------------------------------
# 项目根目录（基于当前文件位置自动定位：pipelines/ → 项目根目录）
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.append(PROJECT_ROOT)

# 导入特征提取模块与配置加载器
from MetaFeatures.extractor import MetaFeatureExtractor
from Utils.config_loader import load_config

# 加载全局配置 (config_loader 已自动将相对路径解析为绝对路径)
cfg = load_config()
current_time_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

# 数据集来源目录 (从 Config 读取，已解析为绝对路径)
DATASETS_DIR = cfg["datasets"]["source_dir"]

# 所有输出数据（缓存 + 日志）统一存放到 DATA/raw_sources/data/
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "DATA", "raw_sources", "data")
os.makedirs(OUTPUT_DIR, exist_ok=True)
CACHE_FILE = os.path.join(OUTPUT_DIR, f"Meta_Features_Cache_{current_time_str}.json")
LOG_FILE  = os.path.join(OUTPUT_DIR, f"Extract_FE_{current_time_str}.log")

# --------------------------------------------------------------------------------
# 2. 日志配置与终端输出重定向
# --------------------------------------------------------------------------------
class DualLogger:
    """同时将输出写入终端和日志文件"""
    def __init__(self, filepath, stream):
        self.terminal = stream
        self.log_file = open(filepath, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        # 移除可能破坏日志文件的 tqdm 回车符/转义符
        clean_msg = message.replace('\r', '')
        if clean_msg.strip():
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            # 带换行的为完整行（logger 输出）-> 加时间戳
            # 不带换行的为 tqdm 进度更新 -> 加时间戳 + 补换行
            if clean_msg.endswith('\n'):
                self.log_file.write(f"[{timestamp}] {clean_msg}")
            else:
                self.log_file.write(f"[{timestamp}] {clean_msg}\n")
            self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def close(self):
        self.log_file.close()

# 重定向标准输出和标准错误
sys.stdout = DualLogger(LOG_FILE, sys.stdout)
sys.stderr = DualLogger(LOG_FILE, sys.stderr)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout) # 只需要挂载重定向后的 stdout
    ]
)
logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------
# 3. 缓存管理模块
# --------------------------------------------------------------------------------
def load_cache():
    """加载已提取的元特征缓存文件"""
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"读取缓存文件失败: {e}。将初始化为空缓存。")
            return {}
    return {}

def save_cache(cache):
    """实时保存缓存文件"""
    # 为了避免写入中途崩溃导致文件损坏，先写入临时文件，再重命名
    temp_file = CACHE_FILE + ".tmp"
    try:
        with open(temp_file, 'w', encoding='utf-8') as f:
            json.dump(cache, f, indent=2, ensure_ascii=False)
        os.replace(temp_file, CACHE_FILE)
    except Exception as e:
        logger.error(f"保存缓存文件失败: {e}")

# --------------------------------------------------------------------------------
# 4. 数据预处理模块 (从 3.Build_CASH_KB.py 迁移)
# --------------------------------------------------------------------------------
def clean_dataset(csv_path):
    """
    基础数据集健壮性预处理。
    防止数据集中存在的空值 (NaN) 或非数值类型 (String/Object) 导致提取器崩溃。
    """
    df = pd.read_csv(csv_path)

    # 丢弃全空的列
    df = df.dropna(axis=1, how='all')

    # 约定分离 X 和 y：默认最后一列是目标变量
    X = df.iloc[:, :-1].copy()
    y = df.iloc[:, -1].copy()

    # 遍历处理 X 的缺失值与类别编码
    for col in X.columns:
        if X[col].dtype == 'object' or str(X[col].dtype) == 'category':
            mode_val = X[col].mode()
            X[col].fillna(mode_val[0] if not mode_val.empty else "Unknown", inplace=True)
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))
        else:
            mean_val = X[col].mean()
            X[col].fillna(mean_val if not pd.isna(mean_val) else 0, inplace=True)

    # 遍历处理 y 的缺失值与类别编码
    if y.isnull().any():
        if y.dtype == 'object' or str(y.dtype) == 'category':
            mode_val = y.mode()
            y.fillna(mode_val[0] if not mode_val.empty else "Unknown", inplace=True)
        else:
            mean_val = y.mean()
            y.fillna(mean_val if not pd.isna(mean_val) else 0, inplace=True)

    # 如果 y 是字符串类型，也必须进行 LabelEncoder 编码，否则会导致后续回归/分类模型计算失败
    if y.dtype == 'object' or str(y.dtype) == 'category':
        y = pd.Series(LabelEncoder().fit_transform(y.astype(str)), index=y.index)

    return X, y

# --------------------------------------------------------------------------------
# 5. 单个数据集测试逻辑
# --------------------------------------------------------------------------------
def test_single_dataset(dataset_name):
    """
    专门用于单独测试某一个数据集的特征提取情况。
    不会保存到全局缓存，仅在控制台打印提取结果和耗时。
    """
    logger.info(f"=== 开始单独测试数据集: {dataset_name} ===")

    # 模糊匹配寻找文件 (支持不带 .csv 后缀传入)
    target_filename = dataset_name if dataset_name.lower().endswith('.csv') else f"{dataset_name}.csv"
    csv_path = None

    for f in os.listdir(DATASETS_DIR):
        if f.lower() == target_filename.lower():
            csv_path = os.path.join(DATASETS_DIR, f)
            break

    if not csv_path:
        logger.error(f"在目录 {DATASETS_DIR} 中未找到数据集: {target_filename}")
        return

    logger.info(f"找到文件: {csv_path}")
    logger.info("正在初始化 MetaFeatureExtractor ...")
    extractor = MetaFeatureExtractor(enable_implicit=False)

    start_time = time.time()
    try:
        logger.info("正在清洗数据...")
        X, y = clean_dataset(csv_path)

        unique_y = len(np.unique(y))
        task_type = 1 if unique_y < 20 else 0
        logger.info(f"推断任务类型: {'分类 (Classification)' if task_type == 1 else '回归 (Regression)'}")

        # 提取特征
        payload, features_vec = extractor.run(X, y, task_type=task_type)
        features = payload.get('meta_features', {})

        elapsed = time.time() - start_time
        logger.info(f"提取成功！耗时: {elapsed:.2f} 秒。")

        # 验证提取的特征数量和维度
        if isinstance(features, dict) and len(features) > 0:
            logger.info(f"共提取到 {len(features)} 个元特征字典项。")
            logger.info(f"输出的 featuresList 向量维度为: {len(features_vec)}")

            # 美化打印特征字典的前几项，证明提取和缩放成功
            preview = {k: features[k] for k in list(features.keys())[:5]}
            logger.info(f"特征值预览 (前5项, 原始值):\n{json.dumps(preview, indent=2, ensure_ascii=False)}")
        else:
            logger.info(f"提取结果异常: \n{features}")

    except Exception as e:
        elapsed = time.time() - start_time
        logger.error(f"提取失败! 耗时: {elapsed:.2f} 秒。错误信息: {e}")
        logger.debug(traceback.format_exc())

# --------------------------------------------------------------------------------
# 6. 并行处理模块 (子进程批量提取)
# --------------------------------------------------------------------------------
def _process_batch(batch_files):
    """
    子进程 worker：处理一批数据集，返回 {dataset_name → features_dict}。
    每个 worker 独立创建 MetaFeatureExtractor，避免 TF 跨进程冲突。
    clean_dataset 等函数通过 fork 继承，可直接调用。
    """
    import warnings
    warnings.filterwarnings("ignore")

    # 限制 TF 内部线程数，防止 24 个 Worker 互相争抢造成 oversubscription
    os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    # 关闭 tqdm 进度条（并行模式下毫无意义，且造成 I/O 风暴）
    os.environ["TQDM_DISABLE"] = "1"

    from MetaFeatures.extractor import MetaFeatureExtractor
    import pandas as pd
    import numpy as np

    # 确保 sys.path 有项目根目录 (fork 继承可能不完整)
    _root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
    if _root not in sys.path:
        sys.path.insert(0, _root)

    extractor = MetaFeatureExtractor(enable_implicit=False)
    results = {}

    for dataset_name, csv_path in batch_files:
        try:
            X, y = clean_dataset(csv_path)
            unique_y = len(np.unique(y))
            task_type = 1 if unique_y < 20 else 0
            payload, features_vec = extractor.run(X, y, task_type=task_type)
            features = payload.get('meta_features', {})

            clean_feat = {}
            if isinstance(features, dict):
                for k, v in features.items():
                    if pd.isna(v) or v is None:
                        clean_feat[k] = None
                    else:
                        clean_feat[k] = float(v) if isinstance(v, (float, np.floating, int, np.integer)) else str(v)
            else:
                clean_feat = {"raw_features": str(features)}
            results[dataset_name] = clean_feat
        except Exception as e:
            results[dataset_name] = {"error": str(e)}

    return results


# --------------------------------------------------------------------------------
# 7. 主流水线 (并行 ProcessPoolExecutor + as_completed)
# --------------------------------------------------------------------------------
def main():
    logger.info("=== 开始执行并行元特征提取流水线 (2.5.Extract_Data_FE) ===")

    if not os.path.exists(DATASETS_DIR):
        logger.error(f"数据集目录不存在: {DATASETS_DIR}")
        return

    # 1. 加载已有缓存
    cache = load_cache()
    initial_cache_size = len(cache)
    logger.info(f"已加载本地缓存特征，当前包含 {initial_cache_size} 个数据集。")

    # 2. 收集 CSV 文件，过滤已缓存的
    csv_files = [f for f in os.listdir(DATASETS_DIR) if f.lower().endswith('.csv')]
    total_files = len(csv_files)
    logger.info(f"在 {DATASETS_DIR} 中发现 {total_files} 个 CSV 文件。")

    n_workers = cfg.get("processing", {}).get("n_workers", mp.cpu_count())
    skip_count = 0
    todo_list = []

    for filename in csv_files:
        dataset_name = os.path.splitext(filename)[0]
        if dataset_name in cache and "error" not in cache[dataset_name]:
            skip_count += 1
            continue
        csv_path = os.path.join(DATASETS_DIR, filename)
        todo_list.append((dataset_name, csv_path))

    n_todo = len(todo_list)
    logger.info(f"需要提取: {n_todo} 个, 跳过(已有缓存): {skip_count} 个")
    logger.info(f"并行 Worker 数: {n_workers}")

    if n_todo == 0:
        logger.info("全部数据集已提取完毕，无需处理。")
        return

    # 3. 分批次
    batch_size = max(1, (n_todo + n_workers - 1) // n_workers)
    batches = [todo_list[i:i + batch_size] for i in range(0, n_todo, batch_size)]
    logger.info(f"划分为 {len(batches)} 个批次，每批约 {batch_size} 个数据集。")

    # 4. 并行执行 (ProcessPoolExecutor + as_completed)
    t_start = time.time()
    success_count = 0
    error_count = 0

    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as executor:
        fut_map = {executor.submit(_process_batch, b): i for i, b in enumerate(batches)}
        done_count = 0
        try:
            for fut in concurrent.futures.as_completed(fut_map):
                done_count += 1
                try:
                    batch_result = fut.result()
                    for ds_name, feat in batch_result.items():
                        if "error" in feat:
                            error_count += 1
                        else:
                            success_count += 1
                        cache[ds_name] = feat

                    # 每完成一批即落盘 (断点续传)
                    save_cache(cache)

                    elapsed = time.time() - t_start
                    logger.info(f"  进度: {done_count}/{len(batches)} 批完成 "
                                f"(成功 {success_count}, 失败 {error_count}, "
                                f"耗时 {elapsed:.0f}s)")
                except Exception as e:
                    logger.error(f"  批次 {fut_map[fut]} 子进程异常: {e}")
                    error_count += len(batches[fut_map[fut]])

        except KeyboardInterrupt:
            logger.warning("收到 Ctrl+C，正在取消未完成的任务...")
            for f in fut_map:
                f.cancel()
            executor.shutdown(wait=False)
            raise

    # 5. 最终统计
    elapsed = time.time() - t_start
    logger.info("=== 元特征提取流水线执行完毕 ===")
    logger.info(f"总文件数: {total_files}")
    logger.info(f"本次成功提取: {success_count}")
    logger.info(f"本次失败报错: {error_count}")
    logger.info(f"直接跳过(使用缓存): {skip_count}")
    logger.info(f"当前缓存总数: {len(cache)}")
    logger.info(f"总耗时: {elapsed:.1f} 秒 (并行 {n_workers} workers)")

if __name__ == "__main__":
    # 是否启用单点测试模式
    # 如果设为 True，则只会提取 TEST_DATASET_NAME 指定的数据集，不保存缓存
    # 如果设为 False，则执行批量提取流水线

    ### 单独测试单个数据集情况
    RUN_SINGLE_TEST = False  # 是否启用单点测试模式
    TEST_DATASET_NAME = "Click_prediction_small_42733"  # 测试数据集名称
 

    if RUN_SINGLE_TEST:
        test_single_dataset(TEST_DATASET_NAME)
    else:
        main()
