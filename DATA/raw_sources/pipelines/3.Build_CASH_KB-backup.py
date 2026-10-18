"""
3.Build_CASH_KB.py — CASH 知识库构建流水线（原始单线程版本，作为备份参考）

⚠️ 已废弃，不要用于正式重建。正式流程请使用 3.Build_CASH_KB.py。
   本文件缺少：config_quality 过滤、difficulty_score 注入、
   9RunResult 数据源注册、[0,1] 有界分数与原始分数字段。
   保留它仅用于对照旧版单线程实现。

【功能概述】
CASH 知识库构建流水线脚本（原始版本）。读取经过归一化处理的运行记录数据
（_Processed.json）和元特征缓存（Meta_Features_Norm_Cache.json），将元特征、
算法配置、性能得分等信息组装成统一的 Schema 格式，通过 KnowledgeBaseStorage
逐条写入 SQLite 知识库（cash_kb.db）。

本文件是 3.Build_CASH_KB.py（高速版本）的备份参考，保留了原始的单线程实现逻辑。
高速版在此基础上做了 ProcessPoolExecutor 并行组装 + executemany 批量写入优化。

【实现逻辑】
1. 从 RAW_JSON_LIST 遍历 6 个已处理的 _Processed.json 数据源文件
2. 实例化 KnowledgeBaseStorage（SQLite 底层 KV 存储）
3. 加载 Meta_Features_Norm_Cache.json 归一化元特征缓存
4. 根据配置决定特征维度（精简 52 维或全量 211 维）
5. get_feature_keys() — 读取 Config 中的 feature_selection.enabled 和 kept_features
6. get_meta_features() — 从缓存中获取元特征，支持子集筛选
7. 逐条记录处理:
   a. 生成基于内容的确定性 MD5 唯一 ID（防止重复入库）
      unique_string = source_name + dataset_name + algo_name + hyper_params_str
   b. 检查 ID 是否已存在（kb_storage.get()）
   c. 获取元特征（不存在或 error 则跳过）
   d. 组装标准 JSON Schema：
      - Knowledge_ID、Dataset_Meta_Info（含 Meta_Features）
      - Algorithm_Configuration（Algorithm + Hyperparameters）
      - Performance_Outcomes（Original_Metric/Score、Normalized_Score、Rank_Score）
      - Source
   e. kb_storage.put() 写入知识库
8. 定期打印进度（每 1000 条）

【特征维度】
- feature_selection.enabled=true  → kept_features 中的 52 维子集
- disabled                       → 归一化后的完整 211 维

Build_CASH_KB.py — CASH 知识库构建流水线脚本（备份版本）

主要功能：
1. 读取处理过的运行记录数据（包含归一化后的性能得分）。
2. 加载由 2.6.FeatureJsonNormalize.py 归一化后的元特征缓存 (Meta_Features_Norm_Cache.json)。
3. 将元特征、算法配置、性能得分等信息组装成统一的 Schema 格式。
4. 将标准化的文档存入底层的 SQLite 知识库 (KnowledgeBaseStorage) 中。

特征维度：
  - 若配置 feature_selection.enabled=true，则使用 kept_features 中的 52 维子集
  - 若 disabled，则使用归一化后的完整 211 维特征

"""

import json
import os
import sys
import hashlib

# 屏蔽常规警告，保持控制台输出整洁
import warnings
warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------------
# 1. 环境变量与路径配置
# --------------------------------------------------------------------------------
# 确保能找到项目根目录模块 (用于导入自定义的 Storage 和 MetaFeatures 模块)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.append(PROJECT_ROOT)

# 导入底层存储模块与配置加载器
from DATA.Storage.cash_storage import KnowledgeBaseStorage
from Utils.config_loader import load_config

# 加载全局配置
cfg = load_config()

# 定义核心目录和文件路径
DATA_DIR = os.path.join(PROJECT_ROOT, "DATA")
# 要处理的、经过极性对齐和得分归一化的数据源文件
RAW_JSON_LIST = [
    os.path.join(DATA_DIR, "raw_sources", "data", "1AutoSklearn_Processed.json"),
    os.path.join(DATA_DIR, "raw_sources", "data", "1ExploringOne_Processed.json"),
    os.path.join(DATA_DIR, "raw_sources", "data", "1PMLB_Processed.json"),
    os.path.join(DATA_DIR, "raw_sources", "data", "1hpobench_Processed.json"),
    os.path.join(DATA_DIR, "raw_sources", "data", "1TabRepo_Processed.json"),
    os.path.join(DATA_DIR, "raw_sources", "data", "1WHY_Processed.json")
]

# 归一化元特征缓存文件路径 (从 Config 读取，config_loader 已解析为绝对路径)
CACHE_FILE = cfg["paths"]["meta_norm_cache"]

# 定义关键字到 (Source_Name, ID_Prefix) 的映射规则
# 键名必须为全小写，确保与 filename 匹配
source_mapping = {
    "autosklearn": ("AutoSklearn", "askl_"),
    "exploringone": ("ExploringOneMillion", "e1m_"),
    "pmlb": ("PMLB", "pmlb_"),
    "hpobench": ("HPOBench", "hpob_"),
    "tabrepo": ("TabRepo", "tabr_"),
    "why": ("WhyBenchmark", "why_")
}

# --------------------------------------------------------------------------------
# 2. 缓存管理模块
# --------------------------------------------------------------------------------
def load_cache():
    """
    加载由 2.6.FeatureJsonNormalize.py 归一化后的元特征缓存文件。
    """
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            return {}
    return {}


def get_feature_keys(config):
    """
    根据配置决定 KB 中使用的特征维度。

    读取 Config 中的 feature_selection.enabled 和 kept_features 列表。
    若 enabled，返回 52 维保留特征子集；否则返回 None（使用全部 211 维）。
    """
    fs_cfg = config.get("feature_selection", {})
    if fs_cfg.get("enabled", True):
        kept = config.get("kept_features", [])
        if kept:
            print(f"  [*] 启用特征精简: {len(kept)} 维保留特征子集")
        else:
            print("  [!] feature_selection.enabled=true 但 kept_features 为空，回退到全量特征")
            kept = None
        return kept
    else:
        print("  [*] 使用全量特征 (211 维，不做特征精简)")
        return None


def get_meta_features(dataset_name, cache, kept_features=None):
    """
    从缓存中获取元特征。

    如果 kept_features 不为 None，则筛选为对应维度的子集；
    否则返回全量特征（归一化后的 211 维）。
    如果数据集不存在或错误则返回 None。
    """
    ds_name_clean = str(dataset_name).replace('.csv', '')
    if ds_name_clean not in cache:
        return None

    raw_mf = cache[ds_name_clean]
    if not raw_mf or "error" in raw_mf:
        return None

    if kept_features is not None:
        filtered = {}
        for feat in kept_features:
            if feat in raw_mf:
                filtered[feat] = raw_mf[feat]
        if len(filtered) != len(kept_features):
            print(f"  [!] 警告: 数据集 {ds_name_clean} 缺少 "
                  f"{len(kept_features) - len(filtered)} 个保留特征，已用 0.0 填充。")
            for feat in kept_features:
                if feat not in filtered:
                    filtered[feat] = 0.0
        return filtered
    else:
        # 全量特征：排除 task_type 等非数值字段
        return {k: v for k, v in raw_mf.items() if k != "task_type"}


# --------------------------------------------------------------------------------
# 4. 主控流水线模块
# --------------------------------------------------------------------------------
def main():
    """
    主控程序：贯穿"读取解析 -> 特征匹配/提取 -> 组装标准 Schema -> 写入 L2 知识库"的完整流水线。

    工作流：
    1. 遍历 RAW_JSON_LIST 中的各个已处理数据源文件。
    2. 初始化本地 SQLite 知识库存储和元特征缓存。
    3. 逐条处理运行记录，根据其 dataset_id 提取或加载元特征。
    4. 将数据集元信息、算法超参数配置、性能得分合并为标准 JSON Schema。
    5. 生成带有来源标识的唯一 ID 并持久化到 SQLite 知识库中。
    """
    print("=== 开始执行 CASH 知识库入库流水线 ===")

    # 1. 实例化 L2 极速提取层 (基于 SQLite 的 KV 存储，用于后续快速检索)
    kb_storage = KnowledgeBaseStorage()

    # 2. 加载由 2.6.FeatureJsonNormalize.py 归一化后的元特征缓存
    cache = load_cache()
    if not cache:
        print("  [!] 警告: 未加载到任何元特征缓存，请确认是否已运行 2.5.Extract_Data_FE.py → 2.6.FeatureJsonNormalize.py")

    # 3. 根据配置决定特征维度 (精简 52 维 or 全量 211 维)
    kept_features = get_feature_keys(cfg)


    total_success_count = 0
    total_skip_already_in_db = 0
    total_skip_no_dataset_id = 0
    total_skip_feature_error = 0

    # 4. 遍历所有定义好的数据源文件
    for raw_json_path in RAW_JSON_LIST:
        print(f"\n---> 开始处理数据源: {os.path.basename(raw_json_path)}")

        if not os.path.exists(raw_json_path):
            print(f"  [!] 错误: 找不到输入文件 {raw_json_path}，跳过该文件。")
            continue

        # 使用更健壮的映射字典来动态推断数据来源名称和 ID 前缀
        filename = os.path.basename(raw_json_path).lower()

        # 默认值
        source_name = "UnknownSource"
        id_prefix = "unk_"

        # 遍历字典进行前缀匹配，命中则赋予对应的值
        for key, (name, prefix) in source_mapping.items():
            if key in filename:
                source_name = name
                id_prefix = prefix
                break

        # 加载带有评分的运行记录数据
        with open(raw_json_path, 'r', encoding='utf-8') as f:
            records = json.load(f)
        print(f"  [*] 共加载 {len(records)} 条带评分记录。来源标识: {source_name}")

        file_success_count = 0
        file_skip_already_in_db = 0
        file_skip_no_dataset_id = 0
        file_skip_feature_error = 0

        # 5. 开始遍历并处理该文件中的每一条配置记录
        for i, record in enumerate(records):
            # 兼容不同的 key 名称：有些源叫 dataset_name，有些叫 dataset_id
            dataset_name = record.get('dataset_name') or record.get('dataset_id')
            if not dataset_name:
                file_skip_no_dataset_id += 1
                continue

            # --- 核心修改：生成基于数据内容的确定性 MD5 唯一 ID，防止重复入库 ---
            # 我们将 [数据集名称 + 算法名称 + 超参数配置的字符串形式 + 数据来源] 组合起来生成唯一指纹
            algo_name = record.get("algorithm", "Unknown")
            hyper_params_str = json.dumps(record.get("configuration", {}), sort_keys=True)
            unique_string = f"{source_name}_{dataset_name}_{algo_name}_{hyper_params_str}"

            md5_hash = hashlib.md5(unique_string.encode('utf-8')).hexdigest()
            # 最终的 record_id 将是： 前缀_MD5前16位 (例如 why_1a2b3c4d5e6f7g8h)
            record_id = f"{id_prefix}{md5_hash[:16]}"

            # 在写入数据库前，先检查该 ID 是否已经存在
            if kb_storage.get(record_id) is not None:
                # 如果已经存在，说明这条记录已经被处理过，直接跳过
                file_skip_already_in_db += 1
                continue
            # -------------------------------------------------------------------------

            # 步骤 A: 获取数据集对应的元特征 (根据 feature_selection 决定维度)
            mf = get_meta_features(dataset_name, cache, kept_features)

            # 如果特征字典为空，或者包含 error 键，说明该数据集未成功提取特征，放弃该记录
            if not mf or "error" in mf:
                file_skip_feature_error += 1
                continue

            # 步骤 B: 组装 Knowledge Document
            document = {
                "Knowledge_ID": record_id,
                "Dataset_Meta_Info": {
                    "Name": dataset_name,
                    "Meta_Features": {
                        "Explicit": mf  # 嵌入刚才提取到的特征
                    }
                },
                "Algorithm_Configuration": {
                    "Algorithm": record.get("algorithm", "Unknown"),
                    "Hyperparameters": record.get("configuration", {})
                },
                "Performance_Outcomes": {
                    "Original_Metric": record.get("metric"),
                    "Original_Score": record.get("performance_score"),
                    "Normalized_Score": record.get("NormalizedPerformanceScore"),
                    "Rank_Score": record.get("RankScore")
                },
                "Source": source_name
            }

            # 步骤 C: 写入知识库 (SQLite)
            kb_storage.put(record_id, document)
            file_success_count += 1

            # 定期打印进度 (每 1000 条打印一次，避免输出过多)
            if file_success_count % 1000 == 0:
                print(f"      已成功入库 {file_success_count} 条记录...")

        print(f"  [+] 文件 {os.path.basename(raw_json_path)} 处理完成! 成功: {file_success_count}, 数据库已存跳过: {file_skip_already_in_db}, 缺ID跳过: {file_skip_no_dataset_id}, 特征错误跳过: {file_skip_feature_error}")
        total_success_count += file_success_count
        total_skip_already_in_db += file_skip_already_in_db
        total_skip_no_dataset_id += file_skip_no_dataset_id
        total_skip_feature_error += file_skip_feature_error

    # 6. 资源清理与关闭数据库连接
    kb_storage.close()

    print(f"\n=== 全部入库流水线执行完成！===")
    print(f"总计成功入库: {total_success_count} 条")
    print(f"总计跳过(数据库已存在): {total_skip_already_in_db} 条")
    print(f"总计跳过(由于特征提取失败或缺失): {total_skip_feature_error} 条")
    print(f"总计跳过(缺失 dataset_id): {total_skip_no_dataset_id} 条")

if __name__ == "__main__":
    main()
