import pandas as pd
import os
import json
import numpy as np

HOME_DIR = os.path.expanduser("~")
BASE_DIR = os.path.join(HOME_DIR, r"acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/1.AutoSklearn")

INPUT_PATH = os.path.join(BASE_DIR, "data/AutoSklearnFull.csv")
OUTPUT_PATH = os.path.join(BASE_DIR, "data/AutoSklearnNoFeatureProcessing.json")

def simplify_config_key(key):
    """
    简化配置键名：
    1. 移除 'feature_type:', 'numerical_transformer:', 'categorical_transformer:' 等前缀
    2. 移除 ':__choice__' 和 ':strategy' 等后缀
    3. 将 ':' 替换为 '_'
    """
    # 移除常见前缀
    prefixes_to_remove = [
        "feature_type:numerical_transformer:",
        "feature_type:categorical_transformer:",
        "data_preprocessor:"
    ]
    for prefix in prefixes_to_remove:
        key = key.replace(prefix, "")
        
    # 移除常见后缀
    suffixes_to_remove = [
        ":__choice__",
        ":strategy"
    ]
    for suffix in suffixes_to_remove:
        if key.endswith(suffix):
            key = key[:-len(suffix)]
            
    # 替换分隔符
    key = key.replace(":", "_")
    
    return key

def infer_task_type(metric: str) -> str:
    """根据 metric 推断任务类型（classification / regression）。

    在 AutoML / scikit-learn 生态中，每个 metric 有明确的归属，
    不存在同时用于分类和回归的指标。
    """
    if not isinstance(metric, str) or not metric.strip():
        return "unknown"

    m = metric.strip().lower()

    # 分类指标
    cls_metrics = {
        "accuracy",
        "balanced_accuracy", "balanced",
        "f1", "f1_macro", "f1_micro", "f1_weighted",
        "precision", "precision_macro", "precision_micro", "precision_weighted",
        "recall", "recall_macro", "recall_micro", "recall_weighted",
        "roc_auc", "roc",
        "auc",
        "average_precision", "average",
        "log_loss", "log",
        "matthews_correlation_coefficient",
        "cohen_kappa",
    }

    # 回归指标
    reg_metrics = {
        "r2", "r2_score",
        "mean_absolute_error", "mean_squared_error",
        "root_mean_squared_error", "root",
        "mean_squared_log_error",
        "median_absolute_error", "median",
        "mean",
    }

    if m in cls_metrics:
        return "classification"
    elif m in reg_metrics:
        return "regression"
    else:
        return "unknown"


def build_dataset_id_map(data_dir):
    """
    扫描数据目录中已下载的 CSV 文件名，构建数据集名称 → Name_ID 的映射。

    文件名格式为 {Name}_{ID}.csv（例如 pc1_1068.csv、Run_or_walk_information_40922.csv）。
    使用不区分大小写匹配，支持含有下划线的数据集名称（通过 rfind('_') 定位最后的 ID 分隔符）。

    Returns
    -------
    dict: {lowercase_name: Name_ID_string, ...}
    """
    name_to_id = {}
    for fname in os.listdir(data_dir):
        if fname == "AutoSklearnFull.csv" or not fname.endswith(".csv"):
            continue
        stem = fname[:-4]  # 去掉 .csv
        last_underscore = stem.rfind("_")
        if last_underscore == -1:
            continue
        name_part = stem[:last_underscore]
        id_part = stem[last_underscore + 1:]
        if not id_part.isdigit():
            continue
        name_to_id[name_part.lower()] = f"{name_part}_{id_part}"
    return name_to_id


def filter_data():
    if not os.path.exists(INPUT_PATH):
        print(f"Input file not found: {INPUT_PATH}")
        print("Please run extract_cash_data.py first to generate the full library.")
        return

    print("Loading data...")
    # low_memory=False avoids mixed type warnings
    df = pd.read_csv(INPUT_PATH, low_memory=False)
    print(f"Total records: {len(df)}")

    # Check for feature preprocessor choice
    if 'feature_preprocessor:__choice__' in df.columns:
        print("\nFeature Preprocessor Choices Stats:")
        print(df['feature_preprocessor:__choice__'].value_counts().head())

        # Filter: Keep only 'no_preprocessing' records
        clean_df = df[df['feature_preprocessor:__choice__'] == 'no_preprocessing'].copy()
        print(f"\nFound {len(clean_df)} records with 'no_preprocessing'.")

        if clean_df.empty:
            print("No matching records found.")
            return

        # --- [FIX Bug 1] 从已下载的 CSV 文件名构建 dataset_id 映射 ---
        data_dir = os.path.dirname(INPUT_PATH)
        dataset_id_map = build_dataset_id_map(data_dir)
        print(f"Built dataset ID mapping for {len(dataset_id_map)} datasets from CSV filenames.")

        # Convert to target JSON list format
        json_list = []

        print("Converting format...")
        for index, row in clean_df.iterrows():
            algo_name = row.get('classifier:__choice__')
            if pd.isna(algo_name):
                continue

            # 1. Extract Configuration
            config = {}

            # (1) Extract algorithm-specific hyperparameters
            # Column format: classifier:<algo_name>:<param>
            prefix = f"classifier:{algo_name}:"
            for col in df.columns:
                if col.startswith(prefix):
                    param_name = col[len(prefix):]
                    val = row[col]
                    if pd.notna(val):
                        # Type conversion for JSON serialization
                        if isinstance(val, (np.integer, int)):
                            val = int(val)
                        elif isinstance(val, (np.floating, float)):
                            val = float(val)
                        config[param_name] = val

            # (2) Extract data preprocessing parameters (e.g., imputation, rescaling)
            # Simplification logic applied here
            for col in df.columns:
                if col.startswith("data_preprocessor:") and pd.notna(row[col]):
                    # Check if key contains 'feature_type' which implies detailed transformer settings
                    if "feature_type" in col:
                         # Apply simplification
                         simplified_key = simplify_config_key(col)

                         val = row[col]
                         if isinstance(val, (np.integer, int)):
                             val = int(val)
                         elif isinstance(val, (np.floating, float)):
                             val = float(val)
                         config[simplified_key] = val

            # 2. Extract Performance Score
            # Extract Metric Type First
            metric_type = row.get('metric')
            if pd.isna(metric_type):
                metric_type = "unknown"

            # 尝试不同的性能指标列
            # 1. accuracy (分类)
            # 2. balanced_accuracy (分类)
            # 3. log_loss (分类)
            # 4. result (通用/回归)
            # 5. 其他指标 (f1, precision, recall, roc_auc, mean_absolute_error, etc.)

            # 优先顺序：
            # 如果 metric 字段指明了指标，优先尝试该指标
            # 否则，尝试常见的指标列

            score = None

            # 尝试根据 metric 字段动态获取
            if metric_type != "unknown":
                metric_col_name = metric_type
                # 处理 metric 字段值可能的变体
                if metric_type == "average" and "average_precision" in df.columns:
                     metric_col_name = "average_precision"
                elif metric_type == "roc" and "roc_auc" in df.columns:
                     metric_col_name = "roc_auc"
                elif metric_type == "root" and "root_mean_squared_error" in df.columns:
                     metric_col_name = "root_mean_squared_error"
                elif metric_type == "mean":
                     # "mean" 可能对应多种 metric，优先尝试存在的列
                     if "mean_squared_log_error" in df.columns and pd.notna(row.get("mean_squared_log_error")):
                         metric_col_name = "mean_squared_log_error"
                     elif "mean_absolute_error" in df.columns and pd.notna(row.get("mean_absolute_error")):
                         metric_col_name = "mean_absolute_error"
                     elif "mean_squared_error" in df.columns and pd.notna(row.get("mean_squared_error")):
                         metric_col_name = "mean_squared_error"

                if metric_col_name in df.columns and pd.notna(row.get(metric_col_name)):
                    score = row.get(metric_col_name)
                    # 如果 metric_type 是简写，更新为实际列名以便后续记录
                    if metric_type in ["average", "roc", "root", "mean"]:
                         metric_type = metric_col_name

            # 如果尚未找到分数，尝试硬编码的常见列列表
            if score is None or pd.isna(score):
                potential_cols = [
                    'accuracy',
                    'balanced_accuracy',
                    'log_loss',
                    'f1',
                    'f1_macro',
                    'f1_micro',
                    'f1_weighted',
                    'precision',
                    'precision_macro',
                    'precision_micro',
                    'precision_weighted',
                    'recall',
                    'recall_macro',
                    'recall_micro',
                    'recall_weighted',
                    'roc_auc',
                    'average_precision',
                    'mean_absolute_error',
                    'mean_squared_error',
                    'median_absolute_error',
                    'r2',
                    'root_mean_squared_error',
                    'mean_squared_log_error',
                    'result'
                ]

                for col in potential_cols:
                    if col in df.columns:
                        val = row.get(col)
                        if pd.notna(val):
                            score = val
                            # 如果 metric 还是 unknown，尝试根据找到的列更新 metric
                            if metric_type == "unknown":
                                metric_type = col
                            break

            try:
                score = float(score)
            except (ValueError, TypeError):
                # 如果遇到 '?' 或其他非数字字符，视为无效
                continue

            # --- [FIX Bug 1] 使用 CSV 文件名映射替换裸 dataset_id ---
            raw_instance_id = str(row.get('instance_id', ''))
            mapped_id = dataset_id_map.get(raw_instance_id.lower(), raw_instance_id)

            # 3. Build Record (English Keys)
            record = {
                "algorithm": algo_name,
                "configuration": config,
                "performance_score": score,
                "metric": metric_type,
                "task_type": infer_task_type(metric_type),
                "dataset_id": mapped_id
            }
            json_list.append(record)

        # --- [FIX Bug 2] 去重：按 (dataset_id, algorithm, configuration) 分组，评分取均值 ---
        total_before_dedup = len(json_list)
        dedup_groups = {}
        for r in json_list:
            cfg_str = json.dumps(r["configuration"], sort_keys=True)
            key = (r["dataset_id"], r["algorithm"], cfg_str)
            if key not in dedup_groups:
                r["_score_list"] = [r["performance_score"]]
                dedup_groups[key] = r
            else:
                dedup_groups[key]["_score_list"].append(r["performance_score"])

        json_list = []
        for r in dedup_groups.values():
            scores = r.pop("_score_list")
            r["performance_score"] = sum(scores) / len(scores)
            json_list.append(r)
        print(f"Deduplicated: {total_before_dedup} -> {len(json_list)} records "
              f"(removed {total_before_dedup - len(json_list)} duplicates, "
              f"scores aggregated by mean across CV folds/repeated evaluations).")
        # ------------------------------------------------------------------

        # Save to JSON
        print(f"Saving {len(json_list)} records to JSON...")
        with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
            json.dump(json_list, f, ensure_ascii=False, indent=2)

        print(f"Successfully saved to: {OUTPUT_PATH}")

        # Show sample
        if json_list:
            print("\nSample Record:")
            print(json.dumps(json_list[0], ensure_ascii=False, indent=2))

    else:
        print("Column 'feature_preprocessor:__choice__' not found!")

if __name__ == "__main__":
    filter_data()
