
import pandas as pd
import os
import json
import numpy as np

# --- Configuration ---
HOME_DIR = os.path.expanduser("~")
TABREPO_ROOT = os.path.join(HOME_DIR, r"acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/参考、阅读论文/TabRepo")
OUTPUT_DIR = os.path.join(HOME_DIR, r"acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/5.TabRepo")
OUTPUT_DATA_DIR = os.path.join(OUTPUT_DIR, "data")
OUTPUT_FILE = os.path.join(OUTPUT_DATA_DIR, "TabRepo_Records.json")

CONFIGS_PARQUET = os.path.join(TABREPO_ROOT, "my_analysis/configs.parquet")
CONFIG_DEFINITIONS_DIR = os.path.join(TABREPO_ROOT, "tabarena/data/configs")
TASK_METADATA_FILE = os.path.join(TABREPO_ROOT, "my_analysis/task_metadata.csv")

def load_config_definitions():
    """Loads all algorithm configuration definitions from JSON files."""
    print(f"Loading configuration definitions from {CONFIG_DEFINITIONS_DIR}...")
    all_configs = {}
    config_files = [f for f in os.listdir(CONFIG_DEFINITIONS_DIR) if f.endswith(".json")]
    
    for cf in config_files:
        path = os.path.join(CONFIG_DEFINITIONS_DIR, cf)
        try:
            with open(path, 'r') as f:
                cdata = json.load(f)
                all_configs.update(cdata)
        except Exception as e:
            print(f"Warning: Failed to load {cf}: {e}")
            
    print(f"Loaded {len(all_configs)} configuration definitions.")
    return all_configs

def get_hyperparameters(framework_name, all_configs):
    """
    Retrieves hyperparameters for a given framework name.
    Handles suffixes like '_BAG_L1' added during evaluation.
    """
    # Try exact match
    if framework_name in all_configs:
        return all_configs[framework_name]
    
    # Try stripping common suffixes
    # TabRepo/AutoGluon adds suffixes like _BAG_L1, _BAG_L2, etc.
    # We strip from the right until we find a match or run out
    parts = framework_name.split('_')
    for i in range(len(parts)-1, 0, -1):
        candidate = "_".join(parts[:i])
        if candidate in all_configs:
            return all_configs[candidate]
            
    return None

def infer_task_type(metric: str) -> str:
    """根据 metric 推断任务类型"""
    if not isinstance(metric, str) or not metric.strip():
        return "unknown"
    m = metric.strip().lower()
    cls_metrics = {
        "accuracy", "balanced_accuracy", "bal_accuracy",
        "f1", "f1_macro", "f1_micro", "f1_weighted",
        "macrof1", "precision", "recall",
        "roc_auc", "auc", "average_precision",
        "log_loss", "neg_log_loss",
        "matthews_correlation_coefficient", "cohen_kappa",
    }
    reg_metrics = {
        "r2", "r2_score", "mean_absolute_error", "mean_squared_error",
        "root_mean_squared_error", "neg_rmse", "rmse",
        "mean_squared_log_error", "median_absolute_error",
    }
    if m in cls_metrics:
        return "classification"
    elif m in reg_metrics:
        return "regression"
    else:
        return "unknown"


def transform_metric(metric_name, error_val):
    """
    Transforms metric error (lower is better) to performance score (higher is better).
    Also renames the metric if necessary to indicate the change.
    
    Returns: (new_metric_name, performance_score)
    """
    # Standard metrics in TabRepo: roc_auc, log_loss, rmse, accuracy, balanced_accuracy
    # metric_error is always "lower is better" (0 is best, usually)
    
    if metric_name == "roc_auc":
        # AUC: 0 to 1, higher is better. Error = 1 - AUC.
        # Score = 1 - error
        return "roc_auc", 1.0 - error_val
        
    elif metric_name == "log_loss":
        # Log Loss: 0 to infinity, lower is better. Error = log_loss.
        # Score = -log_loss (negative log loss, higher is better)
        return "neg_log_loss", -error_val
        
    elif metric_name == "rmse":
        # RMSE: 0 to infinity, lower is better. Error = RMSE.
        # Score = -RMSE (negative RMSE, higher is better)
        return "neg_rmse", -error_val
        
    elif metric_name == "accuracy":
        # Accuracy: 0 to 1, higher is better. Error = 1 - Accuracy.
        # Score = 1 - error
        return "accuracy", 1.0 - error_val
        
    elif metric_name == "balanced_accuracy":
        # Balanced Accuracy: 0 to 1, higher is better. Error = 1 - BalAcc.
        # Score = 1 - error
        return "balanced_accuracy", 1.0 - error_val
        
    else:
        # Fallback for unknown metrics: assume error is "bad", so return -error
        # and prefix with 'neg_'
        return f"neg_{metric_name}", -error_val

def main():
    if not os.path.exists(CONFIGS_PARQUET):
        print(f"Error: {CONFIGS_PARQUET} does not exist. Please run the download steps in TabRepo analysis first.")
        return

    # 1. Load Data
    print(f"Loading performance data from {CONFIGS_PARQUET}...")
    df = pd.read_parquet(CONFIGS_PARQUET)
    print(f"Loaded {len(df)} raw records (before cleaning/aggregation).")
    print(f"Total unique datasets in raw data: {df['dataset'].nunique()}")
    
    # 2. Load Config Definitions
    config_defs = load_config_definitions()
    
    # 3. Aggregate Data (Handle Folds)
    # Group by dataset and framework to handle multiple folds
    print("Aggregating data across folds (taking mean of metric_error and time_train_s)...")
    
    # We group by ['dataset', 'framework', 'metric'] to ensure we don't mix metrics (though each dataset usually has 1 metric)
    # We also keep 'problem_type' if available
    group_cols = ['dataset', 'framework', 'metric']
    if 'problem_type' in df.columns:
        group_cols.append('problem_type')
        
    agg_funcs = {
        'metric_error': 'mean',
        'time_train_s': 'mean'
    }
    
    df_agg = df.groupby(group_cols).agg(agg_funcs).reset_index()
    print(f"Aggregated into {len(df_agg)} unique (dataset, framework) pairs.")
    
    # Load metadata to map dataset name to ID
    print(f"Loading metadata from {TASK_METADATA_FILE}...")
    dataset_to_id = {}
    if os.path.exists(TASK_METADATA_FILE):
        meta_df = pd.read_csv(TASK_METADATA_FILE)
        for _, row in meta_df.iterrows():
            orig_name = str(row['name'])
            did = str(row['did'])
            dataset_to_id[orig_name] = did
            # 建立别名映射，例如 numerai28.6 -> numerai28_6
            norm_name = orig_name.replace('.', '_')
            dataset_to_id[norm_name] = did
            
            # 重要：TabRepo 的 configs.parquet 中存的名字是 numerai28.6 还是 numerai28_6？
            # 实际上 TabRepo 中可能存的是 numerai28_6。如果是这样，上面的映射会让 
            # numerai28_6 指向 23517，这没问题。
            # 但是在生成 dataset 时，我们需要拿到"官方最原始带点号的名字"。
            # 我们再建立一个反向映射或保留原始官方名字的字典
    else:
        print(f"Warning: {TASK_METADATA_FILE} not found. Will use original dataset names.")

    # 构建一个从 configs.parquet 中的名字 -> 官方带点号的名字的映射
    parquet_to_official = {}
    if os.path.exists(TASK_METADATA_FILE):
        for _, row in meta_df.iterrows():
            official = str(row['name'])
            parquet_to_official[official] = official
            parquet_to_official[official.replace('.', '_')] = official

    # 4. Construct JSON Records
    print("Constructing JSON records...")
    records = []
    
    # Pre-calculate to avoid repeated lookups if possible, but simple loop is fine for ~300k records
    # To speed up, we can cache the hyperparameter lookups
    framework_to_config_cache = {}
    
    count = 0
    total = len(df_agg)
    
    for _, row in df_agg.iterrows():
        dataset_orig = str(row['dataset'])
        
        # 尝试精确匹配或别名匹配
        did = dataset_to_id.get(dataset_orig)
        if not did:
            # 尝试通过替换下划线为点号再次匹配 (防万一)
            did = dataset_to_id.get(dataset_orig.replace('_', '.'))
            
        if did:
            # 必须使用官方原始带点号的名字！
            official_name = parquet_to_official.get(dataset_orig, dataset_orig)
            # 直接保留原始 name，拼接 ID，不替换点号或连字符
            dataset = f"{official_name}_{did}"
        else:
            print(f"Warning: Could not find DID for {dataset_orig}")
            dataset = dataset_orig
            
        framework = row['framework']
        metric_error = row['metric_error']
        time_train = row['time_train_s']
        metric_name_orig = row['metric']
        
        # Get hyperparameters
        if framework not in framework_to_config_cache:
            framework_to_config_cache[framework] = get_hyperparameters(framework, config_defs)
            
        config_info = framework_to_config_cache[framework]
        
        # If we can't find config info, we might skip or record as unknown
        # For now, we record with empty config if not found (though TabRepo should have them)
        if config_info:
            # The 'hyperparameters' key inside the config definition holds the actual params
            hyperparameters = config_info.get('hyperparameters', {})
            # Also get algorithm/model_type (e.g. RandomForest, CatBoost)
            # The 'model_type' key or 'name_prefix' gives a hint
            # 'model_type': 'RF', 'XT', etc.
            # We can use 'model_type' as the short algorithm name, or 'name_prefix'
            # Let's use 'name_prefix' if available as it is more descriptive (e.g. "RandomForest"), else 'model_type'
            algorithm = config_info.get('name_prefix', config_info.get('model_type', 'Unknown'))
        else:
            hyperparameters = {}
            # Try to guess algorithm from framework string
            algorithm = framework.split('_')[0]
            
        # Transform metric
        new_metric_name, performance_score = transform_metric(metric_name_orig, metric_error)
        
        record = {
            "dataset_id": dataset,
            "algorithm": algorithm,
            "configuration": hyperparameters,
            "performance_score": performance_score,
            "metric": new_metric_name,
            "task_type": infer_task_type(new_metric_name),
            # "training_time": time_train,
            # "framework_name": framework  # Keep original framework name for reference
        }
        
        records.append(record)
        
        count += 1
        if count % 50000 == 0:
            print(f"Processed {count}/{total} records...")

    # 5. Save to JSON
    print(f"Saving {len(records)} records to {OUTPUT_FILE}...")
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(records, f, indent=2)
        
    print("Done!")

if __name__ == "__main__":
    main()
