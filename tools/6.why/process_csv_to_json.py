import pandas as pd
import json
import os
import ast

def infer_task_type(metric: str) -> str:
    """根据 metric 推断任务类型"""
    if not isinstance(metric, str) or not metric.strip():
        return "unknown"
    m = metric.strip().lower()
    cls_metrics = {
        "accuracy", "balanced_accuracy", "f1", "f1_macro",
        "precision", "recall", "roc_auc", "auc", "average_precision",
        "log_loss", "matthews_correlation_coefficient",
    }
    reg_metrics = {
        "r2", "r2_score", "mean_absolute_error", "mean_squared_error",
        "root_mean_squared_error", "neg_rmse",
        "mean_squared_log_error", "median_absolute_error",
    }
    if m in cls_metrics:
        return "classification"
    elif m in reg_metrics:
        return "regression"
    else:
        return "unknown"


def process_benchmark_data():
    input_path = os.path.join(os.path.expanduser("~"), r"acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/参考、阅读论文/why do/tabular-benchmark/analyses/results/benchmark_total.csv")
    output_dir = os.path.join(os.path.expanduser("~"), r"acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/6.why/data")
    output_path = os.path.join(output_dir, 'why_benchmark_data.json')
    
    print(f"Loading data from {input_path}...")
    try:
        df = pd.read_csv(input_path, low_memory=False)
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return

    print(f"Initial shape: {df.shape}")
    
    # Ensure relevant columns exist
    required_cols = ['data__keyword', 'model_name', 'mean_test_score']
    if not all(col in df.columns for col in required_cols):
        print(f"Missing required columns. Available: {df.columns}")
        return

    # Identify hyperparameter columns
    model_cols = [c for c in df.columns if c.startswith('model__')]
    print(f"Found {len(model_cols)} hyperparameter columns.")

    # List to store processed records
    processed_records = []

    # Grouping key columns
    group_cols = ['data__keyword', 'model_name']
    
    # We need to handle the configuration grouping carefully.
    # Since we can't easily group by a dictionary in pandas, we'll create a tuple of sorted items.
    
    print("Processing configurations and grouping...")
    
    # Helper to extract clean config
    def get_clean_config(row):
        config = {}
        for col in model_cols:
            val = row[col]
            # Check for NaN/None
            if pd.notna(val):
                # Try to convert string representations of lists/dicts if necessary, 
                # but usually simple values are enough. 
                # Some CSVs save lists as strings.
                config[col] = val
        return config

    # To vectorize or speed this up, we can drop NaNs per row, but doing it iteratively might be slow for huge data.
    # However, for 20-50k rows it's fine. 
    # Let's optimize:
    # 1. Melt? No.
    # 2. Convert all model columns to string to handle mixed types, fillna with special token.
    
    # Better approach for robustness:
    # Iterate over groups of (dataset, model) which is faster than row by row if many repeats.
    
    grouped = df.groupby(['data__keyword', 'model_name'])
    
    final_data = []
    
    for (dataset_id, algo), group in grouped:
        # For each group, we further need to group by configuration
        # We'll build a dict key -> list of scores
        config_groups = {}
        
        for _, row in group.iterrows():
            # Extract config
            # We strip 'model__' prefix for cleaner JSON if desired? 
            # The user's example showed 'learning_rate', not 'model__learning_rate'.
            # Let's strip 'model__' prefix to match the "clean" requirement usually implied.
            
            current_config = {}
            for col in model_cols:
                if pd.notna(row[col]):
                    key = col.replace('model__', '')
                    current_config[key] = row[col]
            
            # Create a hashable representation (tuple of sorted items)
            # We need to be careful about types (int vs float vs str). 
            # In CSV, 1 might be 1.0. 
            # For this task, we assume the CSV is consistent enough.
            config_key = tuple(sorted((k, str(v)) for k, v in current_config.items()))
            
            if config_key not in config_groups:
                config_groups[config_key] = {
                    'config': current_config,
                    'scores': []
                }
            
            # Collect score
            if pd.notna(row['mean_test_score']):
                config_groups[config_key]['scores'].append(row['mean_test_score'])
        
        # Now aggregate
        for key, data in config_groups.items():
            scores = data['scores']
            if not scores:
                continue
                
            mean_score = sum(scores) / len(scores)
            
            # 根据数据集名称推断指标: 回归数据集用 r2，否则 accuracy
            metric = "r2" if "regression" in str(dataset_id).lower() else "accuracy"
            record = {
                "dataset_id": dataset_id,
                "algorithm": algo,
                "configuration": data['config'],
                "performance_score": mean_score,
                "metric": metric,
                "task_type": infer_task_type(metric),
            }
            final_data.append(record)

    print(f"Extracted {len(final_data)} unique records.")
    
    # Save to JSON
    print(f"Saving to {output_path}...")
    with open(output_path, 'w') as f:
        json.dump(final_data, f, indent=4)
    
    print("Done.")

if __name__ == "__main__":
    process_benchmark_data()
