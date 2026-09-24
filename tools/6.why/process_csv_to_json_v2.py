import pandas as pd
import json
import os
import math
import numpy as np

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
        # Load necessary columns to save memory, but we need config columns too.
        # It's safer to load all and then filter.
        df = pd.read_csv(input_path, low_memory=False)
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return

    print(f"Initial shape: {df.shape}")
    
    # Identify hyperparameter columns (start with 'model__')
    model_cols = [c for c in df.columns if c.startswith('model__')]
    print(f"Found {len(model_cols)} hyperparameter columns.")

    # Grouping
    # We need to determine metric per dataset.
    # Assumption: A dataset has only one task type (regression or classification).
    
    # Check if 'data__regression' column exists
    if 'data__regression' not in df.columns:
        print("Error: 'data__regression' column missing.")
        return

    # Create dataset to metric mapping using max() to handle NaNs/mixed
    # 1.0 = regression (r2), 0.0 = classification (accuracy)
    dataset_regression_status = df.groupby('data__keyword')['data__regression'].max().to_dict()
    
    dataset_metric_map = {}
    for dataset_id, status in dataset_regression_status.items():
        if status == 1.0:
            dataset_metric_map[dataset_id] = "r2"
        else:
            # 0.0 or NaN -> accuracy
            dataset_metric_map[dataset_id] = "accuracy"
            
    print(f"Mapped metrics for {len(dataset_metric_map)} datasets.")
    # Verify Ailerons
    if 'Ailerons' in dataset_metric_map:
        print(f"Ailerons metric: {dataset_metric_map['Ailerons']}")

    # Group by dataset, algo, config
    grouped = df.groupby(['data__keyword', 'model_name'])
    
    final_data = []
    
    for (dataset_id, algo), group in grouped:
        config_groups = {}
        
        # Get metric for this dataset
        metric = dataset_metric_map.get(dataset_id, "unknown")
        
        for _, row in group.iterrows():
            # Extract config
            current_config = {}
            for col in model_cols:
                val = row[col]
                if pd.notna(val):
                    key = col.replace('model__', '')
                    # Clean value for JSON compliance
                    if isinstance(val, float):
                        if math.isinf(val) or math.isnan(val):
                            continue 
                    current_config[key] = val
            
            # Create hashable key
            config_key = tuple(sorted((k, str(v)) for k, v in current_config.items()))
            
            if config_key not in config_groups:
                config_groups[config_key] = {
                    'config': current_config,
                    'scores': []
                }
            
            # Collect score
            score = row['mean_test_score']
            if pd.notna(score):
                config_groups[config_key]['scores'].append(score)
        
        # Aggregate
        for key, data in config_groups.items():
            scores = data['scores']
            if not scores:
                continue
            
            # Filter out Inf/-Inf from scores before averaging
            valid_scores = [s for s in scores if not (math.isinf(s) or math.isnan(s))]
            
            if not valid_scores:
                mean_score = None
            else:
                mean_score = sum(valid_scores) / len(valid_scores)
            
            if mean_score is None:
                continue

            record = {
                "dataset_id": dataset_id,
                "algorithm": algo,
                "metric": metric,
                "task_type": infer_task_type(metric),
                "configuration": data['config'],
                "performance_score": mean_score
            }
            final_data.append(record)

    print(f"Extracted {len(final_data)} unique records.")
    
    # Save to JSON with standard compliance
    print(f"Saving to {output_path}...")
    with open(output_path, 'w') as f:
        try:
            json.dump(final_data, f, indent=4, allow_nan=False)
        except ValueError as e:
            print(f"JSON Dump Error: {e}. Trying with NaN replacement...")
            # Fallback: replace remaining NaNs with null
            cleaned_data = json.loads(json.dumps(final_data, allow_nan=True).replace('NaN', 'null').replace('Infinity', 'null').replace('-Infinity', 'null'))
            with open(output_path, 'w') as f2:
                json.dump(cleaned_data, f2, indent=4)
    
    print("Done.")

if __name__ == "__main__":
    process_benchmark_data()
