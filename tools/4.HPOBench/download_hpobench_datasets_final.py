import openml
import os
import json
import pandas as pd
import sys

# 配置路径
OUTPUT_DIR = r"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/4.HPOBench/data"
CACHE_DIR = os.path.join(os.path.dirname(OUTPUT_DIR), "openml_cache")

# 确保输出目录存在
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# 配置OpenML缓存
openml.config.set_root_cache_directory(CACHE_DIR)

# HPOBench Task ID 列表
HPO_BENCH_TASK_IDS = [
    3, 12, 31, 53, 3917, 7592, 9952, 9977, 9981, 10101, 
    14965, 146195, 146212, 146606, 146818, 146821, 146822, 
    167119, 167120, 168329, 168330, 168331, 168335, 168868, 
    168908, 168909, 168910, 168911, 168912
]

# 用于存储 Task ID 到 Dataset Name 的映射
newDatasetsName = {}

def get_dataset_id_from_task(task_id):
    """
    尝试从 OpenML Task ID 获取 Dataset ID。
    如果失败，则假设 task_id 本身就是 dataset_id (兼容旧逻辑)。
    """
    try:
        task = openml.tasks.get_task(task_id, download_data=False)
        return task.dataset_id
    except Exception:
        print(f"Warning: Could not fetch task {task_id}, treating as dataset_id directly.")
        return task_id

def download_and_save_dataset(task_id):
    """根据 Task ID 获取 Dataset ID，从 OpenML 下载数据集并保存为 CSV"""
    
    print(f"Processing HPOBench Task ID: {task_id}...")
    
    # 1. 获取真实的 Dataset ID
    dataset_id = get_dataset_id_from_task(task_id)
    print(f"  -> Mapped to OpenML Dataset ID: {dataset_id}")

    try:
        # 2. 获取数据集信息
        dataset = openml.datasets.get_dataset(dataset_id, download_data=True)
        dataset_name = dataset.name
        
        # 记录映射关系: Task ID -> Dataset Name
        # 用户要求的格式是类似 {'dataset_ID': 'Name'}，这里我们用 task_id 作为键更符合 HPOBench 上下文
        # 但为了保持和 download_datasets.py 一致，我们记录 dataset_ID -> Name 或者 task_ID -> Name
        # 根据用户之前的输出示例，看起来是 dataset_id -> name。
        # 这里我们记录 task_id 对应的 dataset_name，键名保持 task_id
        newDatasetsName[f"{task_id}"] = dataset_name
        
        # 3. 获取数据 (DataFrame格式)
        X, y, categorical_indicator, attribute_names = dataset.get_data(
            target=dataset.default_target_attribute,
            dataset_format='dataframe'
        )
        
        # 4. 构建输出文件路径
        # 修改为 Name_ID 格式
        output_file = os.path.join(OUTPUT_DIR, f"{dataset_name}_{dataset_id}.csv")
        
        if os.path.exists(output_file):
            print(f"  -> Dataset '{dataset_name}' already exists at {output_file}. Skipping download.")
            return

        # 5. 合并特征和标签
        df = X.copy()
        if y is not None:
            # 确保标签列名不冲突
            target_name = dataset.default_target_attribute
            # dataset.default_target_attribute 可能是逗号分隔的字符串（多标签），这里简化处理单标签
            if isinstance(target_name, str):
                 if target_name in df.columns:
                     # 如果冲突，重命名标签列（虽然少见）
                     target_name = f"{target_name}_target"
                 df[target_name] = y
            else:
                 # 多标签情况，简单合并
                 # df = pd.concat([df, y], axis=1)
                 pass # 暂不处理极其复杂的多标签情况，HPOBench Tabular 主要是单标签分类
        
        # 6. 保存为 CSV
        df.to_csv(output_file, index=False)
        print(f"  -> Successfully saved to {output_file}\n")
        
    except Exception as e:
        print(f"#### Error downloading/saving dataset for task {task_id} (dataset {dataset_id}): {e} ###\n")

def main():
    print(f"Target HPOBench tasks: {HPO_BENCH_TASK_IDS} (Total: {len(HPO_BENCH_TASK_IDS)})")
    print("-" * 60)
    
    total = len(HPO_BENCH_TASK_IDS)
    for i, task_id in enumerate(HPO_BENCH_TASK_IDS):
        print(f"[{i+1}/{total}] Starting...")
        download_and_save_dataset(task_id)

    print("\nAll tasks completed.")
    print("-" * 60)
    print("Dataset Mapping (TaskID -> DatasetName):")
    print(newDatasetsName)

if __name__ == "__main__":
    main()
