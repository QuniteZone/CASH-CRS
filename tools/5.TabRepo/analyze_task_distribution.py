
import pandas as pd
import os
import json

# Paths
TABREPO_ROOT = "/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/参考、阅读论文/TabRepo"
TASK_METADATA_FILE = os.path.join(TABREPO_ROOT, "my_analysis/task_metadata.csv")
RECORDS_JSON_FILE = "/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/5.TabRepo/data/TabRepo_Records.json"

def analyze_task_types():
    # 1. Load dataset names from Records.json
    if not os.path.exists(RECORDS_JSON_FILE):
        print(f"Error: {RECORDS_JSON_FILE} not found.")
        return
    
    with open(RECORDS_JSON_FILE, 'r') as f:
        records = json.load(f)
    
    unique_datasets = set(r['dataset_id'] for r in records if 'dataset_id' in r)
    print(f"Found {len(unique_datasets)} unique datasets in records.")

    # 2. Load metadata
    if not os.path.exists(TASK_METADATA_FILE):
        print(f"Error: {TASK_METADATA_FILE} not found.")
        return
    
    metadata = pd.read_csv(TASK_METADATA_FILE)
    
    # 3. Analyze distribution
    # Filter metadata for our unique datasets
    # Note: dataset_id in records matches 'name' in metadata
    
    # Create normalized names for better matching (handling . vs _)
    def normalize(name):
        return str(name).replace("_", "").replace(".", "").lower()
    
    unique_norm = {normalize(d): d for d in unique_datasets}
    metadata['name_norm'] = metadata['name'].apply(normalize)
    
    # Map task types
    filtered_metadata = metadata[metadata['name_norm'].isin(unique_norm.keys())].copy()
    
    # Count task types
    type_counts = filtered_metadata['ttid'].value_counts()
    
    print("\nDataset Distribution (By Task Type):")
    print("-" * 30)
    total_datasets_count = type_counts.sum()
    for type, count in type_counts.items():
        percentage = (count / total_datasets_count) * 100
        # Simplify type name
        simple_type = "Classification" if "CLASSIFICATION" in type else "Regression" if "REGRESSION" in type else type
        print(f"{simple_type:15}: {count:3} datasets ({percentage:5.1f}%)")
    
    print("-" * 30)
    print(f"Total Matched Datasets: {total_datasets_count} / {len(unique_datasets)}")

    # 4. Analyze Record Distribution
    print("\nRecord Distribution (By Task Type):")
    print("-" * 30)
    
    # Create mapping: dataset_id -> task_type
    # Need to handle normalization
    ds_to_type = {}
    for _, row in filtered_metadata.iterrows():
        # Map original name if possible, or normalized
        # We can map normalized name to type
        ds_to_type[row['name_norm']] = row['ttid']
        
    record_counts = {"Classification": 0, "Regression": 0, "Unknown": 0}
    
    for r in records:
        if 'dataset_id' in r:
            ds_id = r['dataset_id']
            ds_norm = normalize(ds_id)
            if ds_norm in ds_to_type:
                ttype = ds_to_type[ds_norm]
                if "CLASSIFICATION" in ttype:
                    record_counts["Classification"] += 1
                elif "REGRESSION" in ttype:
                    record_counts["Regression"] += 1
                else:
                    record_counts["Unknown"] += 1
            else:
                record_counts["Unknown"] += 1
                
    total_records = sum(record_counts.values())
    for rtype, count in record_counts.items():
        if count > 0:
            percentage = (count / total_records) * 100
            print(f"{rtype:15}: {count:6} records ({percentage:5.1f}%)")
    print("-" * 30)
    print(f"Total Records: {total_records}")


if __name__ == "__main__":
    analyze_task_types()
