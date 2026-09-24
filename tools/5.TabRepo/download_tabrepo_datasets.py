
import openml
import os
import json
import pandas as pd
import sys
import time

# --- Configuration ---
OUTPUT_DIR = "/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/5.TabRepo"
OUTPUT_DATA_DIR = os.path.join(OUTPUT_DIR, "data")
CACHE_DIR = os.path.join(os.path.dirname(OUTPUT_DATA_DIR), "openml_cache")

# Metadata file path
TABREPO_ROOT = "/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/参考、阅读论文/TabRepo"
TASK_METADATA_FILE = os.path.join(TABREPO_ROOT, "my_analysis/task_metadata.csv")
RECORDS_JSON_FILE = os.path.join(OUTPUT_DATA_DIR, "TabRepo_Records.json")

# Ensure output directories exist
os.makedirs(OUTPUT_DATA_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# Configure OpenML cache
openml.config.set_root_cache_directory(CACHE_DIR)

def load_tabrepo_datasets():
    """
    Loads dataset IDs from the generated TabRepo_Records.json file.
    Returns a set of unique dataset_id strings.
    """
    print(f"Loading datasets from {RECORDS_JSON_FILE}...")
    if not os.path.exists(RECORDS_JSON_FILE):
        print(f"Error: {RECORDS_JSON_FILE} does not exist.")
        return set()
        
    try:
        with open(RECORDS_JSON_FILE, 'r') as f:
            records = json.load(f)
            
        datasets = set()
        for r in records:
            if 'dataset_id' in r:
                datasets.add(r['dataset_id'])
                
        print(f"Found {len(datasets)} unique datasets in TabRepo records.")
        return datasets
    except Exception as e:
        print(f"Error loading records JSON: {e}")
        return set()

def load_metadata_mapping():
    """
    Loads task_metadata.csv to create a mapping from TabRepo dataset name to OpenML Dataset ID (did).
    Returns: dict { 'dataset_name': openml_did }
    """
    print(f"Loading metadata from {TASK_METADATA_FILE}...")
    if not os.path.exists(TASK_METADATA_FILE):
        print(f"Error: {TASK_METADATA_FILE} does not exist.")
        return {}
        
    try:
        df = pd.read_csv(TASK_METADATA_FILE)
        # Mapping: name -> did
        # Note: 'name' in metadata matches 'dataset_id' in our records
        mapping = {}
        for _, row in df.iterrows():
            name = str(row['name'])
            did = int(row['did'])
            mapping[name] = did
            
        print(f"Loaded {len(mapping)} dataset mappings from metadata.")
        return mapping
    except Exception as e:
        print(f"Error loading metadata CSV: {e}")
        return {}

def download_and_save_dataset(dataset_name, openml_did):
    """
    Downloads dataset from OpenML using the ID, but saves it using the Name_ID format.
    Returns: status string ("downloaded", "exists", "failed")
    """
    # 修改为 Name_ID 格式，这里传入的 dataset_name 已经是 Name_ID 格式了
    output_file = os.path.join(OUTPUT_DATA_DIR, f"{dataset_name}.csv")
    
    if os.path.exists(output_file):
        print(f"  -> Dataset '{dataset_name}' (ID: {openml_did}) already exists. Skipping.")
        return "exists"

    print(f"Processing dataset: {dataset_name} (OpenML ID: {openml_did})...")
    
    max_retries = 3
    for attempt in range(max_retries):
        try:
            # 1. Get dataset info
            dataset = openml.datasets.get_dataset(openml_did, download_data=True)
            
            # 2. Get data (DataFrame format)
            X, y, categorical_indicator, attribute_names = dataset.get_data(
                target=dataset.default_target_attribute,
                dataset_format='dataframe'
            )
            
            # 3. Merge features and target
            df = X.copy()
            if y is not None:
                target_name = dataset.default_target_attribute
                if isinstance(target_name, str):
                    if target_name in df.columns:
                        target_name = f"{target_name}_target"
                    df[target_name] = y
                else:
                    # Handle multi-label if necessary (simple concat)
                    # TabRepo usually deals with single target classification/regression
                    pass
            
            # 4. Save to CSV
            df.to_csv(output_file, index=False)
            print(f"  -> Successfully saved to {output_file}")
            return "downloaded" # Success, exit retry loop
            
        except Exception as e:
            print(f"  -> Attempt {attempt+1}/{max_retries} failed for '{dataset_name}' (ID: {openml_did}): {e}")
            if attempt == max_retries - 1:
                 print(f"#### Error downloading/saving dataset '{dataset_name}' (ID: {openml_did}) after {max_retries} attempts. ###")
                 return "failed"
            time.sleep(2) # Wait a bit before retry

    return "failed"

def main():
    # 1. Get target datasets from JSON records
    target_datasets = load_tabrepo_datasets()
    if not target_datasets:
        return

    # 2. Get mapping from metadata
    mapping = load_metadata_mapping()
    if not mapping:
        return

    print("-" * 60)
    
    # 3. Iterate and download
    total_datasets = len(target_datasets)
    
    stats = {
        "downloaded": 0,
        "exists": 0,
        "failed": 0,
        "skipped_no_mapping": 0
    }
    
    sorted_datasets = sorted(list(target_datasets))
    
    failed_datasets = []
    skipped_datasets = []
    
    for i, ds_name in enumerate(sorted_datasets):
        print(f"[{i+1}/{total_datasets}] Checking {ds_name}...")
        
        openml_did = None
        orig_name = ds_name
        
        # 因为 JSON 已经严格处理为 Name_ID 格式，我们直接从后往前切分出数字
        # 如果不是标准格式，就不切，依赖 fallback
        if "_" in ds_name:
            parts = ds_name.rsplit("_", 1)
            if len(parts) == 2 and parts[1].isdigit():
                openml_did = int(parts[1])
                orig_name = parts[0]
            
        # 1. Exact match (fallback)
        if openml_did is None and orig_name in mapping:
            openml_did = mapping[orig_name]
        
        # 2. Normalized match (handles numerai28.6 vs numerai28_6, 0.4H vs 0_4H)
        else:
            ds_norm = orig_name.replace("_", "").replace(".", "").lower()
            for map_name, map_did in mapping.items():
                map_norm = map_name.replace("_", "").replace(".", "").lower()
                if ds_norm == map_norm:
                     print(f"  -> Found normalized match for '{ds_name}': '{map_name}' (ID: {map_did})")
                     openml_did = map_did
                     break
        
        # 3. Heuristic match for GAMETES (TabRepo often truncates or slightly modifies these long names)
        if openml_did is None and "GAMETES" in orig_name:
             for map_name, map_did in mapping.items():
                 # Match if significant overlap
                 if (map_name in orig_name) or (orig_name in map_name):
                     print(f"  -> Found partial match for '{ds_name}': '{map_name}' (ID: {map_did})")
                     openml_did = map_did
                     break
        
        if openml_did:
            status = download_and_save_dataset(ds_name, openml_did)
            stats[status] += 1
            if status == "failed":
                failed_datasets.append(ds_name)
        else:
            print(f"  -> Warning: Dataset '{ds_name}' not found in metadata mapping! Skipping.")
            stats["skipped_no_mapping"] += 1
            skipped_datasets.append(ds_name)
            
    print("-" * 60)
    print("Download Summary:")
    print(f"Total Datasets in TabRepo: {total_datasets}")
    print(f"Successfully Downloaded (New): {stats['downloaded']}")
    print(f"Already Existed: {stats['exists']}")
    print(f"Failed Downloads: {stats['failed']}")
    print(f"Skipped (No Metadata Mapping): {stats['skipped_no_mapping']}")
    
    total_available = stats['downloaded'] + stats['exists']
    print(f"\nTotal Available CSV Files: {total_available} / {total_datasets} ({total_available/total_datasets*100:.1f}%)")
    
    if failed_datasets:
        print("\nFailed Datasets:")
        for ds in failed_datasets:
            print(f" - {ds}")
            
    if skipped_datasets:
        print("\nSkipped Datasets (No Mapping):")
        for ds in skipped_datasets:
            print(f" - {ds}")

    # Double check file count in directory
    csv_files = [f for f in os.listdir(OUTPUT_DATA_DIR) if f.endswith(".csv")]
    print(f"\nFinal verification: Found {len(csv_files)} .csv files in {OUTPUT_DATA_DIR}")

if __name__ == "__main__":
    main()
