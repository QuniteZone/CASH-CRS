
import openml
import os
import json
import pandas as pd
import glob
import time

# --- Configuration ---
# Current script location: /root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/6.why
# Target data directory: /root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/6.why/data
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_CSV_DIR = OUTPUT_DATA_DIR # Use the same directory as others
CACHE_DIR = os.path.join(BASE_DIR, "openml_cache")

# Input files
JSON_DATA_FILE = os.path.join(OUTPUT_DATA_DIR, "why_benchmark_data.json")
ANALYSIS_DIR = "/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/参考、阅读论文/why do/tabular-benchmark/analyses/datasets"

# Ensure output directories exist
os.makedirs(OUTPUT_DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_CSV_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# Configure OpenML cache
openml.config.set_root_cache_directory(CACHE_DIR)

def load_why_datasets():
    """
    Loads dataset IDs from the generated why_benchmark_data.json file.
    Returns: list of unique dataset_id strings.
    """
    print(f"Loading datasets from {JSON_DATA_FILE}...")
    if not os.path.exists(JSON_DATA_FILE):
        print(f"Error: {JSON_DATA_FILE} does not exist.")
        return [], []
        
    try:
        with open(JSON_DATA_FILE, 'r') as f:
            records = json.load(f)
            
        datasets = sorted(list(set(r['dataset_id'] for r in records)))
        print(f"Found {len(datasets)} unique datasets in JSON records.")
        return datasets, records
    except Exception as e:
        print(f"Error loading records JSON: {e}")
        return [], []

def load_openml_mapping():
    """
    Loads mapping from analysis CSVs.
    Returns: dict { 'dataset_name': openml_did }
    """
    print(f"Loading metadata from {ANALYSIS_DIR}...")
    csv_files = glob.glob(os.path.join(ANALYSIS_DIR, "*.csv"))
    
    mapping = {}
    for file in csv_files:
        try:
            # Try reading with pandas, handling potential bad lines or different separators
            df = pd.read_csv(file)
            
            # Normalize column names (strip whitespace)
            df.columns = [c.strip() for c in df.columns]
            
            if 'dataset_name' in df.columns and 'dataset_id' in df.columns:
                for _, row in df.iterrows():
                    name = str(row['dataset_name']).strip()
                    did_val = row['dataset_id']
                    
                    # Handle NaN or empty strings
                    if pd.isna(did_val) or str(did_val).strip() == '':
                        continue
                        
                    try:
                        did = int(float(did_val)) # Handle 41147.0
                        mapping[name] = did
                    except ValueError:
                        continue
        except Exception as e:
            print(f"Error reading {file}: {e}")
            
    print(f"Loaded mappings for {len(mapping)} datasets.")
    return mapping

def search_openml_id(dataset_name):
    """
    Searches OpenML for a dataset by name if mapping fails.
    Returns: openml_did or None
    """
    print(f"  -> Searching OpenML for '{dataset_name}'...")
    try:
        # List datasets with similar name
        # We can use list_datasets with name parameter
        res = openml.datasets.list_datasets(output_format="dataframe", status="active")
        
        # Filter by name (case insensitive exact match first)
        match = res[res['name'].str.lower() == dataset_name.lower()]
        
        if not match.empty:
            # Pick the one with most runs or downloads? Or just the first one?
            # Usually we prefer the one with most runs (Likely the benchmark one)
            # But 'list_datasets' result might not have run count. It has 'NumberOfInstances', 'NumberOfFeatures'.
            # Let's pick the one with highest ID (most recent?) or lowest ID (original?).
            # Actually, for 'california', ID 20640 is standard.
            # Let's pick the one with highest ID for updated versions, or just the first.
            # Let's sort by ID.
            match = match.sort_values('did')
            best_match = match.iloc[-1] # Pick highest ID? 
            # Wait, 44090 is California Housing. 
            # Let's just return the one with the exact name if possible.
            
            # If multiple, let's look for exact casing match
            exact_match = match[match['name'] == dataset_name]
            if not exact_match.empty:
                return int(exact_match.iloc[0]['did'])
            
            return int(match.iloc[0]['did'])
            
        return None
    except Exception as e:
        print(f"  -> Error searching OpenML: {e}")
        return None

def download_dataset(openml_did):
    """
    Downloads dataset from OpenML.
    Returns: (dataframe, official_name)
    """
    try:
        # Get dataset info
        dataset = openml.datasets.get_dataset(openml_did, download_data=True)
        official_name = dataset.name
        
        # Get data
        X, y, categorical_indicator, attribute_names = dataset.get_data(
            target=dataset.default_target_attribute,
            dataset_format='dataframe'
        )
        
        # Merge
        df = X.copy()
        if y is not None:
            target_name = dataset.default_target_attribute
            if isinstance(target_name, str):
                df[target_name] = y
            else:
                # Multi-target or list
                pass
                
        return df, official_name
    except Exception as e:
        print(f"Error downloading OpenML ID {openml_did}: {e}")
        return None, None

def main():
    # 1. Load target datasets
    target_datasets, json_records = load_why_datasets()
    if not target_datasets:
        return

    # 2. Load mapping
    mapping = load_openml_mapping()
    
    # 3. Process
    id_map = {} # {old_id: new_id}
    
    # Manual overrides for known missing ones if search fails or is ambiguous
    manual_map = {
        'california': 44090, # california (OpenML ID 44090 or similar)
        'credit': 31, # credit-g (OpenML ID 31)
        'heloc': 45023, # heloc (OpenML ID 45023)
    }

    for i, ds_name in enumerate(target_datasets):
        print(f"[{i+1}/{len(target_datasets)}] Processing '{ds_name}'...")
        
        # Find OpenML ID
        openml_did = mapping.get(ds_name)
        
        if not openml_did:
            # Try manual map
            if ds_name in manual_map:
                openml_did = manual_map[ds_name]
                print(f"  -> Using manual ID {openml_did} for '{ds_name}'")
            else:
                # Try search
                openml_did = search_openml_id(ds_name)
                if openml_did:
                    print(f"  -> Found ID {openml_did} via search for '{ds_name}'")
        
        if not openml_did:
            print(f"  -> Warning: No OpenML ID found for '{ds_name}'. Skipping.")
            continue
            
        # Download
        df, official_name = download_dataset(openml_did)
        
        if df is not None:
            # Use official name for filename
            safe_name = official_name.replace("/", "_").replace("\\", "_")
            # 修改为 Name_ID 格式
            new_id = f"{safe_name}_{openml_did}"
            csv_filename = f"{new_id}.csv"
            output_path = os.path.join(OUTPUT_DATA_DIR, csv_filename)
            
            # Save CSV
            if not os.path.exists(output_path):
                df.to_csv(output_path, index=False)
                print(f"  -> Saved to {output_path} (ID: {openml_did}, Name: {official_name})")
            else:
                print(f"  -> Already exists: {output_path}")
            
            # Update mapping
            if ds_name != new_id:
                print(f"  -> Name mapping: JSON has '{ds_name}', will update to '{new_id}'.")
                id_map[ds_name] = new_id
            else:
                id_map[ds_name] = ds_name # Keep same
        else:
            print(f"  -> Failed to download.")
            
    # 4. Update JSON
    if id_map:
        print("Updating JSON records with official dataset names...")
        updated_count = 0
        for record in json_records:
            old_id = record['dataset_id']
            if old_id in id_map:
                new_id = id_map[old_id]
                if old_id != new_id:
                    record['dataset_id'] = new_id
                    updated_count += 1
        
        if updated_count > 0:
            print(f"Updated {updated_count} records.")
            # Backup first
            backup_path = JSON_DATA_FILE + ".bak"
            import shutil
            shutil.copy(JSON_DATA_FILE, backup_path)
            print(f"Backup saved to {backup_path}")
            
            with open(JSON_DATA_FILE, 'w') as f:
                json.dump(json_records, f, indent=4)
            print("JSON file updated successfully.")
        else:
            print("No records needed updating (names matched).")

if __name__ == "__main__":
    main()
