import json
import os
import openml
import pandas as pd
import re
import sys

JSON_PATH = r"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/3.PMLB/data/PMLB_benchmarks_clean.json"
OUTPUT_DIR = r"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/3.PMLB/data"
CACHE_DIR = os.path.join(os.path.dirname(OUTPUT_DIR), "openml_cache")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)
openml.config.set_root_cache_directory(CACHE_DIR)

def get_unique_datasets(json_path):
    dataset_names = set()
    print(f"Scanning {json_path} for unique datasets...")
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line in ['[', ']', '']: continue
                if line.endswith(','): line = line[:-1]
                try:
                    # Simple regex to extract dataset_id
                    match = re.search(r'"dataset_id":"(.*?)"', line)
                    if match:
                        dataset_names.add(match.group(1))
                except Exception:
                    pass
    except FileNotFoundError:
        print(f"File not found: {json_path}")
        return []
    return sorted(list(dataset_names))

def normalize_name(s: str) -> str:
    s = s.strip().lower()
    s = s.replace("_", "-")
    s = re.sub(r"\s+", "-", s)
    s = re.sub(r"[^a-z0-9\-\+]+", "", s)
    return s

def choose_candidate(candidates: pd.DataFrame) -> int:
    cols = candidates.columns
    for c in ["NumberOfInstances", "number_of_instances", "n_instances"]:
        if c in cols:
            candidates = candidates.sort_values(by=c, ascending=False)
            break
    return int(candidates.iloc[0]["did"])

def resolve_openml_did(name, datasets_df):
    # Try exact match
    exact = datasets_df[datasets_df["name"] == name]
    if not exact.empty: return choose_candidate(exact)
    
    # Try case insensitive
    exact_ci = datasets_df[datasets_df["name"].str.lower() == name.lower()]
    if not exact_ci.empty: return choose_candidate(exact_ci)
    
    # Try normalized
    n = normalize_name(name)
    datasets_norm = datasets_df.assign(_norm=datasets_df["name"].astype(str).map(normalize_name))
    norm_exact = datasets_norm[datasets_norm["_norm"] == n]
    if not norm_exact.empty: return choose_candidate(norm_exact)
    
    return None

def main():
    datasets = get_unique_datasets(JSON_PATH)
    print(f"Found {len(datasets)} unique datasets: {datasets}")
    
    if not datasets:
        print("No datasets found to process.")
        return

    # Get all OpenML datasets list
    print("Fetching OpenML datasets list...")
    try:
        openml_df = openml.datasets.list_datasets(output_format="dataframe")
    except Exception as e:
        print(f"Failed to fetch OpenML datasets list: {e}")
        return
    
    for ds_name in datasets:
        print(f"Processing {ds_name}...")
        did = resolve_openml_did(ds_name, openml_df)
        
        if did:
            print(f"  Found ID: {did}")
            try:
                # Check if file exists first to avoid API call if possible, 
                # but we need official name. 
                # We can guess the file name pattern? No, better be safe.
                
                dataset = openml.datasets.get_dataset(did, download_data=False)
                official_name = dataset.name
                
                output_path = os.path.join(OUTPUT_DIR, f"{official_name}_{did}.csv")
                if os.path.exists(output_path):
                    print(f"  Already exists: {output_path}")
                    continue
                
                # Download
                print(f"  Downloading data for {did}...")
                dataset = openml.datasets.get_dataset(did, download_data=True)
                X, y, _, _ = dataset.get_data(target=dataset.default_target_attribute, dataset_format='dataframe')
                
                df = X.copy()
                if y is not None:
                    target_name = dataset.default_target_attribute
                    if target_name in df.columns:
                        target_name = f"{target_name}_target"
                    df[target_name] = y
                
                df.to_csv(output_path, index=False)
                print(f"  Saved to {output_path}")
                
            except Exception as e:
                print(f"  Error downloading/saving {did}: {e}")
        else:
            print(f"  Could not resolve OpenML ID for {ds_name}")

if __name__ == "__main__":
    main()
