import os
import json
import openml
import pandas as pd
import re

OUTPUT_DIR = r"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/3.PMLB/data"
MAPPING_FILE = os.path.join(OUTPUT_DIR, "id_mapping.json")

# Dictionary of known aliases for datasets that don't match their OpenML names easily
MANUAL_ALIASES = {
    "krkopt": "kr-vs-kp",              # Fixed openml name
    "monk3": "monks-problems-3",       
    "monk1": "monks-problems-1",       
    "monk2": "monks-problems-2",       
    "waveform-40": "waveform-5000",    
    "waveform-21": "waveform-5000",
    "movement_libras": "libras-move",
    "analcatdata_aids": "aids",        # Fixed openml name for analcatdata_aids
    "crx": "credit-approval",
    "buggyCrx": "credit-approval",
    "agaricus-lepiota": "mushroom",
    "ann-thyroid": "thyroid-ann",
    "bupa": "liver-disorders",
    "Hill_Valley_with_noise": "hill-valley",
    "Hill_Valley_without_noise": "hill-valley",
    "lymphography": "lymph",
    "new-thyroid": "thyroid-new",
    "wine-recognition": "wine"
}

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
    print("Loading existing mapping...")
    with open(MAPPING_FILE, 'r') as f:
        mapping = json.load(f)

    unknown_keys = [k for k, v in mapping.items() if "UNKNOWN" in v]
    print(f"Found {len(unknown_keys)} datasets with UNKNOWN IDs.")
    if not unknown_keys:
        print("No UNKNOWN datasets to fix.")
        return

    print("Fetching OpenML datasets list...")
    openml_df = openml.datasets.list_datasets(output_format="dataframe")

    fixed_count = 0
    to_download = []

    for k in unknown_keys:
        search_name = MANUAL_ALIASES.get(k, k)
        print(f"Resolving '{k}' (searching as '{search_name}')...")
        
        did = resolve_openml_did(search_name, openml_df)
        
        # fallback heuristic for analcatdata_aids, etc.
        if not did:
            # try fuzzy matching
            matched = openml_df[openml_df['name'].str.lower().str.contains(search_name.lower(), na=False)]
            if not matched.empty:
                did = choose_candidate(matched)
        
        if did:
            dataset = openml.datasets.get_dataset(did, download_data=False)
            official_name = dataset.name
            new_val = f"{official_name}_{did}"
            mapping[k] = new_val
            fixed_count += 1
            to_download.append(did)
            print(f"  -> Fixed: mapped to {new_val}")
        else:
            print(f"  -> Still could not resolve '{k}'")

    print(f"\nFixed {fixed_count}/{len(unknown_keys)} mappings. Saving to {MAPPING_FILE}...")
    with open(MAPPING_FILE, 'w') as f:
        json.dump(mapping, f, indent=4)

    # Now download the missing ones safely
    print("\nDownloading missing datasets...")
    for did in to_download:
        try:
            dataset = openml.datasets.get_dataset(did, download_data=False)
            official_name = dataset.name
            output_path = os.path.join(OUTPUT_DIR, f"{official_name}_{did}.csv")
            
            if os.path.exists(output_path):
                print(f"  [{did}] {official_name} already exists. Skipping download.")
                continue
                
            print(f"  [{did}] Downloading {official_name}...")
            dataset = openml.datasets.get_dataset(did, download_data=True)
            X, y, _, _ = dataset.get_data(target=dataset.default_target_attribute, dataset_format='dataframe')
            
            df = X.copy()
            if y is not None:
                target_name = dataset.default_target_attribute
                if target_name in df.columns:
                    target_name = f"{target_name}_target"
                df[target_name] = y
            
            df.to_csv(output_path, index=False)
            print(f"  -> Saved to {output_path}")
        except Exception as e:
            print(f"  -> Error downloading {did}: {e}")

    print("\nAll done!")

if __name__ == "__main__":
    main()