import os
import re

HOME_DIR = os.path.expanduser("~")
OUTPUT_DIR = os.path.join(HOME_DIR, r"acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/3.PMLB/data")
JSON_PATH = os.path.join(OUTPUT_DIR, "PMLB_benchmarks_clean.json")
NEW_JSON_PATH = os.path.join(OUTPUT_DIR, "PMLB_benchmarks_final.json")

def main():
    # 1. Build mapping from downloaded files
    # The files are named Name_ID.csv
    # But how do we know which old name maps to which Name_ID?
    # Actually, we can just do the OpenML lookup again or just use the logic from download script.
    
    # Since we don't have the mapping saved, let's just do a quick heuristic:
    # We list all Name_ID.csv files. We normalize both the CSV name and the old name and match them.
    csv_files = [f for f in os.listdir(OUTPUT_DIR) if f.endswith('.csv')]
    
    mapping = {}
    for cf in csv_files:
        name_id = cf[:-4] # remove .csv
        if '_' in name_id:
            # The last part is ID
            parts = name_id.rsplit('_', 1)
            if parts[-1].isdigit():
                # Store the full Name_ID for matching
                mapping[name_id] = name_id
                
    # To properly map, we need the old name. 
    # Let's just import the functions from download_datasets_pmlb
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__)))
    from download_datasets_pmlb import get_unique_datasets, resolve_openml_did
    import openml
    
    old_names = get_unique_datasets(JSON_PATH)
    print(f"Found {len(old_names)} unique old names.")
    
    print("Fetching OpenML datasets list...")
    openml_df = openml.datasets.list_datasets(output_format="dataframe")
    
    name_map = {}
    for ds_name in old_names:
        did = resolve_openml_did(ds_name, openml_df)
        if did:
            try:
                dataset = openml.datasets.get_dataset(did, download_data=False)
                official_name = dataset.name
                new_id = f"{official_name}_{did}"
                name_map[ds_name] = new_id
            except Exception:
                name_map[ds_name] = ds_name
        else:
            name_map[ds_name] = ds_name
            
    print(f"Built mapping for {len(name_map)} datasets.")
    
    # 2. Stream and replace
    print(f"Updating JSON from {JSON_PATH} to {NEW_JSON_PATH}...")
    with open(JSON_PATH, 'r', encoding='utf-8') as f_in, open(NEW_JSON_PATH, 'w', encoding='utf-8') as f_out:
        for line in f_in:
            if '"dataset_id":' in line:
                for old_name, new_id in name_map.items():
                    # Exact match for the value
                    search_str = f'"dataset_id":"{old_name}"'
                    if search_str in line:
                        line = line.replace(search_str, f'"dataset_id":"{new_id}"')
                        break
            f_out.write(line)
            
    print("Done!")

if __name__ == "__main__":
    main()
