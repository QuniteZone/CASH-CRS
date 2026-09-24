import os
import json
import re

OUTPUT_DIR = r"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/3.PMLB/data"
JSON_PATH = os.path.join(OUTPUT_DIR, "PMLB_benchmarks_clean.json")
csv_files = [f for f in os.listdir(OUTPUT_DIR) if f.endswith('.csv')]

dataset_names = set()
with open(JSON_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        match = re.search(r'"dataset_id":"(.*?)"', line)
        if match:
            dataset_names.add(match.group(1))

# Extract mapping from CSVs
csv_map = {}
for cf in csv_files:
    name_id = cf[:-4]
    csv_map[name_id] = name_id

def normalize(n):
    return n.lower().replace('-', '').replace('_', '').replace('+', 'plus')

name_to_csv = {}
for ds in dataset_names:
    norm_ds = normalize(ds)
    best_match = None
    
    # exact match on the part before _ID
    for cf in csv_map:
        parts = cf.rsplit('_', 1)
        if len(parts) == 2 and parts[1].isdigit():
            norm_csv = normalize(parts[0])
            if norm_ds == norm_csv:
                best_match = cf
                break
    
    if not best_match:
        # substring match
        for cf in csv_map:
            parts = cf.rsplit('_', 1)
            if len(parts) == 2 and parts[1].isdigit():
                norm_csv = normalize(parts[0])
                if norm_ds in norm_csv or norm_csv in norm_ds:
                    best_match = cf
                    break
                    
    if best_match:
        name_to_csv[ds] = best_match

print(f"Mapped {len(name_to_csv)} out of {len(dataset_names)} datasets.")

with open(os.path.join(OUTPUT_DIR, "id_mapping.json"), "w") as f:
    json.dump(name_to_csv, f, indent=4)
