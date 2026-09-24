import os
import json
import re
import openml

OUTPUT_DIR = r"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/3.PMLB/data"
JSON_PATH = os.path.join(OUTPUT_DIR, "PMLB_benchmarks_clean.json")
MAPPING_FILE = os.path.join(OUTPUT_DIR, "id_mapping.json")

# Load existing mapping
with open(MAPPING_FILE, 'r') as f:
    mapping = json.load(f)

dataset_names = set()
with open(JSON_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        match = re.search(r'"dataset_id":"(.*?)"', line)
        if match:
            dataset_names.add(match.group(1))

missing = [ds for ds in dataset_names if ds not in mapping]
print(f"Missing {len(missing)} mappings.")

if missing:
    openml_df = openml.datasets.list_datasets(output_format="dataframe")
    def normalize(n):
        return n.lower().replace('-', '').replace('_', '').replace('+', 'plus')
        
    for ds in missing:
        norm_ds = normalize(ds)
        # Search OpenML
        matched = openml_df[openml_df['name'].str.lower().str.replace('-', '').str.replace('_', '').str.replace('+', 'plus') == norm_ds]
        if not matched.empty:
            did = matched.iloc[0]['did']
            official_name = matched.iloc[0]['name']
            mapping[ds] = f"{official_name}_{did}"
        else:
            # substring match
            matched = openml_df[openml_df['name'].str.lower().str.replace('-', '').str.replace('_', '').str.replace('+', 'plus').str.contains(norm_ds)]
            if not matched.empty:
                did = matched.iloc[0]['did']
                official_name = matched.iloc[0]['name']
                mapping[ds] = f"{official_name}_{did}"
            else:
                mapping[ds] = f"{ds}_UNKNOWN"

with open(MAPPING_FILE, 'w') as f:
    json.dump(mapping, f, indent=4)
print(f"Total mappings: {len(mapping)}")
