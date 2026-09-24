import os
import json

OUTPUT_DIR = r"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/3.PMLB/data"
csv_files = [f for f in os.listdir(OUTPUT_DIR) if f.endswith('.csv')]

# Extract unique dataset_ids from JSON
import re
dataset_names = set()
with open(os.path.join(OUTPUT_DIR, "PMLB_benchmarks_clean.json"), 'r', encoding='utf-8') as f:
    for line in f:
        match = re.search(r'"dataset_id":"(.*?)"', line)
        if match:
            dataset_names.add(match.group(1))

print(f"Total CSVs: {len(csv_files)}")
print(f"Total Unique datasets in JSON: {len(dataset_names)}")

# Build a mapping from normalized name to the Name_ID format
def normalize(n):
    return n.lower().replace('-', '').replace('_', '').replace('+', 'plus')

name_id_map = {}
for cf in csv_files:
    name_id = cf[:-4]
    parts = name_id.rsplit('_', 1)
    if len(parts) == 2 and parts[1].isdigit():
        norm = normalize(parts[0])
        name_id_map[norm] = name_id

mapping = {}
unmapped = []
for ds in dataset_names:
    norm_ds = normalize(ds)
    if norm_ds in name_id_map:
        mapping[ds] = name_id_map[norm_ds]
    else:
        unmapped.append(ds)

print(f"Mapped: {len(mapping)}, Unmapped: {len(unmapped)}")
if unmapped:
    print("Unmapped samples:", unmapped[:10])
