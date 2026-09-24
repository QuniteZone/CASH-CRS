import os
import json
import sys
sys.path.append(r"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/3.PMLB")
from download_datasets_pmlb import get_unique_datasets, resolve_openml_did
import openml

OUTPUT_DIR = r"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/3.PMLB/data"
JSON_PATH = os.path.join(OUTPUT_DIR, "PMLB_benchmarks_clean.json")
old_names = get_unique_datasets(JSON_PATH)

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

print("Sample mappings:")
for k in list(name_map.keys())[:10]:
    print(f"{k} -> {name_map[k]}")
