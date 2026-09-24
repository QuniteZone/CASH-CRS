import os
import json

HOME_DIR = os.path.expanduser("~")
OUTPUT_DIR = os.path.join(HOME_DIR, r"acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/3.PMLB/data")
JSON_PATH = os.path.join(OUTPUT_DIR, "PMLB_benchmarks_clean.json")
NEW_JSON_PATH = os.path.join(OUTPUT_DIR, "PMLB_benchmarks_final.json")
MAPPING_FILE = os.path.join(OUTPUT_DIR, "id_mapping.json")

with open(MAPPING_FILE, 'r') as f:
    mapping = json.load(f)

print(f"Updating JSON from {JSON_PATH} to {NEW_JSON_PATH}...")
with open(JSON_PATH, 'r', encoding='utf-8') as f_in, open(NEW_JSON_PATH, 'w', encoding='utf-8') as f_out:
    count = 0
    for line in f_in:
        # Quick check to speed up processing
        if '"dataset_id":' in line:
            for old_name, new_id in mapping.items():
                search_str = f'"dataset_id":"{old_name}"'
                if search_str in line:
                    line = line.replace(search_str, f'"dataset_id":"{new_id}"')
                    break
        f_out.write(line)
        count += 1
        if count % 1000000 == 0:
            print(f"Processed {count} lines...")
        
print("Done updating JSON.")
