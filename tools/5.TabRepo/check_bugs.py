import json
import pandas as pd

with open('data/TabRepo_Records.json', 'r') as f:
    records = json.load(f)
datasets = set([r['dataset_id'] for r in records if 'dataset_id' in r])

df = pd.read_csv('/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/参考、阅读论文/TabRepo/my_analysis/task_metadata.csv')
mapping = {}
for _, row in df.iterrows():
    # normalize mapping keys
    name = str(row['name']).replace('.', '_')
    mapping[name] = int(row['did'])
    # also keep original
    mapping[str(row['name'])] = int(row['did'])

for ds_name in datasets:
    openml_did = None
    orig_name = ds_name
    
    if "_" in ds_name and ds_name.split("_")[-1].isdigit():
        openml_did = int(ds_name.split("_")[-1])
        orig_name = "_".join(ds_name.split("_")[:-1])
        
        # Check if the parsed openml_did is actually correct
        # by checking if ds_name is directly in mapping
        if ds_name in mapping:
            correct_did = mapping[ds_name]
            if openml_did != correct_did:
                print(f"BUG: {ds_name} parsed as {openml_did}, but correct is {correct_did}")
        elif ds_name.replace('_', '.') in mapping:
            correct_did = mapping[ds_name.replace('_', '.')]
            if openml_did != correct_did:
                print(f"BUG: {ds_name} parsed as {openml_did}, but correct is {correct_did}")
