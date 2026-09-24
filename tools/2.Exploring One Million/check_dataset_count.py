import json
import os

JSON_PATH = r"d:\QuniteZoneData\研究生资料\2.研究方向及CASH问题\2.CASH问题研究工作\tools\2.Exploring One Million\data\ExploringOneMillionNoFeatureProcessing.json"

def check_dataset():
    if not os.path.exists(JSON_PATH):
        print("JSON file not found")
        return

    with open(JSON_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)

    DataNameLists=[]
    for con in data:
        if con['dataset_id'] not in DataNameLists:
            DataNameLists.append(con['dataset_id'])

    print(f"Total datasets: {DataNameLists}")
    print(f"{len(DataNameLists)}")

if __name__ == "__main__":
    check_dataset()
