
import json
import os
from collections import Counter

RECORDS_JSON_FILE = "/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/5.TabRepo/data/TabRepo_Records.json"

def analyze_algorithms():
    if not os.path.exists(RECORDS_JSON_FILE):
        print(f"Error: {RECORDS_JSON_FILE} not found.")
        return

    print(f"Loading {RECORDS_JSON_FILE}...")
    try:
        with open(RECORDS_JSON_FILE, 'r') as f:
            records = json.load(f)
    except Exception as e:
        print(f"Error reading JSON file: {e}")
        return

    total_records = len(records)
    print(f"Total records: {total_records}")

    algorithms = []
    for r in records:
        if 'algorithm' in r:
            algorithms.append(r['algorithm'])
    
    algo_counts = Counter(algorithms)
    
    print("\nAlgorithm Distribution:")
    print("-" * 30)
    for algo, count in algo_counts.most_common():
        percentage = (count / total_records) * 100
        print(f"{algo:20}: {count:6} records ({percentage:5.1f}%)")
    print("-" * 30)
    print(f"Total unique algorithms: {len(algo_counts)}")

if __name__ == "__main__":
    analyze_algorithms()
