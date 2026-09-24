import os
import ijson
import sys
import time

# 文件路径
JSON_PATH = rf"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/4.HPOBench/data/hpobench_cash_data.json"

# 尝试提供一些已知的 Task ID 到 Dataset Name 的映射 (基于 HPOBench 文档或 OpenML)
# 这些是 HPOBench Tabular Benchmark 中常见的 OpenML Task ID
TASK_ID_TO_NAME = {
    "3": "kr-vs-kp",
    "12": "mfeat-factors",
    "31": "credit-g",
    "53": "vehicle",
    "3917": "kc1",
    "7592": "adult",
    "9952": "phoneme",
    "9977": "nomao",
    "9981": "cnae-9",
    "10101": "blood-transfusion-service-center",
    "14965": "bank-marketing",
    "146195": "connect-4",
    "146212": "shuttle",
    "146606": "higgs",
    "146818": "Australian",
    "146821": "car",
    "146822": "segment",
    "167119": "jasmine",
    "167120": "madeline",
    "168329": "helena",
    "168330": "jannis",
    "168331": "volkert",
    "168335": "MiniBooNE",
    "168868": "aps-failure",
    "168908": "christine",
    "168910": "dilbert",
    "168911": "fabert",
    "168912": "sylvine",
    "189354": "albert",
    "189866": "albert", # 重复？
    "189873": "compas-two-years",
    "189905": "covertype",
    "189906": "jungle_chess_2pcs_raw_endgame_complete",
    "189908": "kddcup09_appetency",
    "189909": "kddcup09_churn",
    "167124": "guillermo",
    "167121": "riccardo",
    "167149": "sf-police-incidents",
    "167125": "amazon-employee-access-challenge",
    "167200": "click_prediction_small",
    "167201": "kdd_internet_usage"
}

def check_dataset():
    if not os.path.exists(JSON_PATH):
        print(f"错误：找不到文件 {JSON_PATH}")
        return

    file_size = os.path.getsize(JSON_PATH) / (1024 * 1024 * 1024) # GB
    print(f"正在检查文件: {JSON_PATH} (大小: {file_size:.2f} GB)")
    print("开始统计数据集信息...")
    
    dataset_stats = {} # {dataset_id: count}
    total_count = 0
    start_time = time.time()

    try:
        with open(JSON_PATH, 'rb') as f:
            # 使用 ijson 流式解析
            # items(f, 'item') 解析数组中的每个对象
            parser = ijson.items(f, 'item')
            
            for item in parser:
                total_count += 1
                
                # 获取 dataset_id
                # 注意：有些记录可能用 'task_id' 或其他字段，根据之前代码是 'dataset_id'
                ds_id = item.get('dataset_id')
                if ds_id:
                    ds_id = str(ds_id) # 统一转为字符串
                    dataset_stats[ds_id] = dataset_stats.get(ds_id, 0) + 1
                
                if total_count % 100000 == 0:
                    elapsed = time.time() - start_time
                    speed = total_count / elapsed
                    print(f"已处理 {total_count} 条记录... (速度: {speed:.0f} 条/秒)", end='\r')

        print(f"\n处理完成！总耗时: {time.time() - start_time:.2f} 秒")
        print(f"总记录数: {total_count}")
        print("-" * 50)
        print(f"发现 {len(dataset_stats)} 个不同的数据集:")
        print(f"{'Dataset ID':<15} | {'Dataset Name (Estimated)':<35} | {'Count':<10}")
        print("-" * 65)
        
        # 按 ID 排序 (尝试按数字排序)
        sorted_ids = sorted(dataset_stats.keys(), key=lambda x: int(x) if x.isdigit() else x)
        
        for ds_id in sorted_ids:
            count = dataset_stats[ds_id]
            name = TASK_ID_TO_NAME.get(ds_id, "Unknown (OpenML Task ID)")
            print(f"{ds_id:<15} | {name:<35} | {count:<10}")
            
        print("-" * 65)
        print(f"数据集总数: {len(dataset_stats)}")
        
        print("-" * 65)
        sorted_ids = sorted(dataset_stats.keys(), key=lambda x: int(x) if x.isdigit() else x)
        print("按 ID 排序后的数据集:")
        print(sorted_ids)

    except Exception as e:
        print(f"\n发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    check_dataset()
