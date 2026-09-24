import openml
import sys

# 用户提到的 29 个 ID
# 从 check_dataset_count.py 的输出中提取
IDS_TO_CHECK = [
    3, 12, 31, 53, 3917, 7592, 9952, 9977, 9981, 10101, 
    14965, 146195, 146212, 146606, 146818, 146821, 146822, 
    167119, 167120, 168329, 168330, 168331, 168335, 168868, 
    168908, 168909, 168910, 168911, 168912
]

def verify_ids():
    print(f"Checking {len(IDS_TO_CHECK)} IDs against OpenML API...")
    print("-" * 100)
    print(f"{'HPOBench ID':<15} | {'OpenML Task ID':<15} | {'Dataset ID':<15} | {'Dataset Name':<30} | {'URL':<20}")
    print("-" * 100)

    # 尝试将 ID 视为 OpenML Task ID
    for _id in IDS_TO_CHECK:
        try:
            # 尝试获取 Task
            task = openml.tasks.get_task(_id, download_data=False)
            task_id = task.task_id
            dataset_id = task.dataset_id
            
            # 获取 Dataset 信息
            dataset = openml.datasets.get_dataset(dataset_id, download_data=False)
            dataset_name = dataset.name
            
            print(f"{_id:<15} | {task_id:<15} | {dataset_id:<15} | {dataset_name:<30} | {'https://www.openml.org/d/' + str(dataset_id)}")
            
        except openml.exceptions.OpenMLServerException as e:
            # 如果不是 Task ID，尝试作为 Dataset ID
            try:
                dataset = openml.datasets.get_dataset(_id, download_data=False)
                print(f"{_id:<15} | {'(N/A)':<15} | {_id:<15} | {dataset.name:<30} | {'https://www.openml.org/d/' + str(_id)} (Direct Dataset ID)")
            except Exception as e2:
                 print(f"{_id:<15} | {'ERROR':<15} | {'ERROR':<15} | {str(e):<30} |")
        except Exception as e:
            print(f"{_id:<15} | {'ERROR':<15} | {'ERROR':<15} | {str(e):<30} |")

if __name__ == "__main__":
    verify_ids()
