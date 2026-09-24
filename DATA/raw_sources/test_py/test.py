import os
import re
import pandas as pd

log_file = r"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/DATA/raw_sources/Extract_FE_20260408_204430.log"

def parse_log(file_path):
    records = []
    # 匹配模式: [INFO] - [+] 成功! dataset_name 提取完成，耗时: xxx 秒。
    pattern = re.compile(r"\[\+\] 成功! (.*?) 提取完成，耗时: ([\d\.]+) 秒")
    
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return records

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            match = pattern.search(line)
            if match:
                dataset_name = match.group(1).strip()
                elapsed_time = float(match.group(2))
                records.append({
                    'dataset_name': dataset_name,
                    'elapsed_seconds': elapsed_time
                })
    return records

def main():
    records = parse_log(log_file)
    if not records:
        print("未提取到任何成功处理的数据集记录。")
        return

    df = pd.DataFrame(records)
    
    print(f"总计成功提取的数据集数量: {len(df)}")
    print("-" * 50)
    print("【数据集特征提取耗时描述性统计】")
    print(df['elapsed_seconds'].describe())
    print("-" * 50)
    
    # 找出耗时最长和最短的 Top 3
    print("【耗时最长的 Top 5 数据集】")
    top5 = df.nlargest(5, 'elapsed_seconds')
    for idx, row in top5.iterrows():
        print(f" - {row['dataset_name']}: {row['elapsed_seconds']:.2f} 秒")
        
    print("-" * 50)
    print("【耗时最短的 Top 5 数据集】")
    bottom5 = df.nsmallest(5, 'elapsed_seconds')
    for idx, row in bottom5.iterrows():
        print(f" - {row['dataset_name']}: {row['elapsed_seconds']:.2f} 秒")

if __name__ == "__main__":
    main()