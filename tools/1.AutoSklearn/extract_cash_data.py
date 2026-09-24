import os
import pandas as pd
import json
import glob

# Auto-sklearn 元学习文件的基础目录
HOME_DIR = os.path.expanduser("~")
BASE_DIR = os.path.join(HOME_DIR, r"acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/参考、阅读论文/Auto-sklearn/Auto-sklearn源码/auto-sklearn/autosklearn/metalearning/files")

def parse_arff(file_path):
    """
    Auto-sklearn 文件的简单 ARFF 解析器。
    返回字典列表或 DataFrame。
    """
    data = []
    attributes = []
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    data_section = False
    for line in lines:
        line = line.strip()
        if not line or line.startswith('%'):
            continue
            
        if line.lower().startswith('@attribute'):
            parts = line.split()
            attr_name = parts[1]
            attributes.append(attr_name)
            
        elif line.lower().startswith('@data'):
            data_section = True
            continue
            
        elif data_section:
            values = line.split(',')
            # 基本类型转换
            row = {}
            for i, val in enumerate(values):
                val = val.strip()
                # 尝试转换为 float/int
                try:
                    if '.' in val:
                        val = float(val)
                    else:
                        val = int(val)
                except ValueError:
                    pass
                row[attributes[i]] = val
            data.append(row)
            
    return pd.DataFrame(data)

def analyze_and_extract():
    all_results = []
    
    # 遍历所有子目录
    subdirs = glob.glob(os.path.join(BASE_DIR, "*"))
    print(f"Found {len(subdirs)} subdirectories.")
    
    for target_dir in subdirs:
        if not os.path.isdir(target_dir):
            continue
            
        dir_name = os.path.basename(target_dir)
        print(f"Processing: {dir_name}")
        
        # 解析目录名称以获取元数据（例如，accuracy_binary.classification_dense）
        try:
            metric, task_type = dir_name.split('_', 1)
            task_type, data_type = task_type.rsplit('_', 1)
        except ValueError:
            metric, task_type, data_type = "unknown", "unknown", "unknown"
            
        # 1. 加载配置
        config_path = os.path.join(target_dir, "configurations.csv")
        if not os.path.exists(config_path):
            continue
            
        try:
            configs_df = pd.read_csv(config_path, index_col=0)
        except Exception as e:
            print(f"Error reading configs in {dir_name}: {e}")
            continue

        # 2. 加载算法运行记录
        runs_path = os.path.join(target_dir, "algorithm_runs.arff")
        if not os.path.exists(runs_path):
            continue
        runs_df = parse_arff(runs_path)
        
        # 3. 合并数据（配置与运行结果）
        runs_df['algorithm'] = runs_df['algorithm'].astype(int)
        # 直接使用 join 合并配置，无需元特征
        final_df = runs_df.join(configs_df, on='algorithm', how='inner')
        
        # 添加元数据
        final_df['metric'] = metric
        final_df['task_type'] = task_type
        final_df['data_type'] = data_type
        
        all_results.append(final_df)
        
    if not all_results:
        print("No data found.")
        return
        
    # 拼接所有结果
    full_df = pd.concat(all_results, ignore_index=True)
    print(f"Total records: {len(full_df)}")
    
    # 保存完整经验库
    output_path = os.path.join(HOME_DIR, r"acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/1.AutoSklearn/data/AutoSklearnFull.csv")
    full_df.to_csv(output_path, index=False)
    print(f"Saved full library to {output_path}")
    
    # 识别预处理列
    preproc_cols = [c for c in full_df.columns if 'preprocessor' in c or 'rescaling' in c or 'imputation' in c or 'encoding' in c]
    print("\n--- Preprocessing Columns Found ---")
    for c in preproc_cols:
        print(c)

    return full_df

if __name__ == "__main__":
    analyze_and_extract()