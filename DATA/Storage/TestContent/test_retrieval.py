import os
import sys
import glob
import json
import time
import pandas as pd
import numpy as np
import random
import warnings

# 屏蔽常规警告
warnings.filterwarnings("ignore")

# --- 1. 环境路径配置 ---
# 当前文件在 DATA/Storage/TestContent 目录下
current_dir = os.path.dirname(os.path.abspath(__file__))
# 项目根目录 (上溯三级: TestContent -> Storage -> DATA -> 根目录)
project_root = os.path.abspath(os.path.join(current_dir, "../../.."))

if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 导入自定义模块
from DATA.Storage.cash_storage import KnowledgeBaseStorage, RetrievalEngine
from MetaFeatures.extractor import MetaFeatureExtractor
from Config import settings

from sklearn.preprocessing import LabelEncoder

def preprocess_data(df, target_col=None):
    """
    预处理数据集（与 2.5.Extract_Data_FE.py 保持一致的健壮清洗逻辑）
    """
    if df is None or df.empty:
        return None, None, None

    # 丢弃全空的列
    df = df.dropna(axis=1, how='all')

    # 1. 识别目标列
    if target_col is None:
        target_col = df.columns[-1]

    if target_col not in df.columns:
        raise ValueError(f"在数据集中未找到目标列 {target_col}。")

    y = df[target_col].copy()
    X = df.drop(columns=[target_col]).copy()
    
    # 2. 遍历处理 X 的缺失值与类别编码
    for col in X.columns:
        if X[col].dtype == 'object' or str(X[col].dtype) == 'category':
            mode_val = X[col].mode()
            X[col].fillna(mode_val[0] if not mode_val.empty else "Unknown", inplace=True)
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))
        else:
            mean_val = X[col].mean()
            X[col].fillna(mean_val if not pd.isna(mean_val) else 0, inplace=True)
            
    # 3. 遍历处理 y 的缺失值与类别编码
    if y.isnull().any():
        if y.dtype == 'object' or str(y.dtype) == 'category':
            mode_val = y.mode()
            y.fillna(mode_val[0] if not mode_val.empty else "Unknown", inplace=True)
        else:
            mean_val = y.mean()
            y.fillna(mean_val if not pd.isna(mean_val) else 0, inplace=True)
            
    # 如果 y 是字符串类型，也必须进行 LabelEncoder 编码
    if y.dtype == 'object' or str(y.dtype) == 'category':
        y = pd.Series(LabelEncoder().fit_transform(y.astype(str)), index=y.index)
    
    # 4. 推断任务类型
    unique_vals = y.nunique()
    if unique_vals < 20:
        is_classification = True
    else:
        is_classification = False

    return X, y, is_classification

def main():
    print("=== 开始相似性检索测试 (Top 50) ===")
    
    # --- 2. 初始化知识库与检索引擎 ---
    print("\n[*] 正在加载底层知识库和检索引擎...")
    try:
        kb = KnowledgeBaseStorage()
        retrieval_engine = RetrievalEngine(kb)
        print("[+] 底层知识库与检索引擎初始化成功。")
    except Exception as e:
        print(f"[!] 初始化失败: {e}")
        return

    # # --- 3. 随机选择一个原始数据集 ---
    # datasets_dir = os.path.join(project_root, "DATA", "SourceDatasets")
    # csv_files = glob.glob(os.path.join(datasets_dir, "*.csv"))
    # --- 3.固定选择选择一个数据集 ---
    csv_files=os.path.join(project_root, "DATA", "SourceDatasets", "road-safety_42803.csv")
    csv_files=[csv_files]
    
    if not csv_files:
        print(f"[!] 在 {datasets_dir} 未找到任何 .csv 数据集文件。")
        return
        
    # 随机选一个作为测试目标
    test_csv = random.choice(csv_files)
    dataset_name = os.path.basename(test_csv)
    print(f"\n[*] 选定测试数据集: {dataset_name}")
    print(f"[*] 数据集路径: {test_csv}")

    # --- 4. 提取元特征 (生成特征向量) ---
    print("\n[*] 正在提取目标数据集的元特征 (这可能需要几秒到几十秒)...")
    start_time = time.time()
    try:
        df = pd.read_csv(test_csv)
        X, y, is_classification = preprocess_data(df)
        task_type = 1 if is_classification else 0
        
        print(f"    - 形状: {X.shape}, 任务类型: {'分类' if is_classification else '回归'}")
        
        extractor = MetaFeatureExtractor()
        meta_data, featuresList = extractor.run(X, y, task_type=task_type)
        
        target_features = meta_data.get("meta_features", {})
        if not target_features:
            print("[!] 错误: 未能提取到有效的元特征字典。")
            return
            
        extract_time = time.time() - start_time
        print(f"[+] 特征提取完成! 耗时: {extract_time:.2f} 秒，共 {len(target_features)} 个特征项。")
        
    except Exception as e:
        print(f"[!] 特征提取失败: {e}")
        import traceback
        traceback.print_exc()
        return

    # --- 5. 调用核心检索引擎执行 CRS 检索 ---
    top_k = 50
    alpha = 0.6  # 调高特征相似度权重，确保特征相近是前提
    beta = 0.2
    gamma = 0.2
    
    print(f"\n[*] 正在调用核心检索引擎进行检索与性能感知重排序 (CRS)...")
    search_start = time.time()
    
    try:
        top_results = retrieval_engine.search_with_crs(
            target_features=target_features, 
            top_k=top_k, 
            alpha=alpha, 
            beta=beta, 
            gamma=gamma
        )
    except Exception as e:
        print(f"[!] 检索过程发生错误: {e}")
        return

    search_time = time.time() - search_start
    print(f"[+] 检索完成! 耗时: {search_time:.4f} 秒，共召回 {len(top_results)} 条有效记录。")

    # --- 6. 展示结果 ---
    print(f"\n{'='*140}")
    print(f"综合检索结果展示 (按 CRS 综合得分由高到低排序，展示 Top {top_k})")
    print(f"权重配比: α(特征相似度)={alpha}, β(相对表现)={beta}, γ(相对排名)={gamma}")
    print(f"{'='*140}")
    print(f"{'Rank':<5} | {'CRS Score':<10} | {'S_sim':<8} | {'S_norm':<8} | {'S_rank':<8} | {'Dist':<25} | {'Historical Dataset':<30} | {'Algorithm':<25}")
    print("-" * 140)
    
    for rank, item in enumerate(top_results, start=1):
        record = item["record"]
        hist_dataset = record.get("Dataset_Meta_Info", {}).get("Name", "Unknown")
        algo = record.get("Algorithm_Configuration", {}).get("Algorithm", "Unknown")
        
        hist_dataset_short = (hist_dataset[:22] + '...') if len(hist_dataset) > 25 else hist_dataset
        
        print(f"{rank:<5} | {item['crs']:<10.4f} | {item['s_sim']:<8.4f} | {item['s_norm']:<8.4f} | {item['s_rank']:<8.4f} | {item['dist']:<25.4f} | {hist_dataset_short:<30} | {algo:<25}")

    print("-" * 140)

    kb.close()

if __name__ == "__main__":
    main()
