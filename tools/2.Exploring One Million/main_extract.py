import pandas as pd
import json
import os
import re

# 路径配置
HOME_DIR = os.path.expanduser("~")
input_file = os.path.join(HOME_DIR,
    r'acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/文档资料/六个源文件/Exploring One Million/exploring-machine-learning-pipelines-experiment/exploring-machine-learning-pipelines-experiment/pipeline_experiment_result.csv')
output_dir = os.path.join(HOME_DIR,
    r'acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/2.Exploring One Million/data')
output_file = os.path.join(output_dir, 'ExploringOneMillionNoFeatureProcessing.json')

# 确保输出目录存在
if not os.path.exists(output_dir):
    try:
        os.makedirs(output_dir)
    except OSError as e:
        print(f"Error creating directory {output_dir}: {e}")

# 块大小
chunksize = 10000
results = []
count = 0
LIMIT = None  # 提取所有数据
seen_records = set()  # 用于去重

# 性能指标映射 (有序列表: CSV列名 -> 标准metric名称)
# 按优先级排列，优先使用第一个非空的指标列
PERF_METRICS = [
    # F1 variants (first priority)
    ('f1_macro_test', 'f1_macro'),
    ('f1_micro_test', 'f1_micro'),
    ('f1_weighted_test', 'f1_weighted'),
    # Accuracy
    ('accuracy_test', 'accuracy'),
    ('balanced_accuracy_test', 'balanced_accuracy'),
    # Other classification metrics
    ('precision_test', 'precision'),
    ('recall_test', 'recall'),
    ('roc_auc_test', 'roc_auc'),
    ('log_loss_test', 'log_loss'),
    # RMSE (Root Mean Squared Error)
    ('root_mean_squared_error_test', 'root_mean_squared_error'),
    # R²
    ('r2_test', 'r2'),
    # Other regression metrics
    ('mean_squared_error_test', 'mean_squared_error'),
    ('mean_absolute_error_test', 'mean_absolute_error'),
]


def infer_task_type(metric: str) -> str:
    """根据 metric 推断任务类型"""
    if not isinstance(metric, str) or not metric.strip():
        return "unknown"
    m = metric.strip().lower()
    cls_metrics = {
        "accuracy", "balanced_accuracy", "f1", "f1_macro", "f1_micro", "f1_weighted",
        "precision", "precision_macro", "precision_micro", "precision_weighted",
        "recall", "recall_macro", "recall_micro", "recall_weighted",
        "roc_auc", "auc", "average_precision",
        "log_loss", "matthews_correlation_coefficient", "cohen_kappa",
    }
    reg_metrics = {
        "r2", "r2_score",
        "mean_absolute_error", "mean_squared_error",
        "root_mean_squared_error",
        "mean_squared_log_error", "median_absolute_error",
    }
    if m in cls_metrics:
        return "classification"
    elif m in reg_metrics:
        return "regression"
    else:
        return "unknown"

newDatasetsName= {
    'dataset_40985': 'tamilnadu-electricity', 'dataset_1501': 'semeion', 'dataset_1479': 'hill-valley', 'dataset_1530': 'volcanoes-a4', 'dataset_40680': 'mofn-3-7-10', 'dataset_1480': 'ilpd', 'dataset_151': 'electricity', 'dataset_1528': 'volcanoes-a2', 'dataset_311': 'oil_spill', 'dataset_949': 'arsenic-female-bladder', 'dataset_934': 'socmob', 'dataset_40691': 'wine-quality-red', 'dataset_1532': 'volcanoes-b2', 'dataset_1146': 'OVA_Prostate', 'dataset_742': 'fri_c4_500_100', 'dataset_886': 'no2', 'dataset_728': 'analcatdata_supreme', 'dataset_737': 'space_ga', 'dataset_1553': 'autoUniv-au7-700', 'dataset_1053': 'jm1', 'dataset_40704': 'Titanic', 'dataset_1116': 'musk', 'dataset_37': 'diabetes', 'dataset_837': 'fri_c1_1000_50', 'dataset_40705': 'tokyo1', 'dataset_6': 'letter', 'dataset_937': 'fri_c3_500_50', 'dataset_841': 'stock', 'dataset_1536': 'volcanoes-b6', 'dataset_60': 'waveform-5000', 'dataset_950': 'arsenic-female-lung', 'dataset_1471': 'eeg-eye-state', 'dataset_30': 'page-blocks', 'dataset_735': 'cpu_small', 'dataset_839': 'kdd_el_nino-small', 'dataset_4134': 'Bioresponse', 'dataset_182': 'satimage', 'dataset_40927': 'CIFAR_10', 'dataset_470': 'profb', 'dataset_41988': 'GTSRB-HOG02', 'dataset_41146': 'sylvine', 'dataset_41150': 'MiniBooNE', 'dataset_826': 'sensory', 'dataset_41163': 'dilbert', 'dataset_11': 'balance-scale', 'dataset_1538': 'volcanoes-d1', 'dataset_41145': 'philippine', 'dataset_930': 'colleges_usnews', 'dataset_1068': 'pc1', 'dataset_757': 'meta', 'dataset_1466': 'cardiotocography', 'dataset_1044': 'eye_movements', 'dataset_42': 'soybean', 'dataset_1502': 'skin-segmentation', 'dataset_40648': 'GAMETES_Epistasis_3-Way_20atts_0.2H_EDM-1_1', 'dataset_1063': 'kc2', 'dataset_41084': 'UMIST_Faces_Cropped', 'dataset_1462': 'banknote-authentication', 'dataset_1478': 'har', 'dataset_44': 'spambase', 'dataset_23380': 'cjs', 'dataset_40693': 'xd6', 'dataset_871': 'pollen', 'dataset_1056': 'mc1', 'dataset_951': 'arsenic-male-lung', 'dataset_1503': 'spoken-arabic-digit', 'dataset_734': 'ailerons', 'dataset_1120': 'MagicTelescope', 'dataset_40646': 'GAMETES_Epistasis_2-Way_20atts_0.1H_EDM-1_1', 'dataset_1459': 'artificial-characters', 'dataset_181': 'yeast', 'dataset_1481': 'kr-vs-k', 'dataset_185': 'baseball', 'dataset_1496': 'ringnorm', 'dataset_300': 'isolet', 'dataset_799': 'fri_c0_1000_5', 'dataset_451': 'irish', 'dataset_1128': 'OVA_Breast', 'dataset_40900': 'Satellite', 'dataset_40677': 'led24', 'dataset_40923': 'Devnagari-Script', 'dataset_40706': 'parity5_plus_5', 'dataset_188': 'eucalyptus', 'dataset_469': 'analcatdata_dmft', 'dataset_1457': 'amazon-commerce-reviews', 'dataset_940': 'water-treatment', 'dataset_947': 'arsenic-male-bladder', 'dataset_1142': 'OVA_Endometrium', 'dataset_923': 'visualizing_soil', 'dataset_40496': 'LED-display-domain-7digit', 'dataset_40668': 'connect-4', 'dataset_1069': 'pc2', 'dataset_24': 'mushroom', 'dataset_722': 'pol', 'dataset_40649': 'GAMETES_Heterogeneity_20atts_1600_Het_0.4_0.2_50_EDM-2_001', 'dataset_1542': 'volcanoes-e1', 'dataset_41986': 'GTSRB-HOG01', 'dataset_881': 'mv', 'dataset_41144': 'madeline', 'dataset_981': 'kdd_internet_usage', 'dataset_41082': 'USPS', 'dataset_41162': 'kick', 'dataset_727': '2dplanes', 'dataset_833': 'bank32nh', 'dataset_41982': 'Kuzushiji-MNIST', 'dataset_920': 'fri_c2_500_50', 'dataset_725': 'bank8FM', 'dataset_1590': 'adult', 'dataset_40994': 'climate-model-simulation-crashes', 'dataset_307': 'vowel', 'dataset_41972': 'Indian_pines', 'dataset_1483': 'ldpa', 'dataset_1510': 'wdbc', 'dataset_4534': 'PhishingWebsites', 'dataset_1130': 'OVA_Lung', 'dataset_40922': 'Run_or_walk_information', 'dataset_57': 'hypothyroid', 'dataset_310': 'mammography', 'dataset_40672': 'fars', 'dataset_184': 'kropt', 'dataset_1507': 'twonorm', 'dataset_1046': 'mozilla4', 'dataset_1494': 'qsar-biodeg', 'dataset_715': 'fri_c3_1000_25', 'dataset_46': 'splice', 'dataset_41990': 'GTSRB-HueHist', 'dataset_1134': 'OVA_Kidney', 'dataset_40701': 'churn', 'dataset_40966': 'MiceProtein', 'dataset_770': 'strikes', 'dataset_6332': 'cylinder-bands', 'dataset_41989': 'GTSRB-HOG03', 'dataset_2': 'anneal', 'dataset_1529': 'volcanoes-a3', 'dataset_40983': 'wilt', 'dataset_40536': 'SpeedDating', 'dataset_40499': 'texture', 'dataset_333': 'monks-problems-1', 'dataset_752': 'puma32H', 'dataset_761': 'cpu_act', 'dataset_1541': 'volcanoes-d4', 'dataset_375': 'JapaneseVowels', 'dataset_750': 'pm10', 'dataset_802': 'pbcseq', 'dataset_901': 'fried', 'dataset_1487': 'ozone-level-8hr', 'dataset_825': 'boston_corrected', 'dataset_15': 'breast-w', 'dataset_23381': 'dresses-sales', 'dataset_40670': 'dna', 'dataset_334': 'monks-problems-2', 'dataset_1491': 'one-hundred-plants-margin', 'dataset_1233': 'eating', 'dataset_40647': 'GAMETES_Epistasis_2-Way_20atts_0.4H_EDM-1_1', 'dataset_40982': 'steel-plates-fault', 'dataset_40650': 'GAMETES_Heterogeneity_20atts_1600_Het_0.4_0.2_75_EDM-2_001', 'dataset_458': 'analcatdata_authorship', 'dataset_847': 'wind', 'dataset_40978': 'Internet-Advertisements', 'dataset_42206': 'porto-seguro', 'dataset_32': 'pendigits', 'dataset_40971': 'collins', 'dataset_1547': 'autoUniv-au1-1000', 'dataset_819': 'delta_elevators', 'dataset_155': 'pokerhand', 'dataset_772': 'quake', 'dataset_1535': 'volcanoes-b5', 'dataset_554': 'mnist_784', 'dataset_42343': 'KDD98', 'dataset_23': 'cmc', 'dataset_846': 'elevators', 'dataset_335': 'monks-problems-3', 'dataset_1475': 'first-order-theorem-proving', 'dataset_42345': 'Traffic_violations', 'dataset_41147': 'albert', 'dataset_279': 'meta_stream_intervals.arff', 'dataset_803': 'delta_ailerons', 'dataset_903': 'fri_c2_1000_25', 'dataset_936': 'fri_c3_500_10', 'dataset_1039': 'hiva_agnostic', 'dataset_1049': 'pc4', 'dataset_40498': 'wine-quality-white', 'dataset_1485': 'madelon', 'dataset_740': 'fri_c3_1000_10', 'dataset_4538': 'GesturePhaseSegmentationProcessed', 'dataset_717': 'rmftsa_ladata', 'dataset_821': 'house_16H', 'dataset_4541': 'Diabetes130US', 'dataset_42193': 'compas-two-years', 'dataset_41671': 'microaggregation2', 'dataset_897': 'colleges_aaup', 'dataset_884': 'fri_c0_500_5', 'dataset_1531': 'volcanoes-b1', 'dataset_28': 'optdigits', 'dataset_1509': 'walking-activity', 'dataset_40645': 'GAMETES_Epistasis_2-Way_1000atts_0.4H_EDM-1_EDM-1_1', 'dataset_50': 'tic-tac-toe', 'dataset_377': 'synthetic_control', 'dataset_807': 'kin8nm', 'dataset_1166': 'OVA_Ovary', 'dataset_1050': 'pc3', 'dataset_823': 'houses', 'dataset_41160': 'rl', 'dataset_26': 'nursery', 'dataset_1549': 'autoUniv-au6-750', 'dataset_1515': 'micro-mass', 'dataset_41991': 'Kuzushiji-49', 'dataset_816': 'puma8NH', 'dataset_1497': 'wall-robot-navigation', 'dataset_1552': 'autoUniv-au7-1100', 'dataset_1161': 'OVA_Colon'}

# 预处理参数映射 (根据 Exploring One Million 的列名)
# 数据中常见的列名:
# data_preprocessor:feature_type:numerical_transformer:imputation:strategy -> imputation
# data_preprocessor:feature_type:numerical_transformer:rescaling:__choice__ -> rescaling
# data_preprocessor:feature_type:categorical_transformer:categorical_encoding:__choice__ -> categorical_encoding
# data_preprocessor:feature_type:categorical_transformer:category_coalescence:__choice__ -> category_coalescence

preproc_mapping = {
    'data_preprocessor:feature_type:numerical_transformer:imputation:strategy': 'imputation',
    'data_preprocessor:feature_type:numerical_transformer:rescaling:__choice__': 'rescaling',
    'data_preprocessor:feature_type:categorical_transformer:categorical_encoding:__choice__': 'categorical_encoding',
    'data_preprocessor:feature_type:categorical_transformer:category_coalescence:__choice__': 'category_coalescence'
}

# 预处理参数前缀映射 (用于缩短参数名)
preproc_prefixes = [
    ('data_preprocessor:feature_type:numerical_transformer:rescaling:', 'rescaling_'),
    ('data_preprocessor:feature_type:categorical_transformer:categorical_encoding:', 'categorical_encoding_'),
    ('data_preprocessor:feature_type:categorical_transformer:category_coalescence:', 'category_coalescence_'),
    ('data_preprocessor:feature_type:numerical_transformer:imputation:', 'imputation_')
]

print(f"Starting extraction from {input_file}...")

try:
    for chunk in pd.read_csv(input_file, chunksize=chunksize, low_memory=False):
        # 1. 筛选无特征处理的记录
        if 'feature_preprocessor:__choice__' in chunk.columns:
            filtered_df = chunk[chunk['feature_preprocessor:__choice__'] == 'no_preprocessing']
        else:
            print("Column 'feature_preprocessor:__choice__' not found.")
            break
        
        for _, row in filtered_df.iterrows():
            algo = row['classifier:__choice__']
            dataset_id = row.get('dataset', 'unknown')
            #dataset_id命名需要重新处理
            dataset_name = newDatasetsName[dataset_id]
            # 从 dataset_123 中提取 123
            try:
                openml_id = dataset_id.split('_')[1]
                dataset_id = f"{dataset_name}_{openml_id}"
            except IndexError:
                # 如果格式不对，回退到只用名字
                dataset_id = dataset_name

            
            # 提取性能指标 (按优先级尝试多个指标列)
            performance_score = None
            metric_name = None
            for col, m_name in PERF_METRICS:
                val = row.get(col)
                if pd.notna(val):
                    performance_score = val
                    metric_name = m_name
                    break

            if performance_score is None:
                continue  # 所有指标列为空则跳过
                
            # 配置字典
            configuration = {}
            
            # 2. 提取算法参数
            algo_prefix = f'classifier:{algo}:'
            for col in chunk.columns:
                if col.startswith(algo_prefix) and pd.notna(row[col]):
                    param_name = col[len(algo_prefix):]
                    val = row[col]
                    # 类型转换
                    if hasattr(val, 'item'):
                        val = val.item()
                    configuration[param_name] = val
            
            # 3. 提取预处理参数
            # 3.1 处理主要选项 (choice)
            for col, key in preproc_mapping.items():
                if col in row and pd.notna(row[col]):
                    val = row[col]
                    if hasattr(val, 'item'):
                        val = val.item()
                    configuration[key] = val
            
            # 3.2 处理子参数
            # 遍历所有列，查找符合预处理前缀的列
            for col in chunk.columns:
                # 跳过已经处理过的 choice 列
                if col in preproc_mapping:
                    continue
                
                for prefix, replacement in preproc_prefixes:
                    if col.startswith(prefix) and pd.notna(row[col]):
                        # 获取去除前缀后的部分
                        suffix = col[len(prefix):]
                        # 构造新的参数名
                        # 例如: rescaling:robust_scaler:q_max -> rescaling_robust_scaler_q_max
                        # 将冒号替换为下划线
                        new_key = replacement + suffix.replace(':', '_')
                        
                        val = row[col]
                        if hasattr(val, 'item'):
                            val = val.item()
                        configuration[new_key] = val
                        break # 匹配到一个前缀后就跳出
            
            # 去重逻辑
            # 将配置转换为可哈希的字符串 (排序键以确保一致性)
            config_str = json.dumps(configuration, sort_keys=True)
            # 创建唯一签名 (dataset_id, algorithm, config_str, performance_score)
            signature = (dataset_id, algo, config_str, performance_score)
            
            if signature in seen_records:
                continue
                
            seen_records.add(signature)

            # 构建最终记录
            record = {
                "algorithm": algo,
                "configuration": configuration,
                "performance_score": performance_score,
                "metric": metric_name,
                "task_type": infer_task_type(metric_name),
                "dataset_id": dataset_id
            }
            results.append(record)
            count += 1
            
        if LIMIT and count >= LIMIT:
            print(f"Reached limit of {LIMIT} records.")
            break
    
    print(f"Extracted {len(results)} records. Saving to {output_file}...")
    
    # 保存为 JSON 文件
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=4)

    print("Done.")

except Exception as e:
    print(f"An error occurred: {e}")
