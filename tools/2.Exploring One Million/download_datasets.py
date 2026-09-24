import openml
import os
import json
import pandas as pd

# 配置路径
JSON_PATH = r"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/2.Exploring One Million/data/ExploringOneMillionNoFeatureProcessing.json"
OUTPUT_DIR = r"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/2.Exploring One Million/data"
CACHE_DIR = os.path.join(os.path.dirname(OUTPUT_DIR), "openml_cache")

# 确保输出目录存在
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# 配置OpenML缓存
openml.config.set_root_cache_directory(CACHE_DIR)

newDatasetsName={

}

def get_unique_dataset_ids(json_path):
    """从JSON知识库中提取唯一的数据集ID"""
    print(f"Reading knowledge base from: {json_path}")
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        # 提取dataset_id，格式如 "dataset_40985" -> 40985
        # 或者新格式 "Name_ID" -> ID
        dataset_ids = set()
        for record in data:
            if 'dataset_id' in record:
                # 尝试解析ID
                try:
                    raw_id = record['dataset_id']
                    
                    # 兼容处理: 如果已经是 Name_ID 格式 (例如 tamilnadu-electricity_40985)
                    if '_' in raw_id and raw_id.split('_')[-1].isdigit():
                         did = int(raw_id.split('_')[-1])
                         dataset_ids.add(did)
                    # 处理旧格式: dataset_40985
                    elif raw_id.startswith('dataset_'):
                        did = int(raw_id.split('_')[1])
                        dataset_ids.add(did)
                    else:
                        print(f"Warning: Unexpected dataset ID format: {raw_id}")
                except Exception as e:
                    print(f"Error parsing dataset ID {record.get('dataset_id')}: {e}")
        
        print(f"Found {len(dataset_ids)} unique datasets.")
        return sorted(list(dataset_ids))
    except Exception as e:
        print(f"Failed to read JSON file: {e}")
        return []

def download_and_save_dataset(dataset_id):
    """根据ID从OpenML下载数据集并保存为CSV"""


    print(f"Downloading dataset ID: {dataset_id}...")
    try:
        # 获取数据集信息
        dataset = openml.datasets.get_dataset(dataset_id, download_data=True)
        newName = dataset.name  # 官方的数据集名称

        # 记录官方名称情况# newDatasetsName
        newDatasetsName[f"dataset_{dataset_id}"]=newName
        
        # 获取数据 (DataFrame格式)
        X, y, categorical_indicator, attribute_names = dataset.get_data(
            target=dataset.default_target_attribute,
            dataset_format='dataframe'
        )

        # 修改为 Name_ID 格式
        output_file = os.path.join(OUTPUT_DIR, f"{newName}_{dataset_id}.csv")
        if os.path.exists(output_file):
            print(f"Dataset {dataset_id} already exists at {output_file}. Skipping.")
            return

        # 合并特征和标签
        df = X.copy()
        if y is not None:
            # 确保标签列名不冲突
            target_name = dataset.default_target_attribute
            if target_name in df.columns:
                 # 如果冲突，重命名标签列（虽然少见）
                 target_name = f"{target_name}_target"
            df[target_name] = y
        
        # 保存为CSV
        df.to_csv(output_file, index=False)
        print(f"Successfully saved dataset {dataset_id} ({dataset.name}) to {output_file}\n")
        
    except Exception as e:
        print(f"####Error downloading dataset {dataset_id}: {e}###\n")

def main():
    # 1. 获取所有需要下载的数据集ID
    ids = get_unique_dataset_ids(JSON_PATH)

    if not ids:
        print("No datasets to download.")
        return

    print(f"Target datasets: {ids}  len:{len(ids)}")
    
    # 2. 依次下载
    total = len(ids)
    for i, did in enumerate(ids):
        print(f"[{i+1}/{total}] Processing dataset {did}...")
        download_and_save_dataset(did)

    print("\nAll tasks completed.")

if __name__ == "__main__":
    main()
    print(newDatasetsName)


#
# {'dataset_40985': 'tamilnadu-electricity', 'dataset_1501': 'semeion', 'dataset_1479': 'hill-valley', 'dataset_1530': 'volcanoes-a4', 'dataset_40680': 'mofn-3-7-10', 'dataset_1480': 'ilpd', 'dataset_151': 'electricity', 'dataset_1528': 'volcanoes-a2', 'dataset_311': 'oil_spill', 'dataset_949': 'arsenic-female-bladder', 'dataset_934': 'socmob', 'dataset_40691': 'wine-quality-red', 'dataset_1532': 'volcanoes-b2', 'dataset_1146': 'OVA_Prostate', 'dataset_742': 'fri_c4_500_100', 'dataset_886': 'no2', 'dataset_728': 'analcatdata_supreme', 'dataset_737': 'space_ga', 'dataset_1553': 'autoUniv-au7-700', 'dataset_1053': 'jm1', 'dataset_40704': 'Titanic', 'dataset_1116': 'musk', 'dataset_37': 'diabetes', 'dataset_837': 'fri_c1_1000_50', 'dataset_40705': 'tokyo1', 'dataset_6': 'letter', 'dataset_937': 'fri_c3_500_50', 'dataset_841': 'stock', 'dataset_1536': 'volcanoes-b6', 'dataset_60': 'waveform-5000', 'dataset_950': 'arsenic-female-lung', 'dataset_1471': 'eeg-eye-state', 'dataset_30': 'page-blocks', 'dataset_735': 'cpu_small', 'dataset_839': 'kdd_el_nino-small', 'dataset_4134': 'Bioresponse', 'dataset_182': 'satimage', 'dataset_40927': 'CIFAR_10', 'dataset_470': 'profb', 'dataset_41988': 'GTSRB-HOG02', 'dataset_41146': 'sylvine', 'dataset_41150': 'MiniBooNE', 'dataset_826': 'sensory', 'dataset_41163': 'dilbert', 'dataset_11': 'balance-scale', 'dataset_1538': 'volcanoes-d1', 'dataset_41145': 'philippine', 'dataset_930': 'colleges_usnews', 'dataset_1068': 'pc1', 'dataset_757': 'meta', 'dataset_1466': 'cardiotocography', 'dataset_1044': 'eye_movements', 'dataset_42': 'soybean', 'dataset_1502': 'skin-segmentation', 'dataset_40648': 'GAMETES_Epistasis_3-Way_20atts_0.2H_EDM-1_1', 'dataset_1063': 'kc2', 'dataset_41084': 'UMIST_Faces_Cropped', 'dataset_1462': 'banknote-authentication', 'dataset_1478': 'har', 'dataset_44': 'spambase', 'dataset_23380': 'cjs', 'dataset_40693': 'xd6', 'dataset_871': 'pollen', 'dataset_1056': 'mc1', 'dataset_951': 'arsenic-male-lung', 'dataset_1503': 'spoken-arabic-digit', 'dataset_734': 'ailerons', 'dataset_1120': 'MagicTelescope', 'dataset_40646': 'GAMETES_Epistasis_2-Way_20atts_0.1H_EDM-1_1', 'dataset_1459': 'artificial-characters', 'dataset_181': 'yeast', 'dataset_1481': 'kr-vs-k', 'dataset_185': 'baseball', 'dataset_1496': 'ringnorm', 'dataset_300': 'isolet', 'dataset_799': 'fri_c0_1000_5', 'dataset_451': 'irish', 'dataset_1128': 'OVA_Breast', 'dataset_40900': 'Satellite', 'dataset_40677': 'led24', 'dataset_40923': 'Devnagari-Script', 'dataset_40706': 'parity5_plus_5', 'dataset_188': 'eucalyptus', 'dataset_469': 'analcatdata_dmft', 'dataset_1457': 'amazon-commerce-reviews', 'dataset_940': 'water-treatment', 'dataset_947': 'arsenic-male-bladder', 'dataset_1142': 'OVA_Endometrium', 'dataset_923': 'visualizing_soil', 'dataset_40496': 'LED-display-domain-7digit', 'dataset_40668': 'connect-4', 'dataset_1069': 'pc2', 'dataset_24': 'mushroom', 'dataset_722': 'pol', 'dataset_40649': 'GAMETES_Heterogeneity_20atts_1600_Het_0.4_0.2_50_EDM-2_001', 'dataset_1542': 'volcanoes-e1', 'dataset_41986': 'GTSRB-HOG01', 'dataset_881': 'mv', 'dataset_41144': 'madeline', 'dataset_981': 'kdd_internet_usage', 'dataset_41082': 'USPS', 'dataset_41162': 'kick', 'dataset_727': '2dplanes', 'dataset_833': 'bank32nh', 'dataset_41982': 'Kuzushiji-MNIST', 'dataset_920': 'fri_c2_500_50', 'dataset_725': 'bank8FM', 'dataset_1590': 'adult', 'dataset_40994': 'climate-model-simulation-crashes', 'dataset_307': 'vowel', 'dataset_41972': 'Indian_pines', 'dataset_1483': 'ldpa', 'dataset_1510': 'wdbc', 'dataset_4534': 'PhishingWebsites', 'dataset_1130': 'OVA_Lung', 'dataset_40922': 'Run_or_walk_information', 'dataset_57': 'hypothyroid', 'dataset_310': 'mammography', 'dataset_40672': 'fars', 'dataset_184': 'kropt', 'dataset_1507': 'twonorm', 'dataset_1046': 'mozilla4', 'dataset_1494': 'qsar-biodeg', 'dataset_715': 'fri_c3_1000_25', 'dataset_46': 'splice', 'dataset_41990': 'GTSRB-HueHist', 'dataset_1134': 'OVA_Kidney', 'dataset_40701': 'churn', 'dataset_40966': 'MiceProtein', 'dataset_770': 'strikes', 'dataset_6332': 'cylinder-bands', 'dataset_41989': 'GTSRB-HOG03', 'dataset_2': 'anneal', 'dataset_1529': 'volcanoes-a3', 'dataset_40983': 'wilt', 'dataset_40536': 'SpeedDating', 'dataset_40499': 'texture', 'dataset_333': 'monks-problems-1', 'dataset_752': 'puma32H', 'dataset_761': 'cpu_act', 'dataset_1541': 'volcanoes-d4', 'dataset_375': 'JapaneseVowels', 'dataset_750': 'pm10', 'dataset_802': 'pbcseq', 'dataset_901': 'fried', 'dataset_1487': 'ozone-level-8hr', 'dataset_825': 'boston_corrected', 'dataset_15': 'breast-w', 'dataset_23381': 'dresses-sales', 'dataset_40670': 'dna', 'dataset_334': 'monks-problems-2', 'dataset_1491': 'one-hundred-plants-margin', 'dataset_1233': 'eating', 'dataset_40647': 'GAMETES_Epistasis_2-Way_20atts_0.4H_EDM-1_1', 'dataset_40982': 'steel-plates-fault', 'dataset_40650': 'GAMETES_Heterogeneity_20atts_1600_Het_0.4_0.2_75_EDM-2_001', 'dataset_458': 'analcatdata_authorship', 'dataset_847': 'wind', 'dataset_40978': 'Internet-Advertisements', 'dataset_42206': 'porto-seguro', 'dataset_32': 'pendigits', 'dataset_40971': 'collins', 'dataset_1547': 'autoUniv-au1-1000', 'dataset_819': 'delta_elevators', 'dataset_155': 'pokerhand', 'dataset_772': 'quake', 'dataset_1535': 'volcanoes-b5', 'dataset_554': 'mnist_784', 'dataset_42343': 'KDD98', 'dataset_23': 'cmc', 'dataset_846': 'elevators', 'dataset_335': 'monks-problems-3', 'dataset_1475': 'first-order-theorem-proving', 'dataset_42345': 'Traffic_violations', 'dataset_41147': 'albert', 'dataset_279': 'meta_stream_intervals.arff', 'dataset_803': 'delta_ailerons', 'dataset_903': 'fri_c2_1000_25', 'dataset_936': 'fri_c3_500_10', 'dataset_1039': 'hiva_agnostic', 'dataset_1049': 'pc4', 'dataset_40498': 'wine-quality-white', 'dataset_1485': 'madelon', 'dataset_740': 'fri_c3_1000_10', 'dataset_4538': 'GesturePhaseSegmentationProcessed', 'dataset_717': 'rmftsa_ladata', 'dataset_821': 'house_16H', 'dataset_4541': 'Diabetes130US', 'dataset_42193': 'compas-two-years', 'dataset_41671': 'microaggregation2', 'dataset_897': 'colleges_aaup', 'dataset_884': 'fri_c0_500_5', 'dataset_1531': 'volcanoes-b1', 'dataset_28': 'optdigits', 'dataset_1509': 'walking-activity', 'dataset_40645': 'GAMETES_Epistasis_2-Way_1000atts_0.4H_EDM-1_EDM-1_1', 'dataset_50': 'tic-tac-toe', 'dataset_377': 'synthetic_control', 'dataset_807': 'kin8nm', 'dataset_1166': 'OVA_Ovary', 'dataset_1050': 'pc3', 'dataset_823': 'houses', 'dataset_41160': 'rl', 'dataset_26': 'nursery', 'dataset_1549': 'autoUniv-au6-750', 'dataset_1515': 'micro-mass', 'dataset_41991': 'Kuzushiji-49', 'dataset_816': 'puma8NH', 'dataset_1497': 'wall-robot-navigation', 'dataset_1552': 'autoUniv-au7-1100', 'dataset_1161': 'OVA_Colon'}