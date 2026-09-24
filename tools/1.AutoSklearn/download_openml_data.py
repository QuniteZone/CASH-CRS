import openml
import os
import pandas as pd
import sys
import shutil

# List of datasets from the user's request
DATASETS = [
    'twonorm',
    'run_or_walk_information', 
    'strikes', 
    'diabetes130us', 
    'isolet', 
    'bachchoralharmony', 
    'porto-seguro', 'hiva_agnostic', 'ova_colon', 'volcanoes-e1', 'volcanoes-a2', 'kdd_el_nino-small', 'letter', 'quake', 'volcanoes-a4', 'musk', 'monks-problems-3', 'skin-segmentation', 'optdigits', 'breast-w', 'ova_endometrium', 'ailerons', 'sensory', 'ova_ovary', 'wall-robot-navigation', 'har', 'kr-vs-k', 'wind', 'socmob', 'oil_spill', 'vowel', 'hill-valley', 'colleges_usnews', '2dplanes', 'wine-quality-red', 'kuzushiji-mnist', 'kick', 'microaggregation2', 'bank8fm', 'elevators', 'umist_faces_cropped', 'satimage', 'monks-problems-1', 'arsenic-female-lung', 'rmftsa_ladata', 'visualizing_soil', 'wine-quality-white', 'cpu_small', 'one-hundred-plants-margin', 'house_16h', 'ozone-level-8hr', 'analcatdata_supreme', 'no2', 'ova_breast', 'cylinder-bands', 'wilt', 'pc3', 'volcanoes-b1', 'gtsrb-huehist', 'miceprotein', 'collins', 'internet-advertisements', 'walking-activity', 'houses', 'waveform-5000', 'electricity', 'spoken-arabic-digit', 'kin8nm', 'dna', 'eeg-eye-state', 'artificial-characters', 'volcanoes-d1', 'speeddating', 'mofn-3-7-10', 'arsenic-male-bladder', 'pc1', 'mozilla4', 'bioresponse', 'meta_stream_intervals.arff', 'gtsrb-hog01', 'puma8nh', 'satellite', 'volcanoes-b5', 'mc1', 'profb', 'diabetes', 'autouniv-au1-1000', 'gametes_epistasis_2-way_20atts_0.4h_edm-1_1', 'pc2', 'mammography', 'steel-plates-fault', 'cardiotocography', 'kropt', 'magictelescope', 'usps', 'soybean', 'analcatdata_authorship', 'tamilnadu-electricity', 'arsenic-female-bladder', 'wdbc', 'pol', 'splice', 'phishingwebsites', 'synthetic_control', 'qsar-biodeg', 'gametes_epistasis_2-way_1000atts_0.4h_edm-1_edm-1_1', 'pc4', 'delta_ailerons', 'meta', 'jm1', 'gametes_heterogeneity_20atts_1600_het_0.4_0.2_50_edm-2_001', 'rl', 'baseball', 'first-order-theorem-proving', 'compas-two-years', 'tokyo1', 'kdd_internet_usage', 'spambase', 'fri_c3_500_50', 'ova_lung', 'churn'
]

newDatasetsName={

}

# Output directory
OUTPUT_DIR = r"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/1.AutoSklearn/data"
CACHE_DIR = os.path.join(os.path.dirname(OUTPUT_DIR), "openml_cache")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)
openml.config.set_root_cache_directory(CACHE_DIR)

def download_dataset_by_name(name):
    """
    根据数据集名称，从OpenML下载数据集。

    参数:
    name (str): 数据集名称

    返回:
    openml.datasets.OpenMLDataset对象，包含数据集及相关信息
    """
    # 搜索数据集，返回满足条件的数据集列表（OpenML中可能有重名的）
    datasets = openml.datasets.list_datasets(output_format='dataframe')
    matched = datasets[datasets['name'].str.lower() == name.lower()]# 在数据集中匹配名称（不区分大小写）
    if matched.empty:
        raise ValueError(f"没有找到名称为 '{name}' 的数据集")

    # 选择第一个匹配的数据集ID
    dataset_id = int(matched.iloc[0]['did'])

    print(f"找到数据集 '{name}'，ID: {dataset_id}，开始下载...")
    dataset = openml.datasets.get_dataset(dataset_id)# 下载数据集
    newName = dataset.name  # 官方的数据集名称

    return dataset,newName

def download_dataset(name):

    dataset,newName = download_dataset_by_name(name)
    if newDatasetsName[name]!=newName:
        print(f"数据集名称不一致，原名称：{name}，新名称：{newName}")
        newDatasetsName[name]=newName

    # 载入数据部分，明确指定返回dataframe格式
    X, y, _, _ = dataset.get_data(
        target=dataset.default_target_attribute,
        dataset_format='dataframe'
    )

    data = X.copy()
    data[dataset.default_target_attribute] = y

    # Save to CSV
    # Modified: Use Name_ID format
    dataset_id = dataset.dataset_id
    output_path = os.path.join(OUTPUT_DIR, f"{newName}_{dataset_id}.csv")
    data.to_csv(output_path, index=False)
    print(f"数据集 '{name}  （{data.shape}）' 下载完成，保存成功为: {newName}_{dataset_id}.csv \n")


def main():
    print(f"Starting download of {len(DATASETS)} datasets...")
    for name in DATASETS:
        # Check if already exists (check for any file starting with name_)
        # Modified logic: Check for partial match since ID is unknown until download (or we could list files)
        # For simplicity, we proceed to download_dataset_by_name which gets the ID
        
        try:
            newDatasetsName[name]=name
            download_dataset(name)
        except Exception as e:
            print(f"Failed to download {name}: {e}")

if __name__ == "__main__":
    main()
    print(newDatasetsName)


#下面为newDatasetsName的输出结果，已经注释掉
# {'twonorm': 'twonorm', 'run_or_walk_information': 'Run_or_walk_information', 'strikes': 'strikes', 'diabetes130us': 'Diabetes130US', 'isolet': 'isolet', 'bachchoralharmony': 'BachChoralHarmony', 'porto-seguro': 'porto-seguro', 'hiva_agnostic': 'hiva_agnostic', 'ova_colon': 'OVA_Colon', 'volcanoes-e1': 'volcanoes-e1', 'volcanoes-a2': 'volcanoes-a2', 'kdd_el_nino-small': 'kdd_el_nino-small', 'letter': 'letter', 'quake': 'quake', 'volcanoes-a4': 'volcanoes-a4', 'musk': 'musk', 'monks-problems-3': 'monks-problems-3', 'skin-segmentation': 'skin-segmentation', 'optdigits': 'optdigits', 'breast-w': 'breast-w', 'ova_endometrium': 'OVA_Endometrium', 'ailerons': 'Ailerons', 'sensory': 'sensory', 'ova_ovary': 'OVA_Ovary', 'wall-robot-navigation': 'wall-robot-navigation', 'har': 'har', 'kr-vs-k': 'kr-vs-k', 'wind': 'wind', 'socmob': 'socmob', 'oil_spill': 'oil_spill', 'vowel': 'vowel', 'hill-valley': 'hill-valley', 'colleges_usnews': 'colleges_usnews', '2dplanes': '2dplanes', 'wine-quality-red': 'wine-quality-red', 'kuzushiji-mnist': 'Kuzushiji-MNIST', 'kick': 'kick', 'microaggregation2': 'microaggregation2', 'bank8fm': 'bank8FM', 'elevators': 'elevators', 'umist_faces_cropped': 'UMIST_Faces_Cropped', 'satimage': 'satimage', 'monks-problems-1': 'monks-problems-1', 'arsenic-female-lung': 'arsenic-female-lung', 'rmftsa_ladata': 'rmftsa_ladata', 'visualizing_soil': 'visualizing_soil', 'wine-quality-white': 'wine-quality-white', 'cpu_small': 'cpu_small', 'one-hundred-plants-margin': 'one-hundred-plants-margin', 'house_16h': 'house_16H', 'ozone-level-8hr': 'ozone-level-8hr', 'analcatdata_supreme': 'analcatdata_supreme', 'no2': 'no2', 'ova_breast': 'OVA_Breast', 'cylinder-bands': 'cylinder-bands', 'wilt': 'wilt', 'pc3': 'pc3', 'volcanoes-b1': 'volcanoes-b1', 'gtsrb-huehist': 'GTSRB-HueHist', 'miceprotein': 'MiceProtein', 'collins': 'collins', 'internet-advertisements': 'Internet-Advertisements', 'walking-activity': 'walking-activity', 'houses': 'houses', 'waveform-5000': 'waveform-5000', 'electricity': 'electricity', 'spoken-arabic-digit': 'spoken-arabic-digit', 'kin8nm': 'kin8nm', 'dna': 'dna', 'eeg-eye-state': 'eeg-eye-state', 'artificial-characters': 'artificial-characters', 'volcanoes-d1': 'volcanoes-d1', 'speeddating': 'SpeedDating', 'mofn-3-7-10': 'mofn-3-7-10', 'arsenic-male-bladder': 'arsenic-male-bladder', 'pc1': 'pc1', 'mozilla4': 'mozilla4', 'bioresponse': 'Bioresponse', 'meta_stream_intervals.arff': 'meta_stream_intervals.arff', 'gtsrb-hog01': 'GTSRB-HOG01', 'puma8nh': 'puma8NH', 'satellite': 'Satellite', 'volcanoes-b5': 'volcanoes-b5', 'mc1': 'mc1', 'profb': 'profb', 'diabetes': 'diabetes', 'autouniv-au1-1000': 'autoUniv-au1-1000', 'gametes_epistasis_2-way_20atts_0.4h_edm-1_1': 'GAMETES_Epistasis_2-Way_20atts_0.4H_EDM-1_1', 'pc2': 'pc2', 'mammography': 'mammography', 'steel-plates-fault': 'steel-plates-fault', 'cardiotocography': 'cardiotocography', 'kropt': 'kropt', 'magictelescope': 'MagicTelescope', 'usps': 'USPS', 'soybean': 'soybean', 'analcatdata_authorship': 'analcatdata_authorship', 'tamilnadu-electricity': 'tamilnadu-electricity', 'arsenic-female-bladder': 'arsenic-female-bladder', 'wdbc': 'wdbc', 'pol': 'pol', 'splice': 'splice', 'phishingwebsites': 'PhishingWebsites', 'synthetic_control': 'synthetic_control', 'qsar-biodeg': 'qsar-biodeg', 'gametes_epistasis_2-way_1000atts_0.4h_edm-1_edm-1_1': 'GAMETES_Epistasis_2-Way_1000atts_0.4H_EDM-1_EDM-1_1', 'pc4': 'pc4', 'delta_ailerons': 'delta_ailerons', 'meta': 'meta', 'jm1': 'jm1', 'gametes_heterogeneity_20atts_1600_het_0.4_0.2_50_edm-2_001': 'GAMETES_Heterogeneity_20atts_1600_Het_0.4_0.2_50_EDM-2_001', 'rl': 'rl', 'baseball': 'baseball', 'first-order-theorem-proving': 'first-order-theorem-proving', 'compas-two-years': 'compas-two-years', 'tokyo1': 'tokyo1', 'kdd_internet_usage': 'kdd_internet_usage', 'spambase': 'spambase', 'fri_c3_500_50': 'fri_c3_500_50', 'ova_lung': 'OVA_Lung', 'churn': 'churn'}





