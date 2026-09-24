import json
import os
import sys

# Ensure current directory is in sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

import extract_cash_data
import filter_cash_data


newDatasetsName={
    'twonorm': 'twonorm', 'run_or_walk_information': 'Run_or_walk_information', 'strikes': 'strikes', 'diabetes130us': 'Diabetes130US', 'isolet': 'isolet', 'bachchoralharmony': 'BachChoralHarmony', 'porto-seguro': 'porto-seguro', 'hiva_agnostic': 'hiva_agnostic', 'ova_colon': 'OVA_Colon', 'volcanoes-e1': 'volcanoes-e1', 'volcanoes-a2': 'volcanoes-a2', 'kdd_el_nino-small': 'kdd_el_nino-small', 'letter': 'letter', 'quake': 'quake', 'volcanoes-a4': 'volcanoes-a4', 'musk': 'musk', 'monks-problems-3': 'monks-problems-3', 'skin-segmentation': 'skin-segmentation', 'optdigits': 'optdigits', 'breast-w': 'breast-w', 'ova_endometrium': 'OVA_Endometrium', 'ailerons': 'Ailerons', 'sensory': 'sensory', 'ova_ovary': 'OVA_Ovary', 'wall-robot-navigation': 'wall-robot-navigation', 'har': 'har', 'kr-vs-k': 'kr-vs-k', 'wind': 'wind', 'socmob': 'socmob', 'oil_spill': 'oil_spill', 'vowel': 'vowel', 'hill-valley': 'hill-valley', 'colleges_usnews': 'colleges_usnews', '2dplanes': '2dplanes', 'wine-quality-red': 'wine-quality-red', 'kuzushiji-mnist': 'Kuzushiji-MNIST', 'kick': 'kick', 'microaggregation2': 'microaggregation2', 'bank8fm': 'bank8FM', 'elevators': 'elevators', 'umist_faces_cropped': 'UMIST_Faces_Cropped', 'satimage': 'satimage', 'monks-problems-1': 'monks-problems-1', 'arsenic-female-lung': 'arsenic-female-lung', 'rmftsa_ladata': 'rmftsa_ladata', 'visualizing_soil': 'visualizing_soil', 'wine-quality-white': 'wine-quality-white', 'cpu_small': 'cpu_small', 'one-hundred-plants-margin': 'one-hundred-plants-margin', 'house_16h': 'house_16H', 'ozone-level-8hr': 'ozone-level-8hr', 'analcatdata_supreme': 'analcatdata_supreme', 'no2': 'no2', 'ova_breast': 'OVA_Breast', 'cylinder-bands': 'cylinder-bands', 'wilt': 'wilt', 'pc3': 'pc3', 'volcanoes-b1': 'volcanoes-b1', 'gtsrb-huehist': 'GTSRB-HueHist', 'miceprotein': 'MiceProtein', 'collins': 'collins', 'internet-advertisements': 'Internet-Advertisements', 'walking-activity': 'walking-activity', 'houses': 'houses', 'waveform-5000': 'waveform-5000', 'electricity': 'electricity', 'spoken-arabic-digit': 'spoken-arabic-digit', 'kin8nm': 'kin8nm', 'dna': 'dna', 'eeg-eye-state': 'eeg-eye-state', 'artificial-characters': 'artificial-characters', 'volcanoes-d1': 'volcanoes-d1', 'speeddating': 'SpeedDating', 'mofn-3-7-10': 'mofn-3-7-10', 'arsenic-male-bladder': 'arsenic-male-bladder', 'pc1': 'pc1', 'mozilla4': 'mozilla4', 'bioresponse': 'Bioresponse', 'meta_stream_intervals.arff': 'meta_stream_intervals.arff', 'gtsrb-hog01': 'GTSRB-HOG01', 'puma8nh': 'puma8NH', 'satellite': 'Satellite', 'volcanoes-b5': 'volcanoes-b5', 'mc1': 'mc1', 'profb': 'profb', 'diabetes': 'diabetes', 'autouniv-au1-1000': 'autoUniv-au1-1000', 'gametes_epistasis_2-way_20atts_0.4h_edm-1_1': 'GAMETES_Epistasis_2-Way_20atts_0.4H_EDM-1_1', 'pc2': 'pc2', 'mammography': 'mammography', 'steel-plates-fault': 'steel-plates-fault', 'cardiotocography': 'cardiotocography', 'kropt': 'kropt', 'magictelescope': 'MagicTelescope', 'usps': 'USPS', 'soybean': 'soybean', 'analcatdata_authorship': 'analcatdata_authorship', 'tamilnadu-electricity': 'tamilnadu-electricity', 'arsenic-female-bladder': 'arsenic-female-bladder', 'wdbc': 'wdbc', 'pol': 'pol', 'splice': 'splice', 'phishingwebsites': 'PhishingWebsites', 'synthetic_control': 'synthetic_control', 'qsar-biodeg': 'qsar-biodeg', 'gametes_epistasis_2-way_1000atts_0.4h_edm-1_edm-1_1': 'GAMETES_Epistasis_2-Way_1000atts_0.4H_EDM-1_EDM-1_1', 'pc4': 'pc4', 'delta_ailerons': 'delta_ailerons', 'meta': 'meta', 'jm1': 'jm1', 'gametes_heterogeneity_20atts_1600_het_0.4_0.2_50_edm-2_001': 'GAMETES_Heterogeneity_20atts_1600_Het_0.4_0.2_50_EDM-2_001', 'rl': 'rl', 'baseball': 'baseball', 'first-order-theorem-proving': 'first-order-theorem-proving', 'compas-two-years': 'compas-two-years', 'tokyo1': 'tokyo1', 'kdd_internet_usage': 'kdd_internet_usage', 'spambase': 'spambase', 'fri_c3_500_50': 'fri_c3_500_50', 'ova_lung': 'OVA_Lung', 'churn': 'churn'}


def main():
    print("==========================================")
    print("Step 1: Extracting CASH Data from Auto-sklearn Source")
    print("==========================================")
    try:
        # Check if the extraction function exists and is callable
        if hasattr(extract_cash_data, 'analyze_and_extract'):
            extract_cash_data.analyze_and_extract()
        else:
            print("Error: 'analyze_and_extract' function not found in extract_cash_data.py")
            return
    except Exception as e:
        print(f"Error during extraction: {e}")
        import traceback
        traceback.print_exc()
        return

    print("\n==========================================")
    print("Step 2: Filtering and Formatting Data")
    print("==========================================")
    try:
        # Check if the filter function exists and is callable
        if hasattr(filter_cash_data, 'filter_data'):
            filter_cash_data.filter_data()
        else:
            print("Error: 'filter_data' function not found in filter_cash_data.py")
            return
    except Exception as e:
        print(f"Error during filtering: {e}")
        import traceback
        traceback.print_exc()
        return

    print("\n==========================================")
    print("All tasks completed successfully!")
    print("==========================================")


    print("==========================================")
    print("Step 3: 对得到的json文件中数据集的名称进行校验，以官方为标准进行校验")
    #newDatasetsName 这个是一个键值对形式，键和值如果不同，说明名称需要更换
    # 使用相对路径，避免硬编码
    Json_PATH = os.path.join(current_dir, "data", "AutoSklearnNoFeatureProcessing.json")
    
    if os.path.exists(Json_PATH):
        with open(Json_PATH, 'r') as f:
            data = json.load(f)
        
        count_replaced = 0
        for i,con in enumerate(data):
            oldDatasetName=con['dataset_id'] #旧的名称
            # 增加对键是否存在的检查，防止KeyError
            if oldDatasetName in newDatasetsName:
                dataset_name = newDatasetsName[oldDatasetName]
                
                # 尝试去 OpenML Cache 查找 ID
                # 这是一个hack，但比重写 extract_cash_data 简单
                # 假设 extract_cash_data 生成的 JSON 只有名字，我们在这里补充 ID
                
                # 遍历 openml_cache 寻找匹配的名字
                cache_dir = os.path.join(current_dir, "openml_cache", "org", "openml", "www", "datasets")
                dataset_id_found = None
                
                if os.path.exists(cache_dir):
                    import xml.etree.ElementTree as ET
                    for did in os.listdir(cache_dir):
                        if did.isdigit() and os.path.isdir(os.path.join(cache_dir, did)):
                            try:
                                tree = ET.parse(os.path.join(cache_dir, did, "description.xml"))
                                root = tree.getroot()
                                ns = {'oml': 'http://openml.org/openml'}
                                name_in_xml = root.find('oml:name', ns).text
                                if name_in_xml == dataset_name:
                                    dataset_id_found = did
                                    break
                            except:
                                pass
                
                if dataset_id_found:
                    con['dataset_id'] = f"{dataset_name}_{dataset_id_found}"
                    count_replaced += 1
                elif newDatasetsName[oldDatasetName] != oldDatasetName: #如果新的名称和旧的名称不同，说明需要更换，则json中的名称需要进行替换
                    con['dataset_id'] = newDatasetsName[oldDatasetName]
                    count_replaced += 1
        
        if count_replaced > 0:
            with open(Json_PATH, 'w') as f:
                json.dump(data, f, indent=4)
            print(f"已更新 {count_replaced} 个数据集名称。")
        else:
            print("没有需要更新的数据集名称。")
    else:
        print(f"Warning: JSON file not found at {Json_PATH}")

if __name__ == "__main__":
    main()
