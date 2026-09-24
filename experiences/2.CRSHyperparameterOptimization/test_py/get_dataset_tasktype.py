"""
共 42 个待分析数据集:

    BachChoralHarmony_4552.csv                          CSV:     regression  OpenML: classification
    Breast_Cancer_Wisconsin_46591.csv                   CSV: classification  OpenML: regression
    Contraceptive-Method-Choice_43701.csv               CSV: classification  OpenML: N/A
    Devnagari-Script_40923.csv                          CSV:     regression  OpenML: classification
    GTSRB-HOG01_41986.csv                               CSV:     regression  OpenML: classification
    GTSRB-HOG02_41988.csv                               CSV:     regression  OpenML: classification
    GTSRB-HOG03_41989.csv                               CSV:     regression  OpenML: classification
    GTSRB-HueHist_41990.csv                             CSV:     regression  OpenML: classification
    KDDCup99_42746.csv                                  CSV:     regression  OpenML: classification
    KDDCup99_full_1110.csv                              CSV:     regression  OpenML: classification
    Kuzushiji-49_41991.csv                              CSV:     regression  OpenML: classification
    Pima-Indians-Diabetes-Dataset_43483.csv             CSV: classification  OpenML: regression
    UMIST_Faces_Cropped_41084.csv                       CSV:     regression  OpenML: classification
    amazon-commerce-reviews_1457.csv                    CSV:     regression  OpenML: classification
    analcatdata_supreme_504.csv                         CSV: classification  OpenML: regression
    appendicitis_1456.csv                               CSV: classification  OpenML: N/A
    arsenic-female-bladder_533.csv                      CSV: classification  OpenML: regression
    arsenic-female-lung_513.csv                         CSV: classification  OpenML: regression
    arsenic-male-bladder_482.csv                        CSV: classification  OpenML: regression
    cleveland_194.csv                                   CSV: classification  OpenML: regression
    coil2000_298.csv                                    CSV: classification  OpenML: regression
    collins_40971.csv                                   CSV:     regression  OpenML: classification
    connect-4_1591.csv                                  CSV: classification  OpenML: regression
    dionis_41167.csv                                    CSV:     regression  OpenML: classification
    helena_41169.csv                                    CSV:     regression  OpenML: classification
    hungarian_231.csv                                   CSV: classification  OpenML: regression
    isolet_300.csv                                      CSV:     regression  OpenML: classification
    letter_6.csv                                        CSV:     regression  OpenML: classification
    libras_move_299.csv                                 CSV: classification  OpenML: regression
    liver-disorders_8.csv                               CSV: classification  OpenML: regression
    micro-mass_1515.csv                                 CSV:     regression  OpenML: classification
    one-hundred-plants-margin_1491.csv                  CSV:     regression  OpenML: classification
    pol_201.csv                                         CSV: classification  OpenML: regression
    quake_209.csv                                       CSV: classification  OpenML: regression
    quake_550.csv                                       CSV: classification  OpenML: regression
    sensory_546.csv                                     CSV: classification  OpenML: regression
    sleep_205.csv                                       CSV: classification  OpenML: regression
    tamilnadu-electricity_40985.csv                     CSV:     regression  OpenML: classification
    titanic_42437.csv                                   CSV: classification  OpenML: regression
    walking-activity_1509.csv                           CSV:     regression  OpenML: classification
    wine_43259.csv                                      CSV:     regression  OpenML: N/A
    wine_quality_287.csv                                CSV: classification  OpenML: regression
"""

# 上述数据集有些问题，我需要人工进行审查判断其任务类型情况。

datasetsLists = [
  "BachChoralHarmony_4552",
  "Breast_Cancer_Wisconsin_46591",
  "Contraceptive-Method-Choice_43701",
  "Devnagari-Script_40923",
  "GTSRB-HOG01_41986",
  "GTSRB-HOG02_41988",
  "GTSRB-HOG03_41989",
  "GTSRB-HueHist_41990",
  "KDDCup99_42746",
  "KDDCup99_full_1110",
  "Kuzushiji-49_41991",
  "Pima-Indians-Diabetes-Dataset_43483",
  "UMIST_Faces_Cropped_41084",
  "amazon-commerce-reviews_1457",
  "analcatdata_supreme_504",
  "appendicitis_1456",
  "arsenic-female-bladder_533",
  "arsenic-female-lung_513",
  "arsenic-male-bladder_482",
  "cleveland_194",
  "coil2000_298",
  "collins_40971",
  "connect-4_1591",
  "dionis_41167",
  "helena_41169",
  "hungarian_231",
  "isolet_300",
  "letter_6",
  "libras_move_299",
  "liver-disorders_8",
  "micro-mass_1515",
  "one-hundred-plants-margin_1491",
  "pol_201",
  "quake_209",
  "quake_550",
  "sensory_546",
  "sleep_205",
  "tamilnadu-electricity_40985",
  "titanic_42437",
  "walking-activity_1509",
  "wine_43259",
  "wine_quality_287",
]


import pandas as pd
import os

# ===================================================================
# 核心函数：get_datasets_taskType
# 使用方式：
#   result = get_datasets_taskType("BachChoralHarmony_4552", "/path/to/data")
#   返回 dict 包含 file_name, verdict, verdict_reason, 以及详细诊断信息
# ===================================================================

def get_datasets_taskType(dataset_name, dataset_path):
    """
    综合分析数据集的任务类型。

    结合 OpenML 元数据（NumberOfClasses、特征类型）和 CSV 实际数据，
    给出最终的任务类型裁决。

    Parameters
    ----------
    dataset_name : str
        数据集名称，例如 "BachChoralHarmony_4552"（最后数字为 OpenML ID）
    dataset_path : str
        CSV 文件所在目录路径

    Returns
    -------
    dict
        file_name       : 数据集名称
        task_type       : OpenML 判定的任务类型
        verdict         : 最终裁决（classification / regression / unknown）
        verdict_reason  : 裁决理由
        target_col      : OpenML 目标列名
        csv_target_col  : 实际使用的 CSV 目标列
        csv_unique      : 目标列唯一值数
        csv_dtype       : 目标列数据类型
        num_classes     : OpenML 的 NumberOfClasses
        target_feature_type : OpenML 目标特征类型（nominal/numeric）
    """
    import warnings
    warnings.filterwarnings("ignore")
    from openml import datasets

    # --- 第一步：获取 OpenML 元数据 ---
    datasetID = int(dataset_name.split("_")[-1])
    dataset = datasets.get_dataset(datasetID)

    target_col = dataset.default_target_attribute
    qualities = dataset.qualities or {}
    num_classes = qualities.get("NumberOfClasses")

    target_feature_type = None
    if target_col and dataset.features:
        for feat in dataset.features.values():
            if feat.name == target_col:
                target_feature_type = feat.data_type
                break

    # 判定 OpenML 任务类型
    if num_classes is not None and num_classes > 0:
        task_type = "classification"
    elif num_classes is not None and num_classes == 0:
        task_type = "regression"
    else:
        task_type = "unknown"
        if target_col:
            if dataset.features:
                for feat in dataset.features.values():
                    if feat.name == target_col:
                        task_type = "classification" if feat.data_type == "nominal" else "regression"
                        break
        if task_type == "unknown" and dataset.features:
            feat_list = list(dataset.features.values())
            nominal_feats = [f for f in feat_list if f.data_type == "nominal"]
            if len(nominal_feats) == 1:
                task_type = "classification"
            elif len(nominal_feats) == 0:
                task_type = "regression"
        if task_type == "unknown":
            task_type = "regression"  # 兜底

    # --- 第二步：读取 CSV 数据分析 ---
    filepath = os.path.join(dataset_path, dataset_name + ".csv")
    csv_unique = None
    csv_dtype = None
    csv_target_col = None

    if os.path.exists(filepath):
        try:
            df = pd.read_csv(filepath, nrows=50000)
            if df.shape[1] >= 2:
                col_name = target_col if (target_col and target_col in df.columns) else df.columns[-1]
                col_data = df[col_name]
                csv_unique = int(col_data.nunique())
                csv_dtype = col_data.dtype.name
                csv_target_col = col_name
        except Exception:
            pass

    # --- 第三步：综合裁决 ---
    # 规则链，优先匹配上面的规则
    if not csv_unique:
        verdict, reason = task_type, "仅OpenML(CSV不可读)"
    elif not target_col and csv_dtype == "object" and csv_unique > 100:
        verdict, reason = "unknown", "目标列不明(fallback列高基数文本)"
    elif task_type == "classification" and target_feature_type == "nominal":
        verdict, reason = "classification", "OpenML(nominal特征)"
    elif num_classes is not None and num_classes > 0:
        verdict, reason = "classification", "OpenML(NumberOfClasses>0)"
    elif csv_dtype == "object":
        verdict, reason = "classification", "CSV(字符串目标列)"
    elif csv_unique <= 3 and task_type == "regression":
        verdict, reason = "classification", "CSV(唯一值≤3,OpenML误标记)"
    elif csv_unique >= 100:
        verdict, reason = "regression", "CSV(高基数)"
    elif task_type == "regression":
        verdict, reason = "regression", "OpenML"
    else:
        verdict, reason = task_type, "默认推断"

    return {
        "file_name": dataset_name,
        "task_type": task_type,
        "verdict": verdict,
        "verdict_reason": reason,
        "target_col": target_col,
        "csv_target_col": csv_target_col,
        "csv_unique": csv_unique,
        "csv_dtype": csv_dtype,
        "num_classes": num_classes,
        "target_feature_type": target_feature_type,
    }


# ===================================================================
# 脚本入口（批量处理 datasetsLists 并打印汇总）
# ===================================================================

def main():
    DATA_DIR = "/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/DATA/SourceDatasets"
    results = []

    for name in datasetsLists:
        r = get_datasets_taskType(name, DATA_DIR)
        results.append(r)

        om = r["task_type"]
        verdict = r["verdict"]
        reason = r["verdict_reason"]
        unique = r.get("csv_unique", "?")
        dtype = r.get("csv_dtype", "?")
        feat_t = r.get("target_feature_type", "?")
        nc = r.get("num_classes", "?")
        mark = "✓" if verdict == om else "✗"

        print(f"  {mark} {r['file_name']:45s} {om:>14s}  |  裁决: {verdict:>14s}  "
              f"(uniq={unique} dtype={dtype} feat={feat_t} n_classes={nc})  [{reason}]")

    # 汇总
    print(f"\n{'=' * 70}")
    print(f"  最终判断结果")
    print(f"{'=' * 70}")
    counts = {"classification": 0, "regression": 0, "unknown": 0}
    for r in results:
        v = r["verdict"]
        if v in counts:
            counts[v] += 1
        mark = "✓" if r["verdict"] == r["task_type"] else "✗"
        print(f"  {mark} {r['file_name']:45s}  OpenML: {r['task_type']:>14s}  →  最终: {r['verdict']:>14s}  [{r['verdict_reason']}]")

    print(f"\n  分类: {counts['classification']}个  |  回归: {counts['regression']}个  |  未知: {counts['unknown']}个")


if __name__ == "__main__":
    main()