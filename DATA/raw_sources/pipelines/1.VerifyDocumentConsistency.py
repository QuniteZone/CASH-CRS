"""
1.VerifyDocumentConsistency.py — 数据源文件合规性校验

【功能概述】
对 6 个原始数据源目录下的 JSON 文件进行五轮合规性检查，确保 JSON 文件中的
数据集记录内容完整、格式正确、且对应的 CSV 文件存在且非空。校验通过后，
将合规数据保存为新的 JSON 文件（以 "1" 开头的新命名），供下游管线使用。

【五轮检查流程】
第一轮 — JSON 内容合规性检查：
  - 检查每条记录是否包含必填字段：algorithm、configuration、performance_score、
    metric、dataset_id
  - 检查这些字段是否为空
  - 检查 (dataset_id + algorithm + configuration) 的 MD5 值是否唯一（去重）
  - 若发现重复记录，自动剔除后重新检查

第二轮 — datasetName 格式检查：
  - 检查所有 dataset_id 中是否包含下划线 "_"

第三轮 — datasetID 整数合规性检查：
  - 检查 dataset_id 中以下划线分隔的最后一个元素是否为有效整数

第四轮 — CSV 文件存在性检查：
  - 检查每个 dataset_id 对应的 .csv 文件是否在源目录中存在

第五轮 — CSV 文件非空检查：
  - 检查存在的 CSV 文件是否为空文件

【实现逻辑】
- 通过 6 个源目录路径列表 SourceDatasetsPathLists 遍历所有数据源
- 对每个源依次执行 check_json_consistency() 函数
- perform_json_compliance_check() 内部使用 MD5 哈希集合进行重复记录检测
- 已通过校验的文件若已存在（以新命名），则跳过不做重复处理
- 最终输出以 "1" 开头的新 JSON 文件（如 1AutoSklearn.json、1WHY.json 等）
- perform_json_compliance_check() 内部使用 MD5 哈希集合进行重复记录检测
- 已通过校验的文件若已存在（以新命名），则跳过不做重复处理
- 最终输出以 "1" 开头的新 JSON 文件（如 1AutoSklearn.json、1WHY.json 等）
"""

#检查文件的合规性，确保目录下的json文件中所有的dataset_id字段与当前目录目录下的csv文件是对应好的
import os
import json
import pandas as pd
import numpy as np
import time
import hashlib

# 项目根目录（基于当前文件位置自动定位：pipelines/ → 项目根目录）
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))

# 源数据目录列表 (这些是存放原始数据集的目录)
SourceDatasetsPathLists = [
    os.path.join(_PROJECT_ROOT, "tools/1.AutoSklearn/data"),
    os.path.join(_PROJECT_ROOT, "tools/2.Exploring One Million/data"),
    os.path.join(_PROJECT_ROOT, "tools/3.PMLB/data"),
    os.path.join(_PROJECT_ROOT, "tools/4.HPOBench/data"),
    os.path.join(_PROJECT_ROOT, "tools/5.TabRepo/data"),
    os.path.join(_PROJECT_ROOT, "tools/6.why/data"),
]

JSON_LIST = [
    "AutoSklearnNoFeatureProcessing.json",
    "ExploringOneMillionNoFeatureProcessing.json",
    "PMLB_benchmarks_final.json",
    "hpobench_cash_data_aggregated.json",
    "TabRepo_Records.json",
    "why_benchmark_data.json"]  #未检查校验之前的代码

New_JSON_LIST = [
    "1AutoSklearn.json",
    "1ExploringOne.json",
    "1PMLB.json",
    "1hpobench.json",
    "1TabRepo.json",
    "1WHY.json"]  #检查校验之后的JSON 这个需要重写保存在相同目录下面 这个是新名字

def FileIsExist(index,json_file_path):
    if os.path.exists(json_file_path):
        return True
    return False

def perform_json_compliance_check(data, datasetNameSetCSV):
    md5ValueSet=set() #用于存储MD5值进行唯一性检查
    isError=False #是否有错误
    missing_fields_printed = False
    empty_fields_printed = False
    duplicate_records_printed = False

    for item in data:
        datasetNameSetCSV.add(item["dataset_id"])
        # json内容合规性检查——item中必须存在字段：algorithm、configuration、performance_score、metric、dataset_id。且字段内容非空，且同时考虑几者内容是不重复且唯一的。即（algorithm+configuration+performance_score+metric+dataset_id）这个综合内容是唯一的
        if "algorithm" not in item or "configuration" not in item or "performance_score" not in item or "metric" not in item or "dataset_id" not in item:
            isError=True
            if not missing_fields_printed:
                print(f"        [错误] 不存在字段（algorithm、configuration、performance_score、metric、dataset_id）")
                missing_fields_printed = True
        if item.get("algorithm")=="" or item.get("configuration")=="" or item.get("performance_score")=="" or item.get("metric")=="" or item.get("dataset_id")=="":
            isError=True
            if not empty_fields_printed:
                print(f"        [错误] 存在空字段（algorithm、configuration、performance_score、metric、dataset_id）")
                empty_fields_printed = True
        #计算dataset_id+algorithm+configuration这个综合内容的MD5值，需要是唯一的
        md5_str =str(item.get("dataset_id", ""))+ str(item.get("algorithm", "")) + str(item.get("configuration", ""))
        md5Value=hashlib.md5(md5_str.encode("utf-8")).hexdigest()
        if md5Value in md5ValueSet:
            isError=True
            if not duplicate_records_printed:
                print(f"        [错误] 存在重复的记录（dataset_id+algorithm+configuration）")
                duplicate_records_printed = True
        md5ValueSet.add(md5Value)
    return isError, duplicate_records_printed, missing_fields_printed, empty_fields_printed

def check_json_consistency(index,json_file_path):
    datasetNameSetCSV=set() #当前目录下所有的csv文件的数据集名称集合

    start_time = time.time()
    current_json=os.path.join(SourceDatasetsPathLists[index],JSON_LIST[index])

    with open(current_json, "r") as f:
        data = json.load(f)
    end_time = time.time()
    print(f"** [加载json文件] 耗时: {end_time - start_time:.4f} 秒 **")

    start_time2 = time.time()
    isError1, duplicate_records_printed, missing_fields_printed, empty_fields_printed = perform_json_compliance_check(data, datasetNameSetCSV)
    end_time2 = time.time()
    print(f"** [检查所有 {len(data)} 个数据集（不重复{len(datasetNameSetCSV)}个）] 耗时: {end_time2 - start_time2:.4f} 秒 **")

    ### 第一轮检查，检查json内容合规性 ###
    print(f"** [第一轮检查] 检查json内容合规性 **")
    if not isError1:
        print(f"        [结果] 所有数据集均符合要求")
    else:
        print(f"        [错误] 存在数据集不符合json内容合规性检查")
        if duplicate_records_printed:
            print(f"        [错误修复中] 正在剔除重复的记录...")
            new_data = []
            seen_md5 = set()
            for item in data:
                md5_str = str(item.get("dataset_id", "")) + str(item.get("algorithm", "")) + str(item.get("configuration", ""))
                md5Value = hashlib.md5(md5_str.encode("utf-8")).hexdigest()
                if md5Value not in seen_md5:
                    seen_md5.add(md5Value)
                    new_data.append(item)

            print(f"        [修复结果] 剔除了 {len(data) - len(new_data)} 条重复记录，剩余 {len(new_data)} 条。")
            data = new_data

            print(f"        [重新检查] 对修复后的数据再次进行第一轮检查...")
            datasetNameSetCSV.clear()
            isError1, duplicate_records_printed, missing_fields_printed, empty_fields_printed = perform_json_compliance_check(data, datasetNameSetCSV)
            if not isError1:
                print(f"        [状态更新] 重新检查通过，第一轮检查状态更新为通过。")
            else:
                print(f"        [状态更新] 重新检查未通过，仍然存在其他错误。")

    ### 第二轮json检查，对json文件的datasetName合规性检查  ###
    print(f"** [第二轮检查] 对json文件的datasetName合规性检查 **")
    isError2=False #是否有错误
    #判断"_"是否在datasetName中
    for datasetName in datasetNameSetCSV:
        if "_" not in datasetName:
            print(f"        [错误] {datasetName} 无包含下划线“_”")
            isError2=True
    if not isError2:
        print(f"        [结果] 所有数据集名称均符合要求")

    ### 第三轮json检查，对json文件的datasetID整数合规性检查  ###
    print(f"** [第三轮检查] 对json文件的datasetID整数合规性检查 **")
    isError3=False #是否有错误
    #以"_"为分隔符，取出最后一个元素，并判断其是否为整数
    for datasetName in datasetNameSetCSV:
        try:
            datasetID=int(datasetName.split("_")[-1])
        except ValueError:
            print(f"        [错误] {datasetName} 无包含下划线“_”或下划线后的元素不是整数")
            isError3=True
    if not isError3:
        print(f"        [结果] 所有数据集名称均符合要求")

    # 第四轮和第五轮检查：合并检查 csv 文件存在性与是否为空
    print(f"** [第四、五轮检查] 检查对应 csv 文件是否存在且确有其实内容 **")
    isError4=False #是否有错误 (文件不存在)
    isError5=False #是否有错误 (文件为空)

    existing_files = set(os.listdir(SourceDatasetsPathLists[index]))

    for datasetName in datasetNameSetCSV:
        csv_filename = f"{datasetName}.csv"
        csv_file_path = os.path.join(SourceDatasetsPathLists[index], csv_filename)

        if csv_filename not in existing_files:
            print(f"        [错误] {datasetName} 无对应的csv文件（当前目录下）")
            isError4=True
            isError5=True # 文件不存在自然也无法检查是否为空
        else:
            if os.stat(csv_file_path).st_size == 0:
                print(f"        [错误] {datasetName} 对应的csv文件为空文件")
                isError5=True

    if not isError4 and not isError5:
        print(f"        [结果] 所有数据集名称均符合要求，对应的 csv 文件存在且非空")

    StatusLists=[isError1,isError2,isError3,isError4,isError5] # 检查状态列表
    if not any(StatusLists):
        print(f"#### 文件一致性合规性检查结束,JSON文件符合要求 ####")

        # 保存为新名字
        new_json_path = os.path.join(SourceDatasetsPathLists[index], New_JSON_LIST[index])
        # 检查新文件是否已经存在
        if FileIsExist(index,new_json_path):
            print(f"        [跳过] {New_JSON_LIST[index]}文件已存在，不会重复保存")
        else:
            with open(new_json_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=4)
            print(f"        [保存] 已将校验通过的数据保存至: {New_JSON_LIST[index]}")
        return False,StatusLists

    else:
        print(f"#### 文件一致性合规性检查结束,JSON文件不符合要求 ####")
        return True,StatusLists



def main():
    for index,json_file_path in enumerate(SourceDatasetsPathLists):
        print(f"\n================ 正在检查第 {index+1} 个数据源 {JSON_LIST[index]} ================")
        FilePath=os.path.join(json_file_path,New_JSON_LIST[index])
        if FileIsExist(index,FilePath): # 如果新文件已经存在，就跳过(说明已经检查过了)
            print(f"        [跳过] {New_JSON_LIST[index]}文件已存在，已经检查完毕")
            continue
        # if index != 2:
        #     continue
        isError,StatusLists=check_json_consistency(index,json_file_path)


if __name__ == "__main__":
    main()

