"""
本代码的功能，是实现整个数据均衡化的完整流程的代码


工作：统计现有知识库中各“数据集–算法”组合的有效配置记录数量，识别缺失及样本不足的组合，然后撰写代码，利用随机搜索算法在定义搜索空间上面运行流程，补充少量数据，以尽可能让知识库中“数据集-算法配置”记录组会均衡一些。
目前在对当前知识库统计文件进行重新核算后，当前核算结果如下：Knowledge_Base_Statistics.xlsx
- 知识库共包含 353 个数据集；其中 256 个数据集已有至少 1,000 条记录，认为已经能够较为全面反映数据集性能特性。
- 另外有97 个数据集低于 1,000 条，我们认为这部分数据集需要进行补全。
97 个目标数据集当前共有 17,466 条记录，按照每条记录最低1000条记录，需要补充79534条记录。
按照之前实验结果，1条记录运行时间平均算1分钟，则79534/60/24≈55天。
目前在撰写该流程的多进程代码，来加快数据集补全的记录。争取国庆假期能够完成数据补全

初步统计情况如下：

统计文件：/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/DATA/Storage/Knowledge_Base_Statistics.xlsx
统计口径：同名数据集跨来源合并；计数为现有记录数，不代表互异配置数。
每个数据集目标记录数：1,000
数据集总数：353
全库现有记录数：3,610,673
已达标数据集数：256
待补全数据集数：97
待补全数据集现有记录数：17,466
需净新增入库记录数：79,534

待补全明细（按缺额降序、数据集名称升序）：
                                         数据集  现有记录数  待补全记录数
                                   stock_841      1     999
                                 strikes_770      1     999
                           volcanoes-b2_1532      1     999
                           volcanoes-b5_1535      1     999
                  wall-robot-navigation_1497      1     999
                              CIFAR_10_40927      2     998
                              hypothyroid_57      2     998
                    spoken-arabic-digit_1503      2     998
                           volcanoes-a2_1528      2     998
                    Traffic_violations_42345      3     997
                                   kropt_184      3     997
                               oil_spill_311      3     997
                       synthetic_control_377      3     997
      GesturePhaseSegmentationProcessed_4538      4     996
                                  USPS_41082      4     996
                 analcatdata_creditscore_461      4     996
                              eucalyptus_188      4     996
                                kr-vs-k_1481      4     996
                                  led7_40678      4     996
                  artificial-characters_1459      5     995
                               pokerhand_155      5     995
                                semeion_1501      5     995
                                space_ga_737      5     995
                           volcanoes-b6_1536      5     995
                          JapaneseVowels_375      6     994
                       autoUniv-au7-700_1553      6     994
                           volcanoes-e1_1542      6     994
                       walking-activity_1509      6     994
                       autoUniv-au6-750_1549      7     993
                     microaggregation2_41671      7     993
                                 mushroom_24      7     993
                                      mv_881      7     993
                           GTSRB-HOG03_41989      8     992
                         GTSRB-HueHist_41990      8     992
                      skin-segmentation_1502     10     990
                           volcanoes-a4_1530     10     990
                          Kuzushiji-49_41991     11     989
                       Kuzushiji-MNIST_41982     11     989
                banknote-authentication_1462     11     989
                                baseball_185     11     989
                           colleges_aaup_897     11     989
                                   ldpa_1483     11     989
                       arsenic-male-lung_951     12     988
                           volcanoes-d4_1541     12     988
                                   cjs_23380     13     987
                               mnist_784_554     13     987
                                    rl_41160     13     987
                           volcanoes-a3_1529     14     986
                           volcanoes-d1_1538     14     986
             LED-display-domain-7digit_40496     15     985
                     arsenic-female-lung_950     16     984
                      Devnagari-Script_40923     18     982
                                 KDD98_42343     18     982
                                    har_1478     18     982
jungle_chess_2pcs_endgame_panther_lion_40997     18     982
                                   quake_772     18     982
                           GTSRB-HOG01_41986     19     981
                                 eating_1233     19     981
                           GTSRB-HOG02_41988     20     980
                       cardiotocography_1466     21     979
                          porto-seguro_42206     24     976
                   UMIST_Faces_Cropped_41084     28     972
                             micro-mass_1515     28     972
                           appendicitis_1456     29     971
              one-hundred-plants-margin_1491     29     971
                amazon-commerce-reviews_1457     30     970
                          eye_movements_1044     34     966
                                  isolet_300     35     965
                               dilbert_41163     40     960
                 tamilnadu-electricity_40985     43     957
         particulate-matter-ukair-2017_42207     59     941
                                  heart-h_51     79     921
                           calendarDOW_40663    106     894
                                     autos_9    128     872
           Santander_transaction_value_42572    233     767
                                 heloc_45023    315     685
                                 cars1_40700    372     628
         SAT11-HAND-runtime-regression_41980    515     485
                                 tecator_505    538     462
                            california_44090    623     377
                        parity5_plus_5_40706    623     377
                                    pm10_750    631     369
                                sulfur_23515    675     325
                                  SPECTF_337    725     275
                              colleges_42727    751     249
                                  pollen_871    767     233
                          black_friday_41540    818     182
                  house_prices_nominal_42563    824     176
                              us_crime_42730    824     176
                      autoUniv-au1-1000_1547    828     172
                                     car_991    832     168
                           fri_c2_500_50_920    866     134
                   MIP-2016-regression_43071    869     131
                           fri_c3_500_50_937    872     128
                          superconduct_43174    878     122
                          fri_c4_500_100_742    917      83
                              madeline_41144    959      41

本次仅统计，不启动训练、不修改统计表或知识库。

"""



## 1. 导入必要的库
import glob
import os
import re
import sys
import traceback
from pathlib import Path

import pandas as pd
import numpy as np

## 接入 Baselines 的评估 / 随机搜索流程（参考 Baselines/examples/run_rs.py）
# 本文件位于 DATA/raw_sources/pipelines/，上溯三级即项目根目录。
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_BASELINES_DIR = _PROJECT_ROOT / 'Baselines'
if str(_BASELINES_DIR) not in sys.path:
    sys.path.insert(0, str(_BASELINES_DIR))

from baselines.core.types import ExperimentConfig
from baselines.evaluation import run_experiment


## 相关参数内容定义
data_path = Path(__file__).resolve().parents[2] / 'Storage' / 'Knowledge_Base_Statistics.xlsx'
TARGET_RECORDS = 1000
# 随机搜索结果的落盘目录（run_experiment 会把验证历史与最终测试结果写到此处）
OUTPUT_DIR = _PROJECT_ROOT / 'DATA' / 'Storage' / 'rs_balancing' / '20261010'
# 任务类型 → 评估指标：分类用 accuracy（多分类也安全、不依赖概率），回归用 mse
METRIC_BY_TASK = {'classification': 'accuracy', 'regression': 'mse'}
# 预算超采系数：实际尝试次数 = 缺额 × BUDGET_FACTOR。
# 崩溃/失败 trial 会损耗成功记录，超采以尽量补满目标记录数。
BUDGET_FACTOR = 1.2


def load_statistics(path=data_path, target_records=TARGET_RECORDS):
    """读取算法计数并重新计算总量，不依赖 Excel 合计公式的缓存。"""
    if isinstance(target_records, bool) or not isinstance(target_records, int) or target_records <= 0:
        raise ValueError('目标记录数必须为正整数')
    stats = pd.read_excel(path, sheet_name='Dataset Algorithm Counts', keep_default_na=False)
    if not {'Dataset', 'Total'}.issubset(stats.columns):
        raise ValueError('统计表必须包含 Dataset 和 Total 列')
    if stats.empty or stats.iloc[-1]['Dataset'] != 'Total':
        raise ValueError('统计表末行必须为 Total 合计行')
    stats = stats.iloc[:-1].copy()
    names = stats['Dataset']
    if names.map(lambda name: not isinstance(name, str) or not name.strip()).any() or names.duplicated().any() or names.eq('Total').any():
        raise ValueError('数据集名称必须非空且唯一，不能包含额外的 Total 行')
    algorithm_columns = stats.columns.drop(['Dataset', 'Total'])
    if len(algorithm_columns) == 0:
        raise ValueError('统计表中没有算法计数列')
    counts = stats[algorithm_columns].apply(pd.to_numeric, errors='raise')
    values = counts.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
        raise ValueError('算法计数必须为有限的非负整数，不能含空值')
    stats['Total'] = counts.sum(axis=1).astype('int64')
    stats['Deficit'] = (target_records - stats['Total']).clip(lower=0)
    return stats


## 6 个过滤后源记录 JSON：每条记录自带 task_type 字段。
## PMLB / HPOBench 为单一分类源，记录缺失 task_type 时用源级兜底值补齐。
_FILTERED_DATA_DIR = data_path.parent.parent / 'raw_sources' / 'data'
_FILTERED_SOURCES = [
    ('1AutoSklearn_Filtered.json', None),
    ('1ExploringOne_Filtered.json', None),
    ('1PMLB_Filtered.json', 'classification'),
    ('1hpobench_Filtered.json', 'classification'),
    ('1TabRepo_Filtered.json', None),
    ('1WHY_Filtered.json', None),
]
_DATASET_ID_PATTERN = re.compile(r'"dataset_id"\s*:\s*"([^"]+)"')
_TASK_TYPE_PATTERN = re.compile(r'"task_type"\s*:\s*"([^"]*)"')


def load_dataset_task_types(data_dir=_FILTERED_DATA_DIR, sources=_FILTERED_SOURCES):
    """从 6 个过滤后源记录 JSON 中获取 {数据集名: task_type}，值仅 classification / regression。

    task_type 以源记录自带的字段为权威来源，不使用「末列唯一值」等启发式推断。
    记录文件为「一条记录一行」，逐行解析，避免把数 GB 的 JSON 整体读入内存。
    同一数据集若出现多种任务类型（混合类型，理论上已被 1.3.FilterRecords 过滤），直接报错。
    """
    task_types = {}
    for filename, fallback in sources:
        path = data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f'源记录文件不存在:{path}')
        with path.open('r', encoding='utf-8') as handle:
            for line in handle:
                dataset_match = _DATASET_ID_PATTERN.search(line)
                if dataset_match is None:
                    continue
                dataset = dataset_match.group(1)
                task_match = _TASK_TYPE_PATTERN.search(line)
                task_type = task_match.group(1) if task_match else ''
                if not task_type:
                    task_type = fallback or ''
                if not task_type:
                    continue
                existing = task_types.get(dataset)
                if existing is None:
                    task_types[dataset] = task_type
                elif existing != task_type:
                    raise ValueError(f'数据集 {dataset} 存在混合任务类型:{existing} 与 {task_type}')
    #部分数据集矫正 （任务类型错误进行矫正） 手动矫正（如果有的话）

    return task_types


def _already_completed(dataset, output_dir=OUTPUT_DIR):
    """断点续跑：输出目录中已存在该数据集的非空结果文件则视为已完成。"""
    pattern = f'rs_{glob.escape(dataset)}_*.csv.gz'
    return any(p.stat().st_size > 0 for p in Path(output_dir).glob(pattern))


def main():
    # 2. 读取统计文件，汇报待补全的数据集及缺额。
    stats = load_statistics()
    targets = stats.loc[stats['Deficit'] > 0].sort_values(
        ['Deficit', 'Dataset'], ascending=[False, True]
    )
    # print(f'统计文件：{data_path}')
    # print('统计口径：同名数据集跨来源合并；计数为现有记录数，不代表互异配置数。')
    # print(f'每个数据集目标记录数：{TARGET_RECORDS:,}')
    # print(f'数据集总数：{len(stats):,}')
    # print(f'全库现有记录数：{int(stats["Total"].sum()):,}')
    # print(f'已达标数据集数：{len(stats) - len(targets):,}')
    # print(f'待补全数据集数：{len(targets):,}')
    # print(f'待补全数据集现有记录数：{int(targets["Total"].sum()):,}')
    # print(f'需净新增入库记录数：{int(targets["Deficit"].sum()):,}')
    # if not targets.empty:
    #     print('\n待补全明细（按缺额降序、数据集名称升序）：')
    #     print(targets[['Dataset', 'Total', 'Deficit']].rename(columns={
    #         'Dataset': '数据集', 'Total': '现有记录数', 'Deficit': '待补全记录数',
    #     }).to_string(index=False))
    # print('\n本次仅统计，不启动训练、不修改统计表或知识库。')
    
    ## 从缓存数据中获取到各个数据集的任务类型，存储为字典形式，字段内容为classification或regression
    task_types_dicts = load_dataset_task_types()

    # 3. 随机搜索补全：逐数据集运行，单数据集失败不中断，已完成的跳过（断点续跑）。
    completed, skipped, failed = [], [], []
    for index, (dataset, deficit) in enumerate(zip(targets['Dataset'], targets['Deficit'])):
        #index、dataset、deficit 待补全数据集索引、数据集名称、待补全记录数
        print(index, dataset, deficit)

        # 断点续跑：输出目录已有该数据集结果则跳过
        if _already_completed(dataset):
            print('  -> 已存在结果，跳过（断点续跑）')
            skipped.append(dataset)
            continue

        try:
            #根据dataset拼接好原数据集路径
            original_dataset_path = (
                data_path.parent.parent / 'SourceDatasets' / f'{dataset}.csv'
            )
            #确保每个数据集都有对应的原数据集文件
            if not original_dataset_path.exists():
                raise FileNotFoundError(f'原数据集文件不存在：{original_dataset_path}')
            task_type = task_types_dicts.get(dataset, '')
            if task_type not in METRIC_BY_TASK:
                raise ValueError(f'数据集 {dataset} 缺少有效任务类型:{task_type!r}')

            # 超采预算：实际尝试次数 = 缺额 × BUDGET_FACTOR
            budget = int(np.ceil(int(deficit) * BUDGET_FACTOR))

            # csv_path, target_col, drop_cols, metric, task_type
            # 目标列 target_col 传入 rs 为 None，默认直接取最后一列
            cfg = ExperimentConfig(
                dataset=dataset,
                fold_index=0,
                max_iterations=budget,   # 尝试预算（非保证成功/入库的记录数）
                task_type=task_type,
                metric=METRIC_BY_TASK[task_type],
                random_state=42,
                hpo_method='RS',
                csv_path=str(original_dataset_path),
                csv_target_col=None,
                csv_drop_cols=None,
                config_file_name=f'rs_{dataset}',
            )
            out_path = run_experiment(cfg, output_dir=str(OUTPUT_DIR))
            print(f'  -> 验证历史:{out_path}')
            completed.append(dataset)
        except Exception as exc:
            # 单数据集异常不中断整个补全流程
            failed.append((dataset, f'{type(exc).__name__}: {exc}'))
            print(f'  -> 失败：{dataset} | {type(exc).__name__}: {exc}')
            traceback.print_exc()

    # 4. 汇总
    print(f'\n补全结束：新完成 {len(completed)} 个，跳过 {len(skipped)} 个，失败 {len(failed)} 个')
    if failed:
        print('失败列表（可重跑本脚本自动续跑）：')
        for name, err in failed:
            print(f'  {name}: {err}')




if __name__ == '__main__':
    main()

"""
运行方式：

========================== 使用方法示例 ==========================

# 说明：本脚本依赖 Baselines 的评估/随机搜索流程，需使用 CASH31006_3 环境，
#       并用 PYTHONNOUSERSITE=1 禁用 user site-packages（避免 ~/.local 下
#       损坏的 scipy 干扰导入）。

# --- 完整运行（97 个待补全数据集，串行；已完成的自动跳过）---
PYTHONNOUSERSITE=1 /home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python 9_01_data_balancing.py

# --- 运行（显式指定 libgomp，避免 xgboost/lightgbm 的 OpenMP 报错）---
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 \
PYTHONNOUSERSITE=1 /home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python 9_01_data_balancing.py

# --- 后台运行 + 日志 --- ###############################################
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 \
PYTHONNOUSERSITE=1 nohup /home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python 9_01_data_balancing.py > 9_01_data_balancing.log 2>&1 &

# --- 查看进度（尾部跟随）---
tail -f 9_01_data_balancing.log

# --- 查询进程 + 杀死（pkill -f 按完整命令行匹配）---
ps aux | grep 9_01_data_balancing.py | grep -v grep
pkill -f 9_01_data_balancing.py

========================== 运行要点 ==========================
- 输出目录：DATA/Storage/rs_balancing/20261010/
  每个数据集产出 rs_{dataset}_{hash}_{ts}.csv.gz（验证历史，逐条配置），
  以及同名 .final.csv.gz（最优配置的测试集复核，仅 1 行）。
- 断点续跑：输出目录已有该数据集结果则自动跳过；直接重跑本脚本即可续补。
- 超采：max_iterations = 缺额 × BUDGET_FACTOR(1.2)，抵消崩溃 trial 的损耗。
- 容错：单数据集失败只记录并继续，结束时打印失败清单（可重跑续补）。
- 注意：当前为单进程串行，97 个数据集耗时较长，建议后台运行。
"""