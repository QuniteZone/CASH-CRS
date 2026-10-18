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
import multiprocessing as mp
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

# ── 多进程稳定性：每个 worker 只跑单线程 BLAS/OpenMP，避免「N 进程 × M 线程」
#    的过度订阅（oversubscription）引发线程创建失败或性能骤降。
#    ⚠ 下面这层 os.environ 只是兜底、并不充分：LD_PRELOAD 的 libgomp 在进程启动
#    那一刻就按 CPU 数（本机 128）固定了线程池，此处的赋值对它太晚、不生效。
#    **必须在 shell 里 export** 这些变量（见文件末尾「运行方式」），
#    否则单个 worker 仍会开 ~128 线程，24 进程线程爆炸、反向拖慢。
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

# ── CUDA：本流水线为纯 CPU。⚠ 不要设 CUDA_VISIBLE_DEVICES=""——xgboost 3.2.0 是
#    CUDA 构建版，隐藏设备后其 fit() 会直接报 cudaErrorNoDevice（device='cpu' /
#    tree_method='hist' 均无法阻止），导致所有 xgboost trial CRASHED；保持可见即可。
# os.environ["CUDA_VISIBLE_DEVICES"] = ""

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


def _resolve_workers() -> int:
    """并发进程数：min(物理核数, cgroup CPU 配额) 的一半。

    ``os.cpu_count()`` 在本机为 128，但进程运行于 cgroup 内、实际 CPU 配额仅
    48 核；若按 128 推算并发（64 进程）会严重超订、引发线程争用。故读 cgroup
    v2 配额取较小者（本机 48 // 2 = 24）。可用环境变量 RS_WORKERS 覆盖。
    """
    override = int(os.environ.get('RS_WORKERS') or 0)
    if override > 0:
        return override
    quota = os.cpu_count() or 4
    try:
        with open('/sys/fs/cgroup/cpu.max', encoding='utf-8') as handle:
            raw_quota, raw_period = handle.read().split()
        if raw_quota != 'max':                       # "max" 表示未设配额
            quota = min(quota, max(1, int(raw_quota) // int(raw_period)))
    except (OSError, ValueError):
        pass                                         # 无 cgroup v2 时退回 cpu_count
    return max(1, quota // 2)


# 并发进程数：默认 = min(物理核数, cgroup 配额) // 2（本机 48 // 2 = 24）。
# 数据集普遍偏大或网络盘 I/O 吃紧时可用 RS_WORKERS 再调小。
WORKERS = _resolve_workers()
# 进程池因 worker 崩溃（如底层库段错误）整体中断后的最大重启次数。
MAX_POOL_RESTARTS = 5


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


def _run_dataset_task(job):
    """进程池工作单元：完成单个数据集的随机搜索补全。

    参数
    ----------
    job : tuple
        (dataset, task_type, deficit) —— 数据集名、任务类型、待补全记录数。

    返回
    -------
    tuple
        (dataset, status, message)，status ∈ {'done', 'failed'}。
        所有异常在此就地捕获并打包返回，绝不向进程池抛出，
        以保证单个数据集失败不会波及同一批次的其他任务。
    """
    dataset, task_type, deficit = job
    try:
        original_dataset_path = (
            data_path.parent.parent / 'SourceDatasets' / f'{dataset}.csv'
        )
        if not original_dataset_path.exists():
            raise FileNotFoundError(f'原数据集文件不存在：{original_dataset_path}')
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
        return dataset, 'done', str(out_path)
    except Exception as exc:
        return dataset, 'failed', f'{type(exc).__name__}: {exc}'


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

    # 3. 组装任务 + 断点续跑过滤（父进程完成，已在输出目录有结果的直接跳过）。
    #    任务单元 = 一个数据集，彼此独立、各自写文件，无共享写冲突。
    skipped = []
    jobs = []
    for dataset, deficit in zip(targets['Dataset'], targets['Deficit']):
        if _already_completed(dataset):
            skipped.append(dataset)
            continue
        jobs.append((dataset, task_types_dicts.get(dataset, ''), int(deficit)))

    workers = min(WORKERS, max(1, len(jobs)))
    print(f'待补全数据集 {len(jobs)} 个 | 已跳过 {len(skipped)} 个 | 并发进程数 {workers}')
    if not jobs:
        print('\n补全结束：无待处理数据集。')
        return

    # 4. 多进程并行：按数据集分发，imap 式流式收结果；单数据集失败隔离。
    #    worker 若被底层库段错误杀死，进程池会 BrokenProcessPool 中断，
    #    此时把「尚未出结果」的任务重新排队、重启进程池续跑。
    completed, failed = [], []
    pending = jobs
    attempt = 0
    while pending and attempt < MAX_POOL_RESTARTS:
        attempt += 1
        try:
            ctx = mp.get_context('fork')
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
                fut2job = {pool.submit(_run_dataset_task, job): job for job in pending}
                for fut in as_completed(fut2job):
                    dataset = fut2job[fut][0]
                    try:
                        _ds, status, message = fut.result()
                    except BrokenProcessPool:
                        raise  # 交给外层统一重排未完成任务
                    except Exception as exc:
                        failed.append((dataset, f'{type(exc).__name__}: {exc}'))
                        print(f'  [FAIL] {dataset} | {type(exc).__name__}: {exc}')
                        continue
                    if status == 'done':
                        completed.append(dataset)
                        print(f'  [OK]   {dataset} -> {message}')
                    else:
                        failed.append((dataset, message))
                        print(f'  [FAIL] {dataset} | {message}')
            pending = []  # 正常跑完，无剩余
        except BrokenProcessPool as exc:
            done = set(completed) | {name for name, _ in failed}
            pending = [job for job in pending if job[0] not in done]
            print(f'  !! 进程池中断（第 {attempt}/{MAX_POOL_RESTARTS} 次）: {exc}')
            print(f'     剩余 {len(pending)} 个任务，重启进程池续跑...')
            continue

    # 5. 汇总
    if pending:
        for job in pending:
            failed.append((job[0], '进程池多次中断，未能完成'))
        print(f'  !! {len(pending)} 个任务因进程池反复中断被跳过')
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
#       流水线为纯 CPU（sklearn/configspace）。
#       ⚠ 单线程化必须写在 shell 里（见下）：LD_PRELOAD 的 libgomp 在进程启动
#         瞬间就按 CPU 数（本机 128）固定线程池，脚本内 os.environ 设置太晚、
#         不生效。若只在脚本内设置，单个 worker 会开 ~128 线程、24 进程线程爆炸，
#         实测 loadavg≈630、比单进程还慢。
#       并行单元 = 数据集，默认并发 = min(物理核数, cgroup 配额 48) // 2 = 24，
#       可用 RS_WORKERS 覆盖（线程钉为 1 后可提到 ~40 以吃满 48 核）。

# --- 完整运行（多进程并行，已完成的自动跳过）---
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 \
PYTHONNOUSERSITE=1 /home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python 9_01_data_balancing.py

# --- 自定义并发数（默认 24；线程钉 1 后可用 ~40；网络盘 I/O 吃紧时调小）---
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
RS_WORKERS=16 LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 \
PYTHONNOUSERSITE=1 /home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python 9_01_data_balancing.py

# --- 后台运行 + 日志 --- ###############################################
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
RS_WORKERS=24 LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 \
PYTHONNOUSERSITE=1 nohup /home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python 9_01_data_balancing.py > 9_01_data_balancing.log 2>&1 &

# --- 查看进度（尾部跟随）---
tail -f 9_01_data_balancing.log

# --- 查询进程 + 杀死（pkill -f 按完整命令行匹配）---
# 注意：多进程下会有 1 个主进程 + N 个 worker，pkill -f 会一并清理。
ps aux | grep 9_01_data_balancing.py | grep -v grep
pkill -f 9_01_data_balancing.py

========================== 运行要点 ==========================
- 输出目录：DATA/Storage/rs_balancing/20261010/
  每个数据集产出 rs_{dataset}_{hash}_{ts}.csv.gz（验证历史，逐条配置），
  以及同名 .final.csv.gz（最优配置的测试集复核，仅 1 行）。
- 多进程：以「数据集」为并行单元分发，各数据集独立写文件、无共享写冲突；
  结果按完成顺序流式打印 [OK]/[FAIL]。fork 启动，子进程复用父进程已导入的
  重库（COW），启动开销低。
- 单线程化（关键）：必须在 shell 里 export OMP/OPENBLAS/MKL/NUMEXPR/VECLIB 线程数=1，
  且要早于 python 启动。切勿只在脚本内用 os.environ 设置：LD_PRELOAD 的 libgomp
  在进程启动瞬间已按 CPU 数（128）固定线程池，之后再改环境变量对它无效，会引发
  「N 进程 × 128 线程」爆炸（实测 loadavg≈630，反向拖慢）。
- CUDA：本流水线为纯 CPU。⚠ 不要用 CUDA_VISIBLE_DEVICES="" 强制隐藏设备——xgboost
  3.2.0 是 CUDA 构建版，隐藏后 fit() 会直接报 "cudaErrorNoDevice"（device='cpu' /
  tree_method='hist' 都无法阻止），导致所有 xgboost trial CRASHED；保持 CUDA 可见即可。
- 断点续跑：输出目录已有该数据集结果则自动跳过；直接重跑本脚本即可续补。
- 超采：max_iterations = 缺额 × BUDGET_FACTOR(1.2)，抵消崩溃 trial 的损耗。
- 容错：单数据集失败只记录并继续，结束时打印失败清单（可重跑续补）。
  若某 worker 被底层库（如 OpenMP）段错误杀死，进程池会整体中断，
  脚本自动把「尚未出结果」的任务重新排队并重启进程池（最多 MAX_POOL_RESTARTS 次）。
- 注意：数据集总量较大，建议后台 nohup 运行；完成后 tail 日志确认无 [FAIL]。
"""


"""
最终结果，就是还剩余10个数据集未完成，该数据量十分少，而运行时间太久，决定将该部分数据删除，不用做构建知识库。


下面10个数据集是未完成，准备删除的
数据集	原有	缺额	目录中新增	当前合计	是否 ≥1000
CIFAR_10_40927	2	998	0	2	否
Devnagari-Script_40923	18	982	0	18	否
GTSRB-HOG01_41986	19	981	0	19	否
GTSRB-HOG02_41988	20	980	0	20	否
GTSRB-HOG03_41989	8	992	0	8	否
KDD98_42343	18	982	0	18	否
Kuzushiji-49_41991	11	989	0	11	否
particulate-matter-ukair-2017_42207	59	941	0	59	否
pokerhand_155	5	995	0	5	否
porto-seguro_42206	24	976	0	24	否
合计	184	9,816	0	184	—





下面87个数据集是已经完成的
数据集	原有	新增成功	唯一配置	失败trial	合计	余量	最终状态
madeline_41144	959	50	50	0	1009	+9	SUCCESS
fri_c4_500_100_742	917	100	100	0	1017	+17	SUCCESS
superconduct_43174	878	147	141	0	1025	+25	SUCCESS
fri_c3_500_50_937	872	154	154	0	1026	+26	SUCCESS
MIP-2016-regression_43071	869	158	152	0	1027	+27	SUCCESS
fri_c2_500_50_920	866	161	161	0	1027	+27	SUCCESS
car_991	832	202	202	0	1034	+34	SUCCESS
autoUniv-au1-1000_1547	828	207	207	0	1035	+35	SUCCESS
house_prices_nominal_42563	824	212	204	0	1036	+36	SUCCESS
us_crime_42730	824	212	204	0	1036	+36	SUCCESS
black_friday_41540	818	219	211	0	1037	+37	SUCCESS
pollen_871	767	280	279	0	1047	+47	SUCCESS
colleges_42727	751	299	289	0	1050	+50	SUCCESS
SPECTF_337	725	330	328	0	1055	+55	SUCCESS
autos_9	128	935	920	112	1063	+63	SUCCESS
sulfur_23515	675	390	374	0	1065	+65	SUCCESS
pm10_750	631	443	439	0	1074	+74	SUCCESS
california_44090	623	453	449	0	1076	+76	SUCCESS
parity5_plus_5_40706	623	453	449	0	1076	+76	SUCCESS
tecator_505	538	555	530	0	1093	+93	SUCCESS
SAT11-HAND-runtime-regression_41980	515	582	553	0	1097	+97	SUCCESS
cars1_40700	372	754	745	0	1126	+126	SUCCESS
heloc_45023	315	822	813	0	1137	+137	SUCCESS
Santander_transaction_value_42572	233	921	866	0	1154	+154	SUCCESS
calendarDOW_40663	106	1073	1057	0	1179	+179	SUCCESS
one-hundred-plants-margin_1491	29	1153	1135	13	1182	+182	SUCCESS
heart-h_51	79	1106	1090	0	1185	+185	SUCCESS
amazon-commerce-reviews_1457	30	1161	1143	3	1191	+191	SUCCESS
UMIST_Faces_Cropped_41084	28	1164	1146	3	1192	+192	SUCCESS
dilbert_41163	40	1152	1134	0	1192	+192	SUCCESS
micro-mass_1515	28	1164	1146	3	1192	+192	SUCCESS
tamilnadu-electricity_40985	43	1149	1131	0	1192	+192	SUCCESS
isolet_300	35	1158	1140	0	1193	+193	SUCCESS
eye_movements_1044	34	1160	1142	0	1194	+194	SUCCESS
appendicitis_1456	29	1166	1148	0	1195	+195	SUCCESS
cardiotocography_1466	21	1175	1157	0	1196	+196	SUCCESS
rl_41160	13	1183	1165	2	1196	+196	SUCCESS
LED-display-domain-7digit_40496	15	1182	1164	0	1197	+197	SUCCESS
arsenic-female-lung_950	16	1181	1163	0	1197	+197	SUCCESS
eating_1233	19	1178	1160	0	1197	+197	SUCCESS
har_1478	18	1179	1161	0	1197	+197	SUCCESS
jungle_chess_2pcs_endgame_panther_lion_40997	18	1179	1161	0	1197	+197	SUCCESS
quake_772	18	1179	1161	0	1197	+197	SUCCESS
Kuzushiji-MNIST_41982	11	1187	1169	0	1198	+198	SUCCESS
arsenic-male-lung_951	12	1186	1168	0	1198	+198	SUCCESS
banknote-authentication_1462	11	1187	1169	0	1198	+198	SUCCESS
baseball_185	11	1187	1169	0	1198	+198	SUCCESS
cjs_23380	13	1185	1167	0	1198	+198	SUCCESS
colleges_aaup_897	11	1187	1169	0	1198	+198	SUCCESS
ldpa_1483	11	1187	1169	0	1198	+198	SUCCESS
mnist_784_554	13	1185	1167	0	1198	+198	SUCCESS
skin-segmentation_1502	10	1188	1170	0	1198	+198	SUCCESS
volcanoes-a3_1529	14	1184	1166	0	1198	+198	SUCCESS
volcanoes-a4_1530	10	1188	1170	0	1198	+198	SUCCESS
volcanoes-d1_1538	14	1184	1166	0	1198	+198	SUCCESS
volcanoes-d4_1541	12	1186	1168	0	1198	+198	SUCCESS
GTSRB-HueHist_41990	8	1191	1173	0	1199	+199	SUCCESS
JapaneseVowels_375	6	1193	1175	0	1199	+199	SUCCESS
artificial-characters_1459	5	1194	1176	0	1199	+199	SUCCESS
autoUniv-au6-750_1549	7	1192	1174	0	1199	+199	SUCCESS
autoUniv-au7-700_1553	6	1193	1175	0	1199	+199	SUCCESS
microaggregation2_41671	7	1192	1174	0	1199	+199	SUCCESS
mushroom_24	7	1192	1174	0	1199	+199	SUCCESS
mv_881	7	1192	1174	0	1199	+199	SUCCESS
semeion_1501	5	1194	1176	0	1199	+199	SUCCESS
space_ga_737	5	1194	1176	0	1199	+199	SUCCESS
volcanoes-b6_1536	5	1194	1176	0	1199	+199	SUCCESS
volcanoes-e1_1542	6	1193	1175	0	1199	+199	SUCCESS
walking-activity_1509	6	1193	1175	0	1199	+199	SUCCESS
GesturePhaseSegmentationProcessed_4538	4	1196	1178	0	1200	+200	SUCCESS
Traffic_violations_42345	3	1197	1179	0	1200	+200	SUCCESS
USPS_41082	4	1196	1178	0	1200	+200	SUCCESS
analcatdata_creditscore_461	4	1196	1178	0	1200	+200	SUCCESS
eucalyptus_188	4	1196	1178	0	1200	+200	SUCCESS
hypothyroid_57	2	1198	1180	0	1200	+200	SUCCESS
kr-vs-k_1481	4	1196	1178	0	1200	+200	SUCCESS
kropt_184	3	1197	1179	0	1200	+200	SUCCESS
led7_40678	4	1196	1178	0	1200	+200	SUCCESS
oil_spill_311	3	1197	1179	0	1200	+200	SUCCESS
spoken-arabic-digit_1503	2	1198	1180	0	1200	+200	SUCCESS
stock_841	1	1199	1181	0	1200	+200	SUCCESS
strikes_770	1	1199	1181	0	1200	+200	SUCCESS
synthetic_control_377	3	1197	1179	0	1200	+200	SUCCESS
volcanoes-a2_1528	2	1198	1180	0	1200	+200	SUCCESS
volcanoes-b2_1532	1	1199	1181	0	1200	+200	SUCCESS
volcanoes-b5_1535	1	1199	1181	0	1200	+200	SUCCESS
wall-robot-navigation_1497	1	1199	1181	0	1200	+200	SUCCESS

"""