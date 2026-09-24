"""
数据集划分脚本 - CRS相似度检索实验第一阶段

功能：
1. 扫描 DATA/SourceDatasets 下的所有CSV数据集
2. 检查数据有效性，排除异常/损坏文件
3. 推断任务类型（分类/回归）和记录基本信息
4. 按任务类型和数据规模进行分层采样划分（80%知识库 + 20%测试基准）
5. 保存划分结果

输出：
- dataset_info.json: 所有数据集的基本信息
- dataset_split.json: 划分结果（知识库列表 + 测试基准列表）
- split_report.txt: 划分报告（含各分层的统计信息）
"""

import os
import sys
import json
import time
import warnings
import pandas as pd
import numpy as np
from datetime import datetime

warnings.filterwarnings("ignore")

# ─── 项目路径配置 ────────────────────────────────────────────────
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "../.."))
SOURCE_DATA_DIR = os.path.join(PROJECT_ROOT, "DATA", "SourceDatasets")
OUTPUT_DIR = CURRENT_DIR

# 确保输出目录存在
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── 配置参数 ──────────────────────────────────────────────────────
SEED = 42                     # 随机种子，保证可重复性
TEST_RATIO = 0.2              # 测试基准比例
TASK_TYPE_CLASS_THRESHOLD = 20  # 目标变量唯一值 < 此阈值 → 分类任务
SIZE_THRESHOLDS = [1000, 10000]  # 数据规模分层阈值（样本数）

# ─── 日志辅助 ──────────────────────────────────────────────────────
def log(msg):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}")


def analyze_dataset(filepath):
    """
    分析单个CSV数据集，返回基本信息字典。
    如果文件损坏或无法读取，返回 None。
    """
    try:
        # 读取CSV（仅前几行快速探查）
        df_head = pd.read_csv(filepath, nrows=5)
        if df_head.empty or len(df_head.columns) < 2:
            return None

        # 读取完整数据获取行数（只读一列以节省内存）
        total_rows = 0
        for chunk in pd.read_csv(filepath, usecols=[df_head.columns[0]], chunksize=10000):
            total_rows += len(chunk)

        # 读取完整列信息
        df_full = pd.read_csv(filepath, nrows=min(total_rows, 50000))
        n_features = len(df_full.columns) - 1  # 最后一列为目标列
        target_col = df_full.columns[-1]
        y = df_full[target_col]

        # 目标列分析
        y_unique = y.nunique()
        y_dtype = str(y.dtype)

        # 推断任务类型
        is_classification = y_unique < TASK_TYPE_CLASS_THRESHOLD
        task_type = "classification" if is_classification else "regression"

        # 数据规模分层
        if total_rows < SIZE_THRESHOLDS[0]:
            size_category = "small"
        elif total_rows < SIZE_THRESHOLDS[1]:
            size_category = "medium"
        else:
            size_category = "large"

        return {
            "filename": os.path.basename(filepath),
            "n_samples": total_rows,
            "n_features": n_features,
            "task_type": task_type,
            "size_category": size_category,
            "target_col": target_col,
            "target_dtype": y_dtype,
            "target_unique": int(y_unique),
            "valid": True,
            "error": None
        }
    except Exception as e:
        return {
            "filename": os.path.basename(filepath),
            "n_samples": 0,
            "n_features": 0,
            "task_type": "unknown",
            "size_category": "unknown",
            "target_col": "",
            "target_dtype": "",
            "target_unique": 0,
            "valid": False,
            "error": str(e)
        }


def stratified_split(df, test_ratio=0.2, seed=42):
    """
    分层采样划分：按 task_type + size_category 分层，
    每层内随机抽取 test_ratio 比例作为测试基准。
    """
    train_indices = []
    test_indices = []

    # 按 task_type + size_category 分组
    groups = df.groupby(["task_type", "size_category"])

    for group_name, group_df in groups:
        n_total = len(group_df)
        n_test = max(1, round(n_total * test_ratio))

        # 组内随机采样
        group_indices = group_df.index.tolist()
        rng = np.random.RandomState(seed + hash(str(group_name)) % 10000)
        rng.shuffle(group_indices)

        test_idx = group_indices[:n_test]
        train_idx = group_indices[n_test:]

        test_indices.extend(test_idx)
        train_indices.extend(train_idx)

    return train_indices, test_indices


def main():
    log("=" * 60)
    log("开始数据集划分第一阶段：数据集筛选与预处理")
    log("=" * 60)

    # ─── 1. 扫描数据集文件 ──────────────────────────────────
    log(f"\n[1/4] 扫描数据集目录: {SOURCE_DATA_DIR}")
    csv_files = sorted([
        f for f in os.listdir(SOURCE_DATA_DIR)
        if f.endswith(".csv") and f != "1.ProcessConstructData.py" and f != "AutoSklearnFull.csv"
    ])
    log(f"  发现 {len(csv_files)} 个CSV数据集文件")

    # ─── 2. 逐个分析数据集 ──────────────────────────────────
    log(f"\n[2/4] 逐个分析数据集（有效文件校验 + 任务类型推断 + 基本信息提取）...")

    dataset_records = []
    valid_count = 0
    invalid_count = 0

    for i, fname in enumerate(csv_files):
        filepath = os.path.join(SOURCE_DATA_DIR, fname)
        info = analyze_dataset(filepath)

        if info and info["valid"]:
            valid_count += 1
        else:
            invalid_count += 1
            if invalid_count <= 5:
                log(f"  ⚠ 异常文件: {fname} -> {info['error'] if info else 'unknown'}")

        dataset_records.append(info)

        if (i + 1) % 100 == 0 or i == len(csv_files) - 1:
            log(f"  进度: {i+1}/{len(csv_files)}（有效: {valid_count}，异常: {invalid_count}）")

    # ─── 3. 构建数据集信息表 ──────────────────────────────────
    log(f"\n[3/4] 构建数据集信息表并执行分层采样划分...")

    df_info = pd.DataFrame(dataset_records)
    df_valid = df_info[df_info["valid"]].copy()

    log(f"\n  === 数据集概览 ===")
    log(f"  有效数据集: {len(df_valid)} / {len(df_info)}")
    log(f"  异常数据集: {len(df_info) - len(df_valid)}")

    # 任务类型分布
    task_dist = df_valid["task_type"].value_counts()
    for task_type, count in task_dist.items():
        log(f"  ├ {task_type}: {count} 个")

    # 数据规模分布
    size_dist = df_valid["size_category"].value_counts()
    for size_cat, count in size_dist.items():
        log(f"  ├ {size_cat}: {count} 个")

    # 分层交叉分布
    cross_dist = df_valid.groupby(["task_type", "size_category"]).size()
    log(f"  └ 分层交叉分布:")
    for (task, size), count in cross_dist.items():
        log(f"      {task:16s} + {size:8s}: {count} 个")

    # ─── 4. 分层采样划分 ─────────────────────────────────────
    log(f"\n  执行分层采样（测试基准比例: {TEST_RATIO}）...")
    train_idx, test_idx = stratified_split(df_valid, test_ratio=TEST_RATIO, seed=SEED)

    df_train = df_valid.loc[train_idx].reset_index(drop=True)
    df_test = df_valid.loc[test_idx].reset_index(drop=True)

    log(f"\n  === 划分结果 ===")
    log(f"  知识库（训练集）: {len(df_train)} 个数据集 ({len(df_train)/len(df_valid)*100:.1f}%)")
    log(f"  测试基准: {len(df_test)} 个数据集 ({len(df_test)/len(df_valid)*100:.1f}%)")

    # 验证分层比例
    log(f"\n  === 分层验证 ===")
    for (task, size), count in cross_dist.items():
        train_count = len(df_train[(df_train["task_type"] == task) & (df_train["size_category"] == size)])
        test_count = len(df_test[(df_test["task_type"] == task) & (df_test["size_category"] == size)])
        ratio = test_count / (train_count + test_count) if (train_count + test_count) > 0 else 0
        log(f"  {task:16s} + {size:8s}: 知识库={train_count:3d}  测试={test_count:2d}  (测试占比={ratio:.1%})")

    # ─── 5. 保存结果 ──────────────────────────────────────────
    log(f"\n[4/4] 保存划分结果...")

    # 5a. 数据集完整信息
    info_output_path = os.path.join(OUTPUT_DIR, "dataset_info.json")
    df_info.to_json(info_output_path, orient="records", force_ascii=False, indent=2)
    log(f"  ✓ 数据集信息已保存: dataset_info.json")

    # 5b. 划分结果（只含文件名列表，供后续步骤使用）
    split_result = {
        "split_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "random_seed": SEED,
        "test_ratio": TEST_RATIO,
        "total_valid_datasets": len(df_valid),
        "knowledge_base": {
            "count": len(df_train),
            "datasets": sorted(df_train["filename"].tolist())
        },
        "test_benchmark": {
            "count": len(df_test),
            "datasets": sorted(df_test["filename"].tolist())
        }
    }
    split_output_path = os.path.join(OUTPUT_DIR, "dataset_split.json")
    with open(split_output_path, "w", encoding="utf-8") as f:
        json.dump(split_result, f, ensure_ascii=False, indent=2)
    log(f"  ✓ 划分结果已保存: dataset_split.json")

    # 5c. 详细报告（文本格式，方便阅读）
    report_lines = []
    report_lines.append("=" * 70)
    report_lines.append("CRS相似度检索实验 - 数据集划分报告")
    report_lines.append(f"生成时间: {split_result['split_time']}")
    report_lines.append(f"随机种子: {SEED}")
    report_lines.append("=" * 70)
    report_lines.append("")

    report_lines.append(f"一、数据源概览")
    report_lines.append(f"  CSV文件总数: {len(csv_files)}")
    report_lines.append(f"  有效数据集: {len(df_valid)}")
    report_lines.append(f"  异常数据集: {len(df_info) - len(df_valid)}")
    if invalid_count > 0:
        report_lines.append(f"  异常文件列表:")
        for _, row in df_info[~df_info["valid"]].iterrows():
            report_lines.append(f"    - {row['filename']}: {row['error']}")
    report_lines.append("")

    report_lines.append(f"二、任务类型分布")
    for task_type, count in task_dist.items():
        report_lines.append(f"  {task_type}: {count} 个")
    report_lines.append("")

    report_lines.append(f"三、数据规模分布")
    for size_cat in ["small", "medium", "large"]:
        if size_cat in size_dist.index:
            report_lines.append(f"  {size_cat:8s} (N<{SIZE_THRESHOLDS[0] if size_cat=='small' else (SIZE_THRESHOLDS[1] if size_cat=='medium' else '∞')}): {size_dist[size_cat]} 个")
    report_lines.append("")

    report_lines.append(f"四、分层交叉分布")
    report_lines.append(f"  {'任务类型':16s} {'规模':8s} {'总数':5s}")
    report_lines.append(f"  {'-'*32}")
    for (task, size), count in cross_dist.items():
        report_lines.append(f"  {task:16s} {size:8s} {count:5d}")
    report_lines.append("")

    report_lines.append(f"五、划分结果")
    report_lines.append(f"  知识库（训练集）: {len(df_train)} 个数据集")
    report_lines.append(f"  测试基准: {len(df_test)} 个数据集")
    report_lines.append("")

    report_lines.append(f"六、分层采样验证")
    report_lines.append(f"  {'任务类型':16s} {'规模':8s} {'知识库':5s} {'测试':5s} {'测试占比':8s}")
    report_lines.append(f"  {'-'*48}")
    for (task, size), count in cross_dist.items():
        train_c = len(df_train[(df_train["task_type"] == task) & (df_train["size_category"] == size)])
        test_c = len(df_test[(df_test["task_type"] == task) & (df_test["size_category"] == size)])
        ratio = test_c / (train_c + test_c) if (train_c + test_c) > 0 else 0
        report_lines.append(f"  {task:16s} {size:8s} {train_c:5d} {test_c:5d} {ratio:7.1%}")
    report_lines.append("")

    report_lines.append(f"七、测试基准数据集列表")
    for i, fname in enumerate(sorted(df_test["filename"].tolist()), 1):
        row = df_test[df_test["filename"] == fname].iloc[0]
        report_lines.append(f"  {i:3d}. {fname:50s} {row['task_type']:15s} {row['size_category']:8s} (N={row['n_samples']}, P={row['n_features']})")

    report_lines.append("")
    report_lines.append("=" * 70)

    report_output_path = os.path.join(OUTPUT_DIR, "split_report.txt")
    with open(report_output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    log(f"  ✓ 划分报告已保存: split_report.txt")

    # 终端也输出报告摘要
    log("\n" + "\n".join(report_lines[:5]) + "\n")
    log("报告摘要（完整报告见 split_report.txt）:")
    log(f"  有效数据集: {len(df_valid)}，知识库: {len(df_train)}，测试基准: {len(df_test)}")

    return split_result


if __name__ == "__main__":
    main()
