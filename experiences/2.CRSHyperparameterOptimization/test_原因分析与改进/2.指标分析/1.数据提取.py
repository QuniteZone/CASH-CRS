"""
1.数据提取.py — 提取 99 个目标数据集 × 231 组权重 × Top-5 推荐的 CRS 评分与目标实际性能

输出:
  - 1.extracted_crs_data.json     完整数据集（每条记录含 dataset, weight_id, alpha, beta, gamma,
                                   rank, config_id, s_sim, s_norm, s_rank, crs_score, actual_score）
  - 1.extracted_crs_data.parquet  同上，Parquet 格式（加速后续分析加载）
  - 1.extraction_summary.json     提取摘要（条数、缺失统计等）

依赖: pandas, pyarrow (如无可 install)
"""

import os
import sys
import json
import time
import glob
from datetime import datetime

import pandas as pd

# ===================================================================
# 项目路径
# ===================================================================
# 脚本位于: .../2.CRSHyperparameterOptimization/test_原因分析与改进/2.指标分析/
# utils.py 位于: .../2.CRSHyperparameterOptimization/utils.py
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "../.."))             # CRSHyperparameterOptimization/
CASH_ROOT = os.path.abspath(os.path.join(EXP_DIR, "../../.."))            # 2.CASH问题研究工作/

for p in [EXP_DIR, CASH_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

# ===================================================================
# 配置加载
# ===================================================================
sys.path.insert(0, EXP_DIR)
from utils import load_config, save_json, load_json

config = load_config(os.path.join(EXP_DIR, "config", "default.yaml"))

# 使用第六次实验结果（最完整）
EXPERIMENT_DIR = os.path.join(
    EXP_DIR, "20260601第六次的结果保存640")

PHASE2_DIR = os.path.join(EXPERIMENT_DIR, "phase2_recommendations")
PHASE3_DIR = os.path.join(EXPERIMENT_DIR, "phase3_evaluations")
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    t0 = time.time()
    print("=" * 70)
    print("1.数据提取 — 提取 CRS 推荐评分与实际跑分")
    print(f"  推荐目录: {PHASE2_DIR}")
    print(f"  评估目录: {PHASE3_DIR}")
    print(f"  输出目录: {OUTPUT_DIR}")
    print("=" * 70)

    # ---------------------------------------------------------------
    # Step 1: 获取重叠数据集列表
    # ---------------------------------------------------------------
    rec_files = {
        f.replace("_recommendation.json", ""): f
        for f in os.listdir(PHASE2_DIR)
        if f.endswith("_recommendation.json")
    }
    eval_files = {
        f.replace("_evaluation.json", ""): f
        for f in os.listdir(PHASE3_DIR)
        if f.endswith("_evaluation.json")
    }

    common_ds = sorted(rec_files.keys() & eval_files.keys())
    only_rec = sorted(rec_files.keys() - eval_files.keys())
    only_eval = sorted(eval_files.keys() - rec_files.keys())

    print(f"\n推荐文件数: {len(rec_files)}")
    print(f"评估文件数: {len(eval_files)}")
    print(f"同时具有推荐和评估的数据集: {len(common_ds)}")
    if only_rec:
        print(f"仅有推荐（无评估）: {only_rec}")
    if only_eval:
        print(f"仅有评估（无推荐）: {only_eval}")

    # ---------------------------------------------------------------
    # Step 2: 遍历每个数据集，提取数据
    # ---------------------------------------------------------------
    rows = []
    missing_actual = 0
    weight_count = 0
    total_expected = len(common_ds) * 231 * 5

    for ds_idx, ds_name in enumerate(common_ds):
        if (ds_idx + 1) % 10 == 0:
            print(f"  进度: {ds_idx + 1}/{len(common_ds)} 数据集, "
                  f"已提取 {len(rows)} 条记录...")

        # 加载推荐文件
        rec_path = os.path.join(PHASE2_DIR, rec_files[ds_name])
        with open(rec_path, "r", encoding="utf-8") as f:
            rec_data = json.load(f)

        # 加载评估文件
        eval_path = os.path.join(PHASE3_DIR, eval_files[ds_name])
        with open(eval_path, "r", encoding="utf-8") as f:
            eval_data = json.load(f)

        eval_results = eval_data["evaluation"]["results"]
        weights = rec_data["recommendation"]["weights"]

        for w_id, w_info in weights.items():
            alpha = w_info["alpha"]
            beta = w_info["beta"]
            gamma = w_info["gamma"]

            for entry in w_info["top_5"]:
                config_id = entry["config_id"]
                actual_score = eval_results.get(config_id, {}).get("avg_score")

                if actual_score is None:
                    missing_actual += 1
                    actual_score = float("nan")

                rows.append({
                    "dataset": ds_name,
                    "task_type": rec_data.get("task_type", eval_data.get("task_type", "unknown")),
                    "weight_id": w_id,
                    "alpha": alpha,
                    "beta": beta,
                    "gamma": gamma,
                    "rank": entry["rank"],
                    "config_id": config_id,
                    "source_dataset": entry.get("dataset_name", ""),
                    "s_sim": entry["s_sim"],
                    "s_norm": entry["s_norm"],
                    "s_rank": entry["s_rank"],
                    "crs_score": entry["crs_score"],
                    "actual_score": actual_score,
                })
                weight_count += 1

    # ---------------------------------------------------------------
    # Step 3: 构建 DataFrame 并保存
    # ---------------------------------------------------------------
    df = pd.DataFrame(rows)
    elapsed = time.time() - t0

    print(f"\n{'=' * 70}")
    print(f"提取完成!")
    print(f"  耗时: {elapsed:.1f}s")
    print(f"  数据集数: {len(common_ds)}")
    print(f"  权重组数: 231 / 数据集")
    print(f"  Top-K: 5")
    print(f"  期望总行数: {total_expected}")
    print(f"  实际总行数: {len(df)}")
    print(f"  缺失实际跑分配置: {missing_actual}")
    print(f"  有效行数(有实际跑分): {df['actual_score'].notna().sum()}")

    # 保存 JSON
    json_path = os.path.join(OUTPUT_DIR, "1.extracted_crs_data.json")
    # JSON 中需要将 nan 转为 null
    df_json = df.where(df.notna(), None)
    save_json(df_json.to_dict(orient="records"), json_path)
    print(f"\nJSON 已保存: {json_path}")

    # 保存 Parquet（更高效）
    try:
        parquet_path = os.path.join(OUTPUT_DIR, "1.extracted_crs_data.parquet")
        df.to_parquet(parquet_path, index=False)
        print(f"Parquet 已保存: {parquet_path}")
    except Exception as e:
        print(f"Parquet 保存失败 (可忽略): {e}")

    # 保存摘要
    summary = {
        "extraction_time": datetime.now().isoformat(timespec="seconds"),
        "experiment_dir": EXPERIMENT_DIR,
        "num_datasets": len(common_ds),
        "num_weight_groups": 231,
        "top_k": 5,
        "total_rows_expected": total_expected,
        "total_rows_actual": len(df),
        "missing_actual_scores": missing_actual,
        "valid_rows": int(df["actual_score"].notna().sum()),
        "datasets_with_only_rec": only_rec,
        "datasets_with_only_eval": only_eval,
    }
    summary_path = os.path.join(OUTPUT_DIR, "1.extraction_summary.json")
    save_json(summary, summary_path)
    print(f"摘要已保存: {summary_path}")

    # 打印统计
    print(f"\n提取数据统计:")
    print(f"  actual_score 范围: {df['actual_score'].min():.4f} ~ {df['actual_score'].max():.4f}")
    print(f"  actual_score 均值: {df['actual_score'].mean():.4f}")
    print(f"  s_sim 范围: {df['s_sim'].min():.4f} ~ {df['s_sim'].max():.4f}")
    print(f"  s_norm 范围: {df['s_norm'].min():.4f} ~ {df['s_norm'].max():.4f}")
    print(f"  crs_score 范围: {df['crs_score'].min():.4f} ~ {df['crs_score'].max():.4f}")
    print("=" * 70)

    return df


if __name__ == "__main__":
    main()
