"""
4_convert_schema.py — 将Kaggle提取的算法配置转成CASH知识库统一格式

做什么：
  1. 读取 3_evaluate_configs.py 的评估结果
  2. 只保留超过基线最佳得分的配置（beat-baseline filter）
  3. 按 DATA/raw_sources/data/ 的 Processed 格式输出

数据流：
  2_fetch_kaggle.py → 3_evaluate_configs.py → 本文件 → DATA/raw_sources/data/

输出：
  DATA/raw_sources/data/1Kaggle_Processed.json    — 超过基线的优质配置（完整格式）
  DATA/raw_sources/data/1Kaggle_Filtered.json     — 超过基线的优质配置（紧凑格式）

用法：
  # 正常转换（使用最新评估结果）
  python 4_convert_schema.py

  # 指定评估结果目录
  python 4_convert_schema.py --eval-dir path/to/eval

  # 查看摘要（不写文件）
  python 4_convert_schema.py --summary-only
"""
import json, os, sys, time, logging
import pandas as pd

from paths import (
    ensure_dirs, log_path, EVAL_DIR, CASH_DATA_DIR,
    FINAL_RESULT_DIR, DATA_DIR,
    eval_results_path, quality_report_path,
    kaggle_processed_path, kaggle_filtered_path,
    final_result_datasets_dir, data_comp_dir,
)

# ============================================================
# 日志（覆盖模式 "w"）
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

ensure_dirs()
_file_handler = logging.FileHandler(
    log_path("convert.log"), encoding="utf-8", mode="w")
_file_handler.setFormatter(logging.Formatter(
    "%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S"))
logger.addHandler(_file_handler)
logger.info("=" * 60)
logger.info("4_convert_schema.py 启动 — 日志覆盖模式")
logger.info("=" * 60)


# ============================================================
# 指标标准化
# ============================================================

# 任务类型 → 默认指标映射
TASK_METRIC_MAP = {
    "classification": "accuracy",
    "regression": "r2",
}

# 算法名 → 任务类型
CLASSIFICATION_ALGOS = {
    "RandomForestClassifier","GradientBoostingClassifier","AdaBoostClassifier","BaggingClassifier",
    "ExtraTreesClassifier","StackingClassifier","VotingClassifier","LogisticRegression",
    "RidgeClassifier","SGDClassifier","PassiveAggressiveClassifier","Perceptron",
    "LinearDiscriminantAnalysis","QuadraticDiscriminantAnalysis","DecisionTreeClassifier",
    "ExtraTreeClassifier","KNeighborsClassifier","RadiusNeighborsClassifier",
    "SVC","LinearSVC","NuSVC","OneClassSVM","GaussianProcessClassifier",
    "GaussianNB","MultinomialNB","BernoulliNB","ComplementNB","CategoricalNB",
    "MLPClassifier","XGBClassifier","XGBRFClassifier","LGBMClassifier",
    "CatBoostClassifier","HistGradientBoostingClassifier",
}
REGRESSION_ALGOS = {
    "RandomForestRegressor","GradientBoostingRegressor","AdaBoostRegressor","BaggingRegressor",
    "ExtraTreesRegressor","LinearRegression","Ridge","Lasso","ElasticNet",
    "Lars","LarsRegressor","LassoLars","OrthogonalMatchingPursuit","SGDRegressor",
    "PassiveAggressiveRegressor","DecisionTreeRegressor","ExtraTreeRegressor",
    "KNeighborsRegressor","RadiusNeighborsRegressor","SVR","LinearSVR","NuSVR",
    "GaussianProcessRegressor","MLPRegressor","XGBRegressor","XGBRFRegressor",
    "LGBMRegressor","LGBMRanker","CatBoostRegressor","HistGradientBoostingRegressor",
}


def get_task_type(algo_name):
    if algo_name in CLASSIFICATION_ALGOS: return "classification"
    if algo_name in REGRESSION_ALGOS: return "regression"
    return "classification"  # 默认


def get_normalized_score(score, metric_direction="maximize"):
    """标准化分数到 [0,1] 区间（目前identity，下游再归一化）"""
    return score


# ============================================================
# 核心转换
# ============================================================

def load_eval_results(eval_dir=EVAL_DIR):
    """加载评估结果和质量报告"""
    er_path = os.path.join(eval_dir, "eval_results.json")
    qr_path = os.path.join(eval_dir, "quality_report.json")

    if not os.path.isfile(er_path):
        logger.error("评估结果不存在: %s\n请先运行 3_evaluate_configs.py", er_path)
        return None, None

    with open(er_path) as f:
        results = json.load(f)
    logger.info("已加载 %d 条评估结果: %s", len(results), er_path)

    quality_report = None
    if os.path.isfile(qr_path):
        with open(qr_path) as f:
            quality_report = json.load(f)
        logger.info("已加载质量报告: %s", qr_path)
    else:
        logger.warning("质量报告不存在: %s", qr_path)

    return results, quality_report


def build_beat_baseline_records(eval_results, quality_report):
    """构建超过基线最佳得分的 Processed 格式记录列表"""
    # 获取每个数据集的最佳基线得分
    beat_summary = {}
    if quality_report:
        beat_summary = quality_report.get("beat_baseline_summary", {})
        bbs_per_ds = quality_report.get("best_baseline_per_dataset", {})

    # 如果没有 beat_baseline_summary，从原始结果计算
    if not beat_summary or not beat_summary.get("configs"):
        logger.info("质量报告中无 beat_baseline_summary，从原始结果计算...")
        return _compute_beat_baseline_manually(eval_results)
    else:
        logger.info("使用质量报告中的 beat_baseline_summary（%d 个配置超过基线）",
                    beat_summary.get("total_configs_beat_baseline", 0))

    # 将 eval_results 索引化
    result_map = {}
    for r in eval_results:
        if r.get("source_type") == "kaggle" and r.get("status") == "completed":
            cid = r["config_id"]
            if cid not in result_map:
                result_map[cid] = {}
            result_map[cid][r["dataset"]] = r

    # 从 beat_summary 构建输出
    processed = []
    for config_entry in beat_summary.get("configs", []):
        cid = config_entry["config_id"]
        algo = config_entry["algo_name"]
        comp = config_entry.get("competition", "")

        # 找原始 hyperparams
        hyperparams = config_entry.get("hyperparams", {})
        if not hyperparams and cid in result_map:
            for ds_name, r in result_map[cid].items():
                # 从 eval_results 里找不到 hyperparams
                pass

        # 对每个被打败的数据集生成一条记录
        for ds_name, ds_info in config_entry.get("datasets_beat", {}).items():
            # ds_name 现在是竞赛名（如 "titanic"），任务类型从算法推断
            task_type = get_task_type(algo)
            metric = TASK_METRIC_MAP.get(task_type, "accuracy")

            score = ds_info.get("score", 0)
            improvement = ds_info.get("improvement", 0)

            record = {
                "dataset_id": ds_name,  # 竞赛名作为 dataset_id
                "algorithm": algo,
                "configuration": hyperparams,
                "performance_score": score,
                "metric": metric,
                "task_type": task_type,
                "NormalizedPerformanceScore": score,
                "RankScore": 0.5,  # 中位默认值
                "improvement_over_baseline": round(improvement, 6),
                "source_competition": comp,
                "config_id": cid,
            }
            processed.append(record)

    return processed


def _compute_beat_baseline_manually(eval_results):
    """后备：从 eval_results 中手工计算 beat-baseline"""
    # 分离基线和kaggle结果
    baselines = [r for r in eval_results if r.get("source_type") == "baseline"]
    kaggle_configs = [r for r in eval_results if r.get("source_type") == "kaggle"]

    # 每个数据集的最佳基线
    best_baseline = {}
    for r in baselines:
        if r.get("status") != "completed" or "avg_score" not in r:
            continue
        ds = r["dataset"]
        score = float(r["avg_score"])
        if ds not in best_baseline or score > best_baseline[ds]:
            best_baseline[ds] = score

    logger.info("各数据集最佳基线: %s", best_baseline)

    # 对每个Kaggle配置检查是否超过基线
    processed = []
    for r in kaggle_configs:
        if r.get("status") != "completed" or "avg_score" not in r:
            continue
        ds = r["dataset"]
        algo = r.get("algo_name", "")
        cid = r.get("config_id", "")
        score = float(r["avg_score"])
        bb = best_baseline.get(ds)
        if bb is None:
            continue

        if score >= bb:
            task_type = get_task_type(algo)
            metric = TASK_METRIC_MAP.get(task_type, "accuracy")
            comp = r.get("competition", "")

            record = {
                "dataset_id": ds,
                "algorithm": algo,
                "configuration": {},
                "performance_score": score,
                "metric": metric,
                "task_type": task_type,
                "NormalizedPerformanceScore": score,
                "RankScore": 0.5,
                "improvement_over_baseline": round(score - bb, 6),
                "source_competition": comp,
                "config_id": cid,
            }
            processed.append(record)

    return processed


def build_filtered_records(processed_records):
    """从 Processed 格式生成 Filtered 紧凑格式"""
    filtered = []
    for r in processed_records:
        filtered.append({
            "dataset_id": r["dataset_id"],
            "algorithm": r["algorithm"],
            "configuration": r.get("configuration", {}),
            "performance_score": r["performance_score"],
            "metric": r["metric"],
            "task_type": r["task_type"],
        })
    return filtered


def save_competition_datasets(processed_records):
    """将有超过基线配置的竞赛的CSV数据集保存到 final_result/datasets/"""
    competitions = set()
    for r in processed_records:
        comp = r.get("source_competition", "")
        if comp:
            competitions.add(comp)
    if not competitions:
        logger.warning("没有竞赛数据需要保存")
        return

    dst_dir = final_result_datasets_dir()
    os.makedirs(dst_dir, exist_ok=True)
    saved = 0

    for comp in sorted(competitions):
        comp_dir = data_comp_dir(comp)
        if not os.path.isdir(comp_dir):
            logger.warning("  竞赛 %s 数据目录不存在: %s", comp, comp_dir)
            continue

        train_csv = os.path.join(comp_dir, "train.csv")
        if not os.path.isfile(train_csv):
            logger.warning("  竞赛 %s 无 train.csv", comp)
            continue

        df = pd.read_csv(train_csv)
        test_csv = os.path.join(comp_dir, "test.csv")
        if os.path.isfile(test_csv):
            df_test = pd.read_csv(test_csv)
            # 如果 test.csv 和 train.csv 列数一致（含目标列），则合并
            if len(df_test.columns) == len(df.columns):
                df = pd.concat([df, df_test], ignore_index=True)
                logger.info("  %s: 已合并 train+test (%d 行)", comp, len(df))
            else:
                logger.info("  %s: 仅 train.csv (%d 行, test 不含目标列)",
                            comp, len(df))
        else:
            logger.info("  %s: 仅 train.csv (%d 行)", comp, len(df))

        dst_path = os.path.join(dst_dir, f"{comp}.csv")
        df.to_csv(dst_path, index=False)
        saved += 1
        logger.info("  已保存: %s", dst_path)

    logger.info("共保存 %d 个竞赛的数据集到 %s", saved, dst_dir)


def load_hyperparams_from_final_result(processed_records):
    """从 final_result.json 填充 hyperparams（因为eval_results不包含原始参数）"""
    from paths import final_result_path
    fpath = final_result_path()
    if not os.path.isfile(fpath):
        logger.warning("没有 final_result.json，无法填充 hyperparams: %s", fpath)
        return

    try:
        with open(fpath) as f: final_result = json.load(f)
    except: return

    # 构建 (config_id, algo_name) → hyperparams 映射
    param_map = {}
    for comp_result in final_result:
        comp = comp_result.get("competition", "")
        for nb in comp_result.get("notebooks_extracted", []):
            ref = nb.get("notebook_ref", "")
            for algo in nb.get("algorithms", []):
                name = algo.get("name", "")
                params = algo.get("parameters", {})
                if params:
                    cid = f"KAGGLE_{comp}_{ref.replace('/','_')}"
                    param_map[(cid, name)] = params

    filled = 0
    for r in processed_records:
        cid = r.pop("config_id", None)
        algo = r.get("algorithm", "")
        key = (cid, algo)
        if cid and key in param_map:
            r["configuration"] = param_map[key]
            filled += 1
        elif (cid, None) in param_map:
            # 回退：同一个cid只有1组参数时使用
            r["configuration"] = param_map[(cid, None)]
            filled += 1
        elif not r.get("configuration"):
            r["configuration"] = {}
    logger.info("已填充 %d/%d 条记录的 hyperparams", filled, len(processed_records))


# ============================================================
# 主入口
# ============================================================

def convert(eval_dir=EVAL_DIR, summary_only=False):
    start_time = time.time()

    # 1. 加载评估结果
    eval_results, quality_report = load_eval_results(eval_dir)
    if eval_results is None:
        return None

    # 2. 构建超过基线的记录
    logger.info("构建超过基线最佳得分的配置记录...")
    processed_records = build_beat_baseline_records(eval_results, quality_report)
    logger.info("共 %d 条配置超过基线", len(processed_records))

    if not processed_records:
        logger.warning("没有超过基线的配置")
        return {"processed": [], "filtered": [], "stats": {"total_beat_baseline": 0}}

    # 3. 填充 hyperparams
    load_hyperparams_from_final_result(processed_records)

    # 4. 去重
    seen = set()
    unique_records = []
    for r in processed_records:
        key = (r["dataset_id"], r["algorithm"], json.dumps(r.get("configuration", {}), sort_keys=True))
        if key not in seen:
            seen.add(key)
            unique_records.append(r)
    logger.info("去重后: %d → %d 条", len(processed_records), len(unique_records))
    processed_records = unique_records

    # 5. 生成紧凑版
    filtered_records = build_filtered_records(processed_records)

    # 6. 统计
    stats = {
        "total_beat_baseline": len(processed_records),
        "unique_competitions": len(set(r.get("source_competition","") for r in processed_records if r.get("source_competition"))),
        "unique_algorithms": len(set(r["algorithm"] for r in processed_records)),
        "unique_datasets": len(set(r["dataset_id"] for r in processed_records)),
        "algo_distribution": {},
    }
    for r in processed_records:
        a = r["algorithm"]
        stats["algo_distribution"][a] = stats["algo_distribution"].get(a, 0) + 1

    if summary_only:
        return {"processed": processed_records, "filtered": filtered_records, "stats": stats}

    # 7. 保存 JSON 到 final_result/
    os.makedirs(FINAL_RESULT_DIR, exist_ok=True)
    pp = kaggle_processed_path()
    with open(pp, "w", encoding="utf-8") as f:
        json.dump(processed_records, f, ensure_ascii=False, indent=2)
    logger.info("Processed 输出: %s (%d 条)", pp, len(processed_records))

    fp = kaggle_filtered_path()
    with open(fp, "w", encoding="utf-8") as f:
        json.dump(filtered_records, f, ensure_ascii=False, indent=2)
    logger.info("Filtered 输出: %s (%d 条)", fp, len(filtered_records))

    # 8. 保存竞赛原始数据集到 final_result/datasets/
    logger.info("保存竞赛原始数据集...")
    save_competition_datasets(processed_records)

    # 9. 同样输出到 DATA/raw_sources/data/（兼容旧版）
    os.makedirs(CASH_DATA_DIR, exist_ok=True)
    legacy_pp = os.path.join(CASH_DATA_DIR, "1Kaggle_Processed.json")
    legacy_fp = os.path.join(CASH_DATA_DIR, "1Kaggle_Filtered.json")
    with open(legacy_pp, "w", encoding="utf-8") as f:
        json.dump(processed_records, f, ensure_ascii=False, indent=2)
    with open(legacy_fp, "w", encoding="utf-8") as f:
        json.dump(filtered_records, f, ensure_ascii=False, indent=2)
    logger.info("Legacy 输出: %s, %s", legacy_pp, legacy_fp)

    logger.info("=" * 60)
    logger.info("转换完成")
    logger.info("  超过基线的配置: %d 条", stats["total_beat_baseline"])
    logger.info("  涉及竞赛: %d 个", stats["unique_competitions"])
    logger.info("  涉及算法: %d 种", stats["unique_algorithms"])
    logger.info("  涉及数据集: %d 个", stats["unique_datasets"])
    logger.info("  算法分布: %s", dict(sorted(stats["algo_distribution"].items(), key=lambda x: -x[1])))
    logger.info("  耗时: %.1f 秒", time.time() - start_time)

    return {"processed": processed_records, "filtered": filtered_records, "stats": stats}


if __name__ == "__main__":
    eval_dir = EVAL_DIR
    summary_only = "--summary-only" in sys.argv
    for i, arg in enumerate(sys.argv):
        if arg == "--eval-dir" and i + 1 < len(sys.argv):
            eval_dir = sys.argv[i + 1]
    convert(eval_dir=eval_dir, summary_only=summary_only)
