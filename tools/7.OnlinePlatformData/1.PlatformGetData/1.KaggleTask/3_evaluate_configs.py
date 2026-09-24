"""
3_evaluate_configs.py — 评估Kaggle提取的算法配置质量

做什么：
  1. 从 notebooks/*/extraction.json 收集Kaggle配置
  2. 定义5个基线配置，在6个中小型表格数据集上运行
  3. 对比Kaggle配置 vs 基线得分
  4. 输出 beat-baseline 信息供 4_convert_schema.py 筛选

用法：
  python 3_evaluate_configs.py

输出：
  eval/eval_results.json     — 完整评估结果
  eval/quality_report.json   — 质量报告（含 baseline_best、beat-baseline）
"""
import warnings
warnings.filterwarnings("ignore")

import os, sys, json, glob, time, logging, zipfile
import numpy as np
import pandas as pd

from paths import (
    ensure_dirs, log_path, NOTEBOOKS_DIR, EVAL_DIR,
    eval_results_path, quality_report_path, PROJECT_ROOT,
    data_comp_dir, DATA_DIR,
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from Utils.algorithm_registry import instantiate_model
from Utils.algorithm_evaluator import evaluate_model, evaluate_single_config, preprocess_data

# ============================================================
# 日志（覆盖模式）
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

ensure_dirs()
_file_handler = logging.FileHandler(
    log_path("evaluate.log"), encoding="utf-8", mode="w")
_file_handler.setFormatter(logging.Formatter(
    "%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S"))
logger.addHandler(_file_handler)
logger.info("=" * 60)
logger.info("3_evaluate_configs.py 启动 — 日志覆盖模式")
logger.info("=" * 60)

# ============================================================
# 配置
# ============================================================
EVAL_SEEDS = [42, 7, 15]
EVAL_TEST_SIZE = 0.2

ALLOWED_ML_ALGORITHMS = {
    "RandomForestClassifier","RandomForestRegressor","GradientBoostingClassifier","GradientBoostingRegressor",
    "AdaBoostClassifier","AdaBoostRegressor","BaggingClassifier","BaggingRegressor",
    "ExtraTreesClassifier","ExtraTreesRegressor","StackingClassifier","VotingClassifier",
    "LogisticRegression","LinearRegression","Ridge","Lasso","ElasticNet",
    "RidgeClassifier","Lars","LarsRegressor","LassoLars","OrthogonalMatchingPursuit",
    "SGDClassifier","SGDRegressor","PassiveAggressiveClassifier","PassiveAggressiveRegressor",
    "Perceptron","LinearDiscriminantAnalysis","QuadraticDiscriminantAnalysis",
    "DecisionTreeClassifier","DecisionTreeRegressor","ExtraTreeClassifier","ExtraTreeRegressor",
    "KNeighborsClassifier","KNeighborsRegressor","RadiusNeighborsClassifier","RadiusNeighborsRegressor",
    "SVC","SVR","LinearSVC","LinearSVR","NuSVC","NuSVR","OneClassSVM",
    "GaussianProcessClassifier","GaussianProcessRegressor",
    "GaussianNB","MultinomialNB","BernoulliNB","ComplementNB","CategoricalNB",
    "MLPClassifier","MLPRegressor",
    "XGBClassifier","XGBRegressor","XGBRFClassifier","XGBRFRegressor",
    "LGBMClassifier","LGBMRegressor","LGBMRanker",
    "CatBoostClassifier","CatBoostRegressor",
    "HistGradientBoostingClassifier","HistGradientBoostingRegressor",
}
MIN_PARAMS = 3

BASELINE_CONFIGS = [
    {"config_id":"BASELINE_XGBOOST","algo_name":"XGBClassifier",
     "hyperparams":{"n_estimators":200,"max_depth":6,"learning_rate":0.1,"subsample":0.8,"colsample_bytree":0.8,"min_child_weight":3,"reg_alpha":0.1,"reg_lambda":1.0},"is_classification":True},
    {"config_id":"BASELINE_RF","algo_name":"RandomForestClassifier",
     "hyperparams":{"n_estimators":200,"max_depth":10,"min_samples_split":5,"min_samples_leaf":2,"max_features":"sqrt"},"is_classification":True},
    {"config_id":"BASELINE_SVM","algo_name":"SVC",
     "hyperparams":{"C":1.0,"kernel":"rbf","gamma":"scale"},"is_classification":True},
    {"config_id":"BASELINE_LR","algo_name":"LogisticRegression",
     "hyperparams":{"C":1.0,"penalty":"l2","solver":"lbfgs","max_iter":1000},"is_classification":True},
    {"config_id":"BASELINE_MLP","algo_name":"MLPClassifier",
     "hyperparams":{"hidden_layer_sizes":(128,64),"learning_rate_init":0.001,"max_iter":500,"early_stopping":True},"is_classification":True},
]
BASELINE_CONFIGS_REG = [
    {"config_id":"BASELINE_XGBOOST_REG","algo_name":"XGBRegressor",
     "hyperparams":{"n_estimators":200,"max_depth":6,"learning_rate":0.1,"subsample":0.8,"colsample_bytree":0.8,"min_child_weight":3,"reg_alpha":0.1,"reg_lambda":1.0},"is_classification":False},
    {"config_id":"BASELINE_RF_REG","algo_name":"RandomForestRegressor",
     "hyperparams":{"n_estimators":200,"max_depth":10,"min_samples_split":5,"min_samples_leaf":2,"max_features":"sqrt"},"is_classification":False},
    {"config_id":"BASELINE_SVM_REG","algo_name":"SVR",
     "hyperparams":{"C":1.0,"kernel":"rbf","gamma":"scale"},"is_classification":False},
    {"config_id":"BASELINE_LR_REG","algo_name":"LinearRegression",
     "hyperparams":{},"is_classification":False},
    {"config_id":"BASELINE_MLP_REG","algo_name":"MLPRegressor",
     "hyperparams":{"hidden_layer_sizes":(128,64),"learning_rate_init":0.001,"max_iter":500,"early_stopping":True},"is_classification":False},
]


# ============================================================
# 配置收集
# ============================================================

def is_allowed_algorithm(algo_name):
    if not algo_name: return False
    if algo_name in ALLOWED_ML_ALGORITHMS: return True
    for a in ALLOWED_ML_ALGORITHMS:
        if a.lower() in algo_name.lower() or algo_name.lower() in a.lower(): return True
    return False


def collect_kaggle_configs():
    """从 notebooks/*/extraction.json 收集Kaggle配置"""
    configs = []
    extraction_files = glob.glob(os.path.join(NOTEBOOKS_DIR, "*/extraction.json"))
    logger.info("找到 %d 个 extraction.json 文件", len(extraction_files))

    for ext_path in extraction_files:
        comp_name = os.path.basename(os.path.dirname(ext_path))

        # 检查是否有数据集文件
        from paths import data_files_path, data_comp_dir
        df_path = data_files_path(comp_name)
        dd = data_comp_dir(comp_name)
        data_available = os.path.isfile(df_path) and os.path.isdir(dd)
        data_files = []
        if data_available:
            try:
                with open(df_path) as f: data_files = json.load(f)
            except: pass

        try:
            with open(ext_path) as f: notebooks = json.load(f)
        except: continue
        if not notebooks: continue

        for nb in notebooks:
            for algo in nb.get("algorithms", []):
                name = algo.get("name", "")
                params = algo.get("parameters", {})
                if not is_allowed_algorithm(name): continue
                if len(params) < MIN_PARAMS: continue
                configs.append({
                    "config_id": f"KAGGLE_{comp_name}_{nb.get('notebook_ref','?').replace('/','_')}",
                    "algo_name": name, "hyperparams": params,
                    "competition": comp_name,
                    "notebook_ref": nb.get("notebook_ref", ""),
                    "source_type": "kaggle",
                    "data_available": data_available,
                    "data_files": data_files,
                })

    comps_with_data = len(set(c["competition"] for c in configs if c["data_available"]))
    comps_total = len(set(c["competition"] for c in configs))
    logger.info("收集到 %d 个Kaggle配置（来自 %d 个竞赛）", len(configs), comps_total)
    logger.info("  有数据集的竞赛: %d/%d", comps_with_data, comps_total)
    return configs


def get_baseline_configs(is_classification):
    return BASELINE_CONFIGS if is_classification else BASELINE_CONFIGS_REG


# ============================================================
# 竞赛数据加载
# ============================================================

def _detect_target_column(comp_dir, df):
    """自动检测数据集的目标列"""
    # 方法1: 从 sample_submission.csv 推断（它包含 ID + 目标列）
    sample_csv = os.path.join(comp_dir, "sample_submission.csv")
    if os.path.isfile(sample_csv):
        try:
            sample_df = _read_csv_with_zip_handling(sample_csv, log_label="sample_submission")
            if sample_df is not None:
                id_cols = {'id', 'Id', 'ID'}
                for col in sample_df.columns:
                    if col.lower() not in id_cols:
                        if col in df.columns:
                            return col
        except Exception:
            pass
    # 方法2: 从 data_files.json 推断
    df_path = os.path.join(comp_dir, "data_files.json")
    if os.path.isfile(df_path):
        try:
            with open(df_path) as f:
                df_info = json.load(f)
            # data_files.json 可能包含目标列信息
            if isinstance(df_info, list):
                for entry in df_info:
                    if isinstance(entry, dict) and entry.get("target"):
                        return entry["target"]
        except Exception:
            pass
    # 方法3: 已知的目标列名
    known_targets = {'Survived', 'SalePrice', 'price', 'target', 'Target',
                     'TARGET', 'class', 'Class', 'Label', 'label'}
    for col in df.columns:
        if col in known_targets:
            return col
    # 方法4: 最后一列
    return df.columns[-1]


def _is_classification_task(y):
    """自动判断任务是分类还是回归"""
    if y.dtype == 'object' or y.dtype.name == 'category':
        return True
    n_unique = y.nunique()
    if n_unique < 15:
        return True
    return False


def _read_csv_with_zip_handling(filepath, comp_name="", log_label="train"):
    """读取CSV文件，自动处理ZIP压缩和编码问题"""
    # 检查是否为ZIP文件（PK header）
    is_zip = False
    try:
        with open(filepath, 'rb') as f:
            header = f.read(4)
            is_zip = header[:2] == b'PK'
    except Exception:
        pass

    if is_zip:
        logger.info("  %s 是ZIP压缩文件，尝试解压读取", log_label)
        try:
            with zipfile.ZipFile(filepath) as zf:
                csv_names = [n for n in zf.namelist() if n.endswith('.csv')]
                if not csv_names:
                    logger.error("  ZIP内无CSV文件: %s", filepath)
                    return None
                for enc in ['utf-8', 'latin1', 'ISO-8859-1', 'cp1252']:
                    try:
                        with zf.open(csv_names[0]) as f:
                            df = pd.read_csv(f, encoding=enc)
                        return df
                    except (UnicodeDecodeError, UnicodeError):
                        continue
                else:
                    logger.error("  ZIP内CSV解码失败（所有编码）: %s", filepath)
                    return None
        except Exception as e:
            logger.error("  解压ZIP失败: %s - %s", filepath, str(e)[:200])
            return None

    # 普通CSV文件，尝试不同编码
    for enc in ['utf-8', 'latin1', 'ISO-8859-1', 'cp1252']:
        try:
            df = pd.read_csv(filepath, encoding=enc)
            return df
        except (UnicodeDecodeError, UnicodeError):
            continue
        except pd.errors.ParserError as e:
            # 解析错误可能是分隔符问题
            if enc == 'utf-8':
                try:
                    df = pd.read_csv(filepath, encoding='utf-8', sep='\t')
                    return df
                except Exception:
                    pass
                try:
                    df = pd.read_csv(filepath, encoding='utf-8', low_memory=False)
                    return df
                except Exception:
                    pass
            continue

    logger.error("  无法读取CSV: %s（所有编码/格式都失败）", filepath)
    return None


def load_competition_dataset(comp_name):
    """加载竞赛的原始CSV数据集，合并train/test，返回 (X, y, is_classification, info_dict)"""
    comp_dir = data_comp_dir(comp_name)
    if not os.path.isdir(comp_dir):
        logger.warning("  竞赛数据目录不存在: %s", comp_dir)
        return None

    # 找主数据文件
    train_csv = os.path.join(comp_dir, "train.csv")
    if not os.path.isfile(train_csv):
        csv_files = [f for f in os.listdir(comp_dir)
                     if f.endswith('.csv') and f != 'data_files.json']
        if not csv_files:
            logger.warning("  竞赛 %s 没有找到CSV文件", comp_name)
            return None
        train_csv = os.path.join(comp_dir, csv_files[0])
        logger.info("  未找到 train.csv，使用 %s", csv_files[0])

    # 检测并读取CSV（处理ZIP压缩情况）
    df = _read_csv_with_zip_handling(train_csv, comp_name)
    if df is None:
        return None

    # 检测目标列
    target_col = _detect_target_column(comp_dir, df)
    if target_col not in df.columns:
        logger.warning("  目标列 '%s' 不在DataFrame中，使用最后一列", target_col)
        target_col = df.columns[-1]

    # 检测任务类型
    is_cls = _is_classification_task(df[target_col])

    # 尝试合并 test.csv（如果也有目标列）
    test_csv = os.path.join(comp_dir, "test.csv")
    if os.path.isfile(test_csv):
        df_test = _read_csv_with_zip_handling(test_csv, comp_name, log_label="test")
        if df_test is not None and target_col in df_test.columns:
            df = pd.concat([df, df_test], ignore_index=True)
            logger.info("  已合并 test.csv (含目标列)，总行数: %d", len(df))
        else:
            logger.info("  test.csv 不含目标列 '%s'，仅使用 train.csv (%d行)",
                        target_col, len(df))

    # 移除 ID 列（不影响评估但避免干扰）
    id_cols = {'id', 'Id', 'ID', 'PassengerId', 'customerID', 'CustomerId'}
    for col in list(df.columns):
        if col != target_col and col in id_cols:
            df = df.drop(columns=[col])

    info = {
        "n_samples": len(df),
        "n_features": df.shape[1] - 1,  # 去掉目标列
        "target_column": target_col,
        "competition": comp_name,
        "task": "classification" if is_cls else "regression",
    }

    return df, target_col, is_cls, info


def sanitize_params(algo_name, hyperparams, n_classes=None):
    params = dict(hyperparams)
    _STRIP_ALWAYS = {"objective","num_class","num_classes",
                     "eval_metric","eval_metrics","metric",
                     "loss_function","classes_count","class_names","auto_class_weights"}
    if "XGB" in algo_name or "xgboost" in algo_name.lower():
        params.pop("device", None)
    for key in list(params.keys()):
        if key.lower() in _STRIP_ALWAYS or key.lower().replace("-","_") in _STRIP_ALWAYS:
            params.pop(key, None)
    if params.get("n_jobs") == -1:
        from Utils.algorithm_registry import get_n_jobs
        params["n_jobs"] = get_n_jobs()
    return params


def run_one_config_on_dataset(config, X, y, is_classification, dataset_name):
    config_id = config["config_id"]
    algo_name = config["algo_name"]
    hyperparams = sanitize_params(algo_name, config["hyperparams"])
    task = (X, y, algo_name, hyperparams, is_classification,
            config_id, EVAL_SEEDS, EVAL_TEST_SIZE)
    try:
        cid, result = evaluate_single_config(task)
        return result
    except Exception as e:
        return {"status": "failed", "config_id": config_id, "error": str(e)[:300]}


def run_evaluation(kaggle_configs):
    """对每个有数据的竞赛：用自己的数据集评估自己的配置 vs 基线"""
    all_results = []

    # 按 competition 分组
    from collections import defaultdict
    comp_configs = defaultdict(list)
    for kc in kaggle_configs:
        comp_configs[kc["competition"]].append(kc)

    for comp_name, configs in comp_configs.items():
        has_data = any(c.get("data_available", False) for c in configs)
        if not has_data:
            logger.info("竞赛 %s 无可用数据，跳过评估", comp_name)
            continue

        logger.info("=" * 60)
        logger.info("竞赛: %s (%d 个配置)", comp_name, len(configs))

        # 加载该竞赛的原始数据集
        dataset = load_competition_dataset(comp_name)
        if dataset is None:
            continue
        df, target_col, is_cls, info = dataset
        logger.info("  样本: %d, 特征: %d, 目标列: %s, 任务类型: %s",
                    info["n_samples"], info["n_features"],
                    target_col, info["task"])

        # 数据预处理：将目标列移到最后，调用 preprocess_data 处理字符串→数值编码
        df_prep = df.copy()
        cols = [c for c in df.columns if c != target_col] + [target_col]
        df_prep = df_prep[cols]
        X, y = preprocess_data(df_prep, is_cls)
        logger.info("  预处理完成: X形状=%s, y唯一值=%d", X.shape, y.nunique())

        # 基线评估
        baselines = get_baseline_configs(is_cls)
        logger.info("  --- 基线 (%d个) ---", len(baselines))
        baseline_scores = []
        for bl in baselines:
            result = run_one_config_on_dataset(bl, X, y, is_cls, comp_name)
            result["dataset"] = comp_name
            result["source_type"] = "baseline"
            result["algo_name"] = bl["algo_name"]
            result["config_id"] = bl["config_id"]
            result["competition"] = comp_name
            all_results.append(result)
            score = result.get("avg_score", result.get("error", "?"))
            logger.info("    %s: %s (score=%s)",
                        bl["config_id"], result.get("status", "?"), score)
            if result.get("status") == "completed" and "avg_score" in result:
                baseline_scores.append(result["avg_score"])

        best_baseline = max(baseline_scores) if baseline_scores else 0.0
        logger.info("  最佳基线: %.6f", best_baseline)

        # 评估该竞赛自己的配置
        logger.info("  --- Kaggle配置 (%d个) ---", len(configs))
        for kc in configs:
            result = run_one_config_on_dataset(kc, X, y, is_cls, comp_name)
            result["dataset"] = comp_name
            result["source_type"] = "kaggle"
            result["algo_name"] = kc["algo_name"]
            result["config_id"] = kc["config_id"]
            result["competition"] = comp_name
            result["best_baseline"] = best_baseline
            result["data_available"] = kc.get("data_available", False)
            result["data_files"] = kc.get("data_files", [])
            all_results.append(result)
            score = result.get("avg_score", result.get("error", "?"))
            logger.info("    %s: %s (score=%s)",
                        kc["config_id"], result.get("status", "?"), score)

    logger.info("评估完成，共 %d 条结果", len(all_results))
    return all_results


# ============================================================
# 报告生成（含 beat-baseline 信息）
# ============================================================

def generate_report(all_results):
    baseline_results = [r for r in all_results if r.get("source_type") == "baseline"]
    kaggle_results = [r for r in all_results if r.get("source_type") == "kaggle"]
    datasets_seen = sorted(set(r["dataset"] for r in all_results))

    report = {
        "summary": {
            "total_evaluations": len(all_results),
            "baseline_evaluations": len(baseline_results),
            "kaggle_evaluations": len(kaggle_results),
            "datasets_tested": len(datasets_seen),
        },
        "per_dataset": {},
        "beat_baseline_summary": {},  # 新增：每个Kaggle配置在哪些数据集上超过了基线
    }

    for ds in datasets_seen:
        ds_results = [r for r in all_results if r["dataset"] == ds]
        ds_baselines = [r for r in ds_results if r["source_type"] == "baseline"]
        ds_kaggle = [r for r in ds_results if r["source_type"] == "kaggle"]

        bl_scores = [r["avg_score"] for r in ds_baselines
                     if r.get("status") == "completed" and "avg_score" in r]
        kg_scores = [r["avg_score"] for r in ds_kaggle
                     if r.get("status") == "completed" and "avg_score" in r]

        # 确定方向（越大越好还是越小越好）
        # 默认maximize；从已有的evaluator获取方向
        metric_direction = "maximize"  # 默认，可从evaluator获取

        ds_report = {
            "baseline_count": len(ds_baselines),
            "kaggle_count": len(ds_kaggle),
            "baseline_success": len(bl_scores),
            "kaggle_success": len(kg_scores),
            "metric_direction": metric_direction,
        }
        if bl_scores:
            ds_report["baseline_mean"] = round(float(np.mean(bl_scores)), 6)
            ds_report["baseline_best"] = round(float(np.max(bl_scores)), 6)
        if kg_scores:
            ds_report["kaggle_mean"] = round(float(np.mean(kg_scores)), 6)
            ds_report["kaggle_best"] = round(float(np.max(kg_scores)), 6)
        if bl_scores and kg_scores:
            ds_report["kaggle_vs_baseline"] = round(
                float(np.mean(kg_scores) - np.mean(bl_scores)), 6)

        # 每个配置的详细得分
        ds_report["configs"] = []
        for r in ds_results:
            entry = {
                "config_id": r.get("config_id",""), "algo_name": r.get("algo_name",""),
                "source_type": r.get("source_type",""), "status": r.get("status",""),
                "avg_score": r.get("avg_score"), "std_score": r.get("std_score"),
            }
            if "error" in r: entry["error"] = r["error"][:200]
            if "competition" in r: entry["competition"] = r["competition"]
            ds_report["configs"].append(entry)
        report["per_dataset"][ds] = ds_report

    # ---- 构建 beat-baseline 摘要 ----
    # 对每个Kaggle配置，记录它在哪些数据集上超过了基线最佳
    best_baseline_per_ds = {}
    for ds in datasets_seen:
        dr = report["per_dataset"].get(ds, {})
        if "baseline_best" in dr:
            best_baseline_per_ds[ds] = dr["baseline_best"]

    beat_summary = {}
    for r in kaggle_results:
        if r.get("status") != "completed" or "avg_score" not in r:
            continue
        ds = r["dataset"]
        cid = r["config_id"]
        algo = r.get("algo_name", "")
        comp = r.get("competition", "")
        avg = r.get("avg_score", 0)
        bb = best_baseline_per_ds.get(ds)
        if bb is None:
            continue

        # 判断是否超过基线（默认越大越好）
        beats = avg >= bb
        if beats:
            if cid not in beat_summary:
                beat_summary[cid] = {
                    "config_id": cid, "algo_name": algo, "competition": comp,
                    "hyperparams": {},
                    "datasets_beat": {}, "datasets_total": 0,
                }
            beat_summary[cid]["datasets_beat"][ds] = {
                "score": round(float(avg), 6),
                "baseline_best": round(float(bb), 6),
                "improvement": round(float(avg - bb), 6),
            }
            beat_summary[cid]["datasets_total"] += 1

    report["beat_baseline_summary"] = {
        "total_configs_beat_baseline": len(beat_summary),
        "configs": sorted(beat_summary.values(), key=lambda x: -len(x["datasets_beat"])),
    }
    report["best_baseline_per_dataset"] = best_baseline_per_ds

    # 全局统计
    all_bl_scores = [r["avg_score"] for r in baseline_results
                     if r.get("status")=="completed" and "avg_score" in r]
    all_kg_scores = [r["avg_score"] for r in kaggle_results
                     if r.get("status")=="completed" and "avg_score" in r]
    if all_bl_scores:
        report["baseline_overall"] = {
            "mean": round(float(np.mean(all_bl_scores)),6),
            "std": round(float(np.std(all_bl_scores)),6),
            "best": round(float(np.max(all_bl_scores)),6),
            "worst": round(float(np.min(all_bl_scores)),6),
        }
    if all_kg_scores:
        report["kaggle_overall"] = {
            "mean": round(float(np.mean(all_kg_scores)),6),
            "std": round(float(np.std(all_kg_scores)),6),
            "best": round(float(np.max(all_kg_scores)),6),
            "worst": round(float(np.min(all_kg_scores)),6),
        }

    bl_ok = sum(1 for r in baseline_results if r.get("status")=="completed")
    kg_ok = sum(1 for r in kaggle_results if r.get("status")=="completed")
    report["success_rate"] = {
        "baseline": f"{bl_ok}/{len(baseline_results)}" if baseline_results else "N/A",
        "kaggle": f"{kg_ok}/{len(kaggle_results)}" if kaggle_results else "N/A",
    }

    return report


# ============================================================
# 主流程
# ============================================================

def main():
    start_time = time.time()
    logger.info("=" * 60)
    logger.info("Kaggle配置质量评估")
    logger.info("=" * 60)

    os.makedirs(EVAL_DIR, exist_ok=True)

    # 1. 收集
    logger.info("[步骤1] 收集Kaggle配置...")
    kaggle_configs = collect_kaggle_configs()
    if not kaggle_configs:
        logger.error("没有找到合格的Kaggle配置，请先运行 2_fetch_kaggle.py")
        return None

    # 去重
    seen = set()
    unique_configs = []
    for kc in kaggle_configs:
        key = (kc["algo_name"], json.dumps(kc["hyperparams"], sort_keys=True))
        if key not in seen:
            seen.add(key)
            unique_configs.append(kc)
    logger.info("去重后: %d → %d 个配置", len(kaggle_configs), len(unique_configs))
    kaggle_configs = unique_configs

    algo_counts = {}
    for kc in kaggle_configs:
        algo_counts[kc["algo_name"]] = algo_counts.get(kc["algo_name"], 0) + 1
    logger.info("算法分布: %s", dict(sorted(algo_counts.items(), key=lambda x: -x[1])))

    from paths import config_list_path
    cl_path = config_list_path()
    with open(cl_path, "w") as f:
        json.dump(kaggle_configs, f, indent=2, ensure_ascii=False)
    logger.info("配置清单: %s", cl_path)

    # 2. 运行评估（每个竞赛用自己的数据集）
    comps_with_data = len(set(c["competition"] for c in kaggle_configs if c["data_available"]))
    logger.info("[步骤2] 对 %d 个有数据集的竞赛进行评估...", comps_with_data)
    all_results = run_evaluation(kaggle_configs)

    # 3. 保存结果
    logger.info("[步骤3] 保存结果...")
    clean_results = []
    for r in all_results:
        clean = {}
        for k, v in r.items():
            if isinstance(v, (np.floating, np.integer)):
                clean[k] = float(v)
            elif isinstance(v, np.ndarray):
                clean[k] = v.tolist()
            else:
                clean[k] = v
        clean_results.append(clean)

    er_path = eval_results_path()
    with open(er_path, "w") as f:
        json.dump(clean_results, f, indent=2, ensure_ascii=False)
    logger.info("评估结果: %s (%d条)", er_path, len(clean_results))

    # 5. 生成报告
    logger.info("[步骤5] 生成质量报告...")
    report = generate_report(clean_results)
    report["elapsed_seconds"] = round(time.time() - start_time, 1)
    report["config_stats"] = {
        "total_kaggle_configs": len(kaggle_configs),
        "algo_distribution": algo_counts,
    }
    # 添加 best_baseline_per_dataset 供 convert 步骤使用
    report["best_baseline_per_dataset"] = {}
    for ds_name, dsr in report.get("per_dataset", {}).items():
        if "baseline_best" in dsr:
            report["best_baseline_per_dataset"][ds_name] = dsr["baseline_best"]

    qr_path = quality_report_path()
    with open(qr_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    logger.info("质量报告: %s", qr_path)

    # 6. 摘要
    beat_total = len(report.get("beat_baseline_summary", {}).get("configs", []))
    logger.info("")
    logger.info("=" * 60)
    logger.info("质量评估摘要")
    logger.info("=" * 60)
    logger.info("总评估次数: %d", report["summary"]["total_evaluations"])
    logger.info("成功率: 基线 %s, Kaggle %s",
                report["success_rate"]["baseline"], report["success_rate"]["kaggle"])
    logger.info("超过基线的配置数: %d", beat_total)
    if "baseline_overall" in report:
        logger.info("基线得分均值=%.4f", report["baseline_overall"]["mean"])
    if "kaggle_overall" in report:
        logger.info("Kaggle得分均值=%.4f", report["kaggle_overall"]["mean"])
    logger.info("总耗时: %.1f 秒", time.time() - start_time)
    logger.info("结果: %s", EVAL_DIR)

    return report


if __name__ == "__main__":
    main()
