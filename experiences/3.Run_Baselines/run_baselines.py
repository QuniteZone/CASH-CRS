"""
run_baselines.py — 在测试集上运行 RS / BO / AMG 基线并统一评估

流程：
  1. 从 test_sets.json 加载测试数据集列表
  2. 对每个数据集：
     a. 用 preprocess_data() 预处理（与 Phase 3 一致）
     b. 对 RS / BO / AMG 各跑 50 次 HPO 迭代
        - HPO 内部使用基线框架的 train_model（单次 80/20 split）
     c. 从历史记录中提取 loss 最低的配置
     d. 用 evaluate_model() 重新评估（3 seeds × 80/20，与 Phase 3 一致）
     e. 评估默认参数基线算法（BASELINE_*）
     f. 保存 _evaluation.json（与 Phase 3 完全兼容的格式）
  3. 输出可直接被 Phase 4（score_weights.py）读取

用法:
    cd experiences/3.Run_Baselines
    python run_baselines.py
    python run_baselines.py --max-datasets 5   # 仅处理前 5 个（测试用）

常用命令:
    conda activate /home/qinguozhong/acmis_qgz/python_env/CASH31006_2
    cd /home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/experiences/3.Run_Baselines
    python run_baselines.py --skip-large --resume --workers 4     # 中小规模，断点续跑，4并行
    python run_baselines.py --only-small --resume --workers 4     # 仅 small，断点续跑，4并行






    
"""

import sys
import os
import json
import time
import logging
import argparse
import copy

import numpy as np
import pandas as pd

# ── 路径注入 ──────────────────────────────────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "../.."))
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "Baselines"))

from sklearn.model_selection import train_test_split

# ── CRS / Phase 3 组件 ──
from Utils.config_loader import load_config
from Utils.algorithm_evaluator import preprocess_data, evaluate_model
from Utils.algorithm_registry import instantiate_model, set_device, set_n_jobs
from Utils.json_utils import save_json

# ── Baselines HPO 组件 ──
from baselines.core.search_space import build_search_space
from baselines.core.history import TrialHistory
from baselines.core.trainer import train_model, _extract_model_params
from baselines.core.types import ExperimentConfig, RunJob, RunValue, TrialInfo, TrialValue, StopWatch, Steps
from baselines.core.models import build_model_from_config, _map_autosklearn_params
from baselines.hpo import load_hpo_method
from baselines.core.utils import enable_numpy_reproduce

# ══════════════════════════════════════════════════════════════
#  常量
# ══════════════════════════════════════════════════════════════

def _make_json_safe(obj):
    """递归将 numpy 类型转换为 JSON 可序列化的 Python 原生类型。"""
    if isinstance(obj, dict):
        return {k: _make_json_safe(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_make_json_safe(v) for v in obj]
    elif isinstance(obj, tuple):
        return [_make_json_safe(v) for v in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return _make_json_safe(obj.tolist())
    elif isinstance(obj, np.bool_):
        return bool(obj)
    return obj

EVAL_SEEDS = [42, 7, 15]       # 与 Phase 3 一致
EVAL_TEST_SIZE = 0.2           # 与 Phase 3 一致
HPO_SEED = 42                  # HPO 内部随机种子
MAX_ITERATIONS = 50            # 每种基线方法的迭代次数

# AMG LLM 配置（与 run_all_baselines.py 一致）
LLM_API_KEY = os.environ.get("AMG_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
LLM_BASE_URL = "https://api.openai-proxy.org/v1"
LLM_MODEL_NAME = "gpt-4o-mini"

log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════
#  日志
# ══════════════════════════════════════════════════════════════

def _setup_logging(log_dir: str) -> str:
    """配置日志：文件 + 控制台。"""
    os.makedirs(log_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"baselines_{timestamp}.log")

    root = logging.getLogger()
    if root.handlers:
        return log_path

    root.setLevel(logging.INFO)
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = logging.FileHandler(log_path)
    fh.setFormatter(fmt)
    root.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    root.addHandler(sh)

    log.info("日志文件: %s", log_path)
    return log_path


# ══════════════════════════════════════════════════════════════
#  默认参数基线算法评估
# ══════════════════════════════════════════════════════════════

# 与 Config/default.yaml baseline.algorithm_configs 保持一致的默认参数
DEFAULT_BASELINES = {
    "RandomForest": {
        "n_estimators": 100, "max_depth": 10, "random_state": 42,
    },
    "XGBoost": {
        "n_estimators": 100, "max_depth": 6, "learning_rate": 0.1,
        "random_state": 42,
    },
    "SVM": {"C": 1.0, "kernel": "rbf", "random_state": 42},
    "LogisticRegression": {
        "C": 1.0, "max_iter": 1000, "random_state": 42,
    },
    "MLP": {
        "hidden_layer_sizes": [100], "max_iter": 300, "random_state": 42,
    },
}


def evaluate_default_baseline(
    algo_name: str,
    params: dict,
    X_full: pd.DataFrame,
    y_full: pd.Series,
    is_classification: bool,
) -> dict:
    """用 instantiate_model + evaluate_model 评估一个默认基线算法。

    返回 dict，格式与 Phase 3 的 evaluate_single_config 输出一致。
    """
    try:
        model = instantiate_model(
            algo_name, params, is_classification,
            n_features=X_full.shape[1],
        )
        if model is None:
            return {
                "status": "failed",
                "config_id": f"BASELINE_{algo_name}",
                "error": f"instantiate_model returned None for {algo_name}",
            }
        result = evaluate_model(
            model, X_full, y_full, is_classification,
            seeds=EVAL_SEEDS, test_size=EVAL_TEST_SIZE,
            _suppress_log=True,
        )
        result["config_id"] = f"BASELINE_{algo_name}"
        result["algorithm"] = algo_name
        return result
    except Exception as e:
        return {
            "status": "failed",
            "config_id": f"BASELINE_{algo_name}",
            "error": str(e)[:300],
        }


# ══════════════════════════════════════════════════════════════
#  单种 HPO 方法运行
# ══════════════════════════════════════════════════════════════

def run_hpo_method(
    method: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    X_full: pd.DataFrame,
    y_full: pd.Series,
    is_classification: bool,
    task_type: str,
    dataset_name: str,
    metric: str,
    csv_path: str = "",
    target_col: str = "target",
) -> dict:
    """运行单个 HPO 方法（RS / BO / AMG），返回最佳配置的评估结果。

    流程：
      1. 初始化 HPO 优化器 + 搜索空间
      2. ask → train_model → tell × 50 次
      3. 从 history 中找 loss 最低的 config
      4. 用 build_model_from_config 构建模型
      5. 用 evaluate_model() 做最终评估（3 seeds，与 Phase 3 一致）

    Parameters
    ----------
    method : "RS", "BO" 或 "AMG"
    X_train, y_train, X_test, y_test : HPO 内部用的训练/测试数据（numpy）
    X_full, y_full : 用于最终评估的完整数据（pd.DataFrame / pd.Series）
    """
    # ── AMG 需要提前注入 LLM 配置（模块级全局变量）──
    if method == "AMG":
        import baselines.hpo.amg as _amg
        _amg.LLM_API_KEY = LLM_API_KEY
        _amg.LLM_BASE_URL = LLM_BASE_URL
        _amg.LLM_MODEL_NAME = LLM_MODEL_NAME

    exp_config = ExperimentConfig(
        dataset=dataset_name,
        max_iterations=MAX_ITERATIONS,
        metric=metric,
        task_type=task_type,
        hpo_method=method,
        random_state=HPO_SEED,
        csv_path=csv_path,
        csv_target_col=target_col,
    )

    # 搜索空间
    cs = build_search_space(seed=HPO_SEED, task_type=task_type)

    # HPO 基础设施
    watch = StopWatch()
    history = TrialHistory(
        cs=cs, seed=HPO_SEED,
        stop_watch=watch, exp_config=exp_config,
    )
    optimizer = load_hpo_method(method, history=history, cs=cs, exp_config=exp_config)

    # ── HPO 主循环 ──
    for _ in range(MAX_ITERATIONS):
        info = optimizer.ask()
        run_value = train_model(RunJob(
            X_train=X_train, y_train=y_train,
            X_test=X_test, y_test=y_test,
            metric=metric, config=info.config, cs=cs,
            seed=HPO_SEED, exp_config=exp_config,
            task_type=task_type,
        ))
        history.add(info.config, run_value)
        optimizer.tell(
            info,
            TrialValue(cost=run_value.default, time=run_value.elapsed_seconds),
        )

    # ── 找 loss 最低的有效配置 ──
    targets = [t.default for t in history.targets]
    valid = [i for i, v in enumerate(targets) if np.isfinite(v)]
    if not valid:
        return {
            "status": "failed",
            "config_id": f"{method}_best",
            "error": "all 50 trials failed",
        }

    best_idx = valid[int(np.argmin([targets[i] for i in valid]))]
    best_config = history.configs[best_idx]
    best_loss = targets[best_idx]
    choice = best_config.get("__choice__", "random_forest")

    # 提取超参数（原始 autosklearn 命名）
    raw_params = _extract_model_params(best_config, choice)

    # ── 构建模型（build_model_from_config 内部处理参数映射）──
    try:
        model = build_model_from_config(
            choice, raw_params, seed=HPO_SEED,
            task_type=task_type, n_features=X_full.shape[1],
        )
    except Exception as e:
        return {
            "status": "failed",
            "config_id": f"{method}_best",
            "error": f"build_model_from_config failed: {e}",
        }

    # ── 用 Phase 3 一致的 evaluate_model 做最终评估 ──
    result = evaluate_model(
        model, X_full, y_full, is_classification,
        seeds=EVAL_SEEDS, test_size=EVAL_TEST_SIZE,
        _suppress_log=True,
    )

    # 附加元信息
    result["config_id"] = f"{method}_best"
    result["algorithm"] = choice
    result["best_hpo_loss"] = round(float(best_loss), 6)
    # 把参数转成可序列化的格式（映射为 sklearn 命名，便于阅读）
    try:
        mapped = _map_autosklearn_params(
            choice, dict(raw_params), n_features=X_full.shape[1],
        )
        result["hyperparams"] = {k: v for k, v in mapped.items()
                                  if not isinstance(v, (np.ndarray, list)) or len(str(v)) < 200}
    except Exception:
        result["hyperparams"] = {k: str(v)[:100] for k, v in raw_params.items()}

    return result


# ══════════════════════════════════════════════════════════════
#  单个数据集处理
# ══════════════════════════════════════════════════════════════

def process_dataset(
    ds_info: dict,
    output_dir: str,
    source_dir: str,
) -> tuple:
    """处理一个数据集：跑所有基线方法 + 默认基线，保存 evaluation JSON。"""
    file_name = ds_info["file_name"]
    ds_name = file_name.rsplit(".", 1)[0]
    task_type = ds_info["task_type"]
    is_classification = task_type == "classification"
    csv_path = os.path.join(source_dir, file_name)

    out_file = os.path.join(output_dir, f"{ds_name}_evaluation.json")
    if os.path.exists(out_file):
        return file_name, "skipped", None
    if not os.path.exists(csv_path):
        return file_name, "err", f"CSV not found: {csv_path}"

    log.info("[RUN] %s  (%s, %s)", file_name, task_type, ds_info.get("size_bucket", "?"))

    # ── 1. 预处理（Phase 3 方式，用于最终评估）──
    try:
        df = pd.read_csv(csv_path)
        X_full, y_full = preprocess_data(df, is_classification)
    except Exception as e:
        log.error("  preprocess_data 失败: %s", e)
        return file_name, "err", f"preprocess failed: {e}"

    # ── 2. 创建 HPO 用的一次性 80/20 split ──
    try:
        stratify = y_full if is_classification else None
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_full, y_full, test_size=EVAL_TEST_SIZE,
            random_state=HPO_SEED, stratify=stratify,
        )
        # 转为 numpy（train_model 需要）
        X_tr_np = np.asarray(X_tr, dtype=np.float64)
        y_tr_np = np.asarray(y_tr)
        X_te_np = np.asarray(X_te, dtype=np.float64)
        y_te_np = np.asarray(y_te)
    except Exception as e:
        log.error("  train_test_split 失败: %s", e)
        return file_name, "err", f"split failed: {e}"

    # ── HPO 优化指标 ──
    hpo_metric = "f1" if is_classification else "mse"

    # ── AMG 需要原始 CSV 路径提取元特征 ──
    target_col = ds_info.get("target_col", df.columns[-1])
    drop_cols = ds_info.get("drop_cols", None)

    # ── 3. 运行三种 HPO 方法 ──
    results = {}
    for method in ["RS", "BO", "AMG"]:
        t0 = time.time()
        log.info("  [%s] %d iters ...", method, MAX_ITERATIONS)
        try:
            result = run_hpo_method(
                method,
                X_tr_np, y_tr_np, X_te_np, y_te_np,
                X_full, y_full,
                is_classification, task_type, ds_name, hpo_metric,
                csv_path=csv_path, target_col=target_col,
            )
            elapsed = time.time() - t0
            mark = "+" if result.get("status") == "completed" else "x"
            score = result.get("avg_score", result.get("error", "?"))
            log.info("  %s [%s] %s  (%.1fs)", mark, method, score, elapsed)
        except Exception as e:
            elapsed = time.time() - t0
            log.error("  x [%s] %s  (%.1fs)", method, str(e)[:200], elapsed)
            result = {
                "status": "failed",
                "config_id": f"{method}_best",
                "error": str(e)[:300],
            }
        results[f"{method}_best"] = result

    # ── 4. 评估默认基线算法 ──
    for algo_name, params in DEFAULT_BASELINES.items():
        log.info("  [BASELINE] %s ...", algo_name)
        try:
            result = evaluate_default_baseline(
                algo_name, params, X_full, y_full, is_classification,
            )
            cid = f"BASELINE_{algo_name}"
            mark = "+" if result.get("status") == "completed" else "x"
            score = result.get("avg_score", result.get("error", "?"))
            log.info("  %s %s: %s", mark, cid, score)
            results[cid] = result
        except Exception as e:
            log.error("  x BASELINE_%s: %s", algo_name, str(e)[:200])
            results[f"BASELINE_{algo_name}"] = {
                "status": "failed",
                "error": str(e)[:300],
            }

    # ── 5. 归一化范围（与 Phase 3 相同）──
    succ = sum(1 for r in results.values() if r.get("status") == "completed")
    fail = len(results) - succ

    all_scores = [
        r["avg_score"]
        for r in results.values()
        if r.get("status") == "completed" and "avg_score" in r
    ]
    norm = {"method": "min_max"}
    if all_scores:
        norm["min_score_value"] = round(float(min(all_scores)), 6)
        norm["max_score_value"] = round(float(max(all_scores)), 6)
    else:
        norm["min_score_value"] = 0.0
        norm["max_score_value"] = 1.0

    # ── 6. 保存 ──
    output = {
        "dataset_id": ds_name,
        "file_name": file_name,
        "task_type": task_type,
        "evaluation": {
            "total_configs_tested": len(results),
            "successful": succ,
            "failed": fail,
            "results": results,
            "normalization": norm,
        },
    }

    os.makedirs(output_dir, exist_ok=True)
    save_json(_make_json_safe(output), out_file)
    log.info(
        "[DONE] %s: %d configs (%d OK, %d failed)",
        file_name, len(results), succ, fail,
    )
    return file_name, "ok", None


def _report_progress(done, total, success, failed, skipped, start_time):
    """输出进度报告。"""
    elapsed = time.time() - start_time
    avg_per = elapsed / done if done > 0 else 0
    remain = avg_per * (total - done)
    log = logging.getLogger(__name__)
    log.info(
        "进度: %d/%d (OK %d, err %d, skip %d) | "
        "耗时 %.1f min | 预估剩余 %.0f min",
        done, total, success, failed, skipped,
        elapsed / 60, remain / 60,
    )

# ══════════════════════════════════════════════════════════════
#  并行 Worker（模块级函数，确保 ProcessPoolExecutor 可 pickle）
# ══════════════════════════════════════════════════════════════

def _dataset_worker(packed: tuple) -> tuple:
    """处理单个数据集（用于 ProcessPoolExecutor）。"""
    ds_info, output_dir, source_dir = packed
    set_n_jobs(1)  # 每个 worker 单线程，避免 CPU 争抢
    try:
        return process_dataset(ds_info, output_dir, source_dir)
    except Exception as e:
        import traceback
        return ds_info["file_name"], "err", traceback.format_exc()


# ══════════════════════════════════════════════════════════════
#  主入口
# ══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="在测试集上运行 RS/BO/AMG 基线并生成 Phase 3 兼容的评估结果",
    )
    parser.add_argument(
        "--max-datasets", type=int, default=None,
        help="处理的数据集数量上限（调试用）",
    )
    parser.add_argument(
        "--start-idx", type=int, default=0,
        help="起始数据集索引（默认0，跳过前N个）",
    )
    parser.add_argument(
        "--workers", type=int, default=4,
        help="并行 worker 数（默认4，设为1时串行执行）",
    )
    parser.add_argument(
        "--skip-large", action="store_true",
        help="跳过 size_bucket=large 的数据集",
    )
    parser.add_argument(
        "--only-small", action="store_true",
        help="仅运行 size_bucket=small 的数据集",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="跳过已完成的输出文件",
    )
    args = parser.parse_args()

    # 加载全局配置（获取数据集目录等）
    config = load_config()
    source_dir = config["datasets"]["source_dir"]

    # 设备 / 线程配置（与 Phase 3 一致）
    set_device(config.get("evaluation", {}).get("device", "cpu"))
    set_n_jobs(config.get("evaluation", {}).get("n_jobs", 2))

    # 输出 / 日志目录
    output_dir = os.path.join(_SCRIPT_DIR, "outputs")
    log_dir = os.path.join(_SCRIPT_DIR, "logs")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    _setup_logging(log_dir)

    # ── 加载测试集列表 ──
    test_sets_path = config["paths"]["test_sets"]
    with open(test_sets_path, "r", encoding="utf-8") as f:
        ts_data = json.load(f)
    test_sets = (
        ts_data if isinstance(ts_data, list)
        else ts_data.get("test_sets", [])
    )

    log.info("=" * 60)
    log.info("  RS / BO / AMG 基线评估")
    log.info("  测试集: %s  (%d 个数据集)", test_sets_path, len(test_sets))
    log.info("  迭代次数: %d", MAX_ITERATIONS)
    log.info("  种子: %s", EVAL_SEEDS)
    log.info("  输出: %s", output_dir)
    log.info("=" * 60)

    if args.only_small:
        before = len(test_sets)
        test_sets = [d for d in test_sets if d.get("size_bucket", "") == "small"]
        skipped = before - len(test_sets)
        log.info("  仅 small: 过滤掉 %d 个, 剩余 %d 个", skipped, len(test_sets))

    if args.skip_large:
        before = len(test_sets)
        test_sets = [d for d in test_sets if d.get("size_bucket", "") != "large"]
        skipped = before - len(test_sets)
        log.info("  跳过 %d 个 large 数据集, 剩余 %d 个", skipped, len(test_sets))

    if args.start_idx > 0:
        test_sets = test_sets[args.start_idx:]
        log.info("  跳过前 %d 个, 剩余 %d 个", args.start_idx, len(test_sets))

    if args.max_datasets:
        test_sets = test_sets[:args.max_datasets]
        log.info("  限制前 %d 个数据集", args.max_datasets)

    workers = args.workers
    log.info("  Workers: %d", workers)
    if not args.resume:
        log.info("  注意: --resume 未指定，已有输出会被跳过")

    # ── 并行 / 串行处理 ──
    success = failed = skipped = 0
    start_time = time.time()

    if workers <= 1 or len(test_sets) <= 1:
        # ── 串行模式（单数据集也用串行）──
        for i, ds_info in enumerate(test_sets, 1):
            fname, status, extra = process_dataset(ds_info, output_dir, source_dir)
            if status == "ok":
                success += 1
            elif status == "err":
                failed += 1
                if extra:
                    log.error("  !! %s: %s", fname, extra)
            elif status == "skipped":
                skipped += 1
            _report_progress(i, len(test_sets), success, failed, skipped, start_time)
    else:
        # ── 并行模式（ProcessPoolExecutor）──
        import concurrent.futures
        from concurrent.futures import ProcessPoolExecutor, as_completed

        tasks = [(ds_info, output_dir, source_dir) for ds_info in test_sets]
        log.info("  启动 %d 个 worker 并行处理 %d 个数据集 ...", workers, len(tasks))

        # 设置每个 worker 的 n_jobs=1 在线程初始化时已做（_dataset_worker）
        executor = ProcessPoolExecutor(max_workers=workers)
        fut_map = {executor.submit(_dataset_worker, t): t[0]["file_name"] for t in tasks}

        done_count = 0
        try:
            for fut in as_completed(fut_map):
                done_count += 1
                fname, status, extra = fut.result()
                if status == "ok":
                    success += 1
                elif status == "err":
                    failed += 1
                    if extra:
                        log.error("  !! %s: %s", fname, str(extra)[:300])
                elif status == "skipped":
                    skipped += 1

                if done_count % 5 == 0 or done_count == len(test_sets):
                    _report_progress(done_count, len(test_sets), success, failed, skipped, start_time)
        except KeyboardInterrupt:
            log.warning("  收到 Ctrl+C，正在取消未完成的任务...")
            for f in fut_map:
                f.cancel()
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        finally:
            executor.shutdown(wait=True)

    elapsed = time.time() - start_time
    log.info("=" * 60)
    log.info("  全部完成!")
    log.info("  成功: %d, 失败: %d, 跳过: %d", success, failed, skipped)
    log.info("  总耗时: %.1f 分钟 (%.0f 秒)", elapsed / 60, elapsed)
    log.info("  输出目录: %s", output_dir)
    log.info("=" * 60)


if __name__ == "__main__":
    main()
