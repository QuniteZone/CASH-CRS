"""
4.blackbox_weight_optimization.py — 端到端黑箱优化 CRS 相似度权重（真实评估版）

========================== 运行命令 ==========================
# 在脚本所在目录 (8.元特征情况分析/) 下运行

# ── 后台运行（推荐）──
cd /home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/experiences/2.CRSHyperparameterOptimization/test_原因分析与改进/8.元特征情况分析

nohup env \
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLAS_NUM_THREADS=1 \
/home/qinguozhong/acmis_qgz/python_env/CASH31006_2/bin/python \
4.blackbox_weight_optimization.py \
--n_targets 120 --val_ratio 0.2 --method cma --max_iter 20 --K 5 \
> 4.blackbox_weight_optimization_nohup.log 2>&1 &
echo "PID: $!"

# ── 快捷测试（少量 target + DE 全局搜索，避免 nelder 陷入平坦区）──
nohup env \
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLAS_NUM_THREADS=1 \
/home/qinguozhong/acmis_qgz/python_env/CASH31006_2/bin/python \
4.blackbox_weight_optimization.py \
--n_targets 10 --val_ratio 0.2 --method de --max_iter 5 --K 3 --timeout_minutes 2 \
> 4.blackbox_weight_optimization_nohup.log 2>&1 &

========================== 进程管理 ==========================

# ── 查看进程 ──
ps aux | grep 4.blackbox_weight_optimization.py | grep -v grep

# ── 杀死进程 ──
pkill -f "4.blackbox_weight_optimization.py"

# ── 检查进程是否还活着 ──
ps -p <PID> -o pid,stat,%cpu,%mem,etime,rss

========================== 查看日志与进度 ==========================

# ── 实时查看内部日志（带时间戳 + 进度信息）──
tail -f 黑盒优化/20260718第5次运行结果/4.blackbox_weight_optimization.log

# ── 查看 stderr 输出（模型训练警告等）──
tail -f 4.blackbox_weight_optimization_nohup.log

# ── 查看评估缓存进度（实时反映已评估的配置数）──
#    将 <OUTPUT_DIR> 替换为实际目录名（见脚本顶部 OUTPUT_DIR_NAME）
python3 -c "import json; d=json.load(open('黑盒优化/<OUTPUT_DIR>/eval_cache.json')); print(f'Cache: {len(d)} entries')"

# ── 查看优化历史（每次评估的得分）──
tail -20 黑盒优化/<OUTPUT_DIR>/黑箱优化_历史_真实评估.csv

========================== 核心流程 ==========================

核心流程:
  1. 选取 ~100 个测试数据集（分层采样，复用 1_select_test_datasets.py 逻辑）
  2. 按 --val_ratio 划分为 训练集 + 验证集（分层采样保持分布一致）
  3. 对每个6维权重向量 w:
     Phase 1: 多视图加权 S_sim = Σ(w_v × S_v) → top-k 相似数据集
     Phase 2: config_quality 排序 + n_push 同源约束 → top-k 配置
     Phase 3: 实际训练评估推荐配置（扁平化 ThreadPool 并行，借鉴 3_run_configs.py）
     → AvgRealPerf@K 作为优化目标（在训练集上计算）
  4. CMA-ES / DE / Nelder-Mead 搜索最优6视图权重（仅在训练集上优化）
  5. 独立验证集评估: 用最优权重在验证集上重新评估，输出验证集指标

缓存策略:
  同一 (target, config_id) 只训练一次（固定 seeds 结果确定），
  跨迭代缓存避免重复训练（训练集 + 验证集共享缓存），
  每 500 个配置增量保存缓存，防止崩溃丢失进度。

验证集（--val_ratio）:
  默认 0.2（80% 训练, 20% 验证），设为 0 禁用。
  验证集完全不参与优化，只用于最终独立评估，
  是检验过拟合的核心指标。

优化方法说明:
    - cma (默认): 协方差自适应进化策略，全局搜索能力强，推荐。
    - de: 差分进化，全局搜索，适合少量数据集快速测试。
    - nelder: Nelder-Mead 单纯形法，局部搜索。
      注意：6视图权重优化是离散排序问题，默认5%扰动太微小，
      脚本已自动设为 ±0.2 宽初始单纯形 + 禁用 fatol 过早收敛。
      即使如此，少量数据集 (n_targets<50) 下 Nelder-Mead 仍易陷入"平坦区"，
      建议优先使用 cma 或 de。

用法:
    python 4.blackbox_weight_optimization.py
    python 4.blackbox_weight_optimization.py --method cma --max_iter 20
    python 4.blackbox_weight_optimization.py --method de --max_iter 10
    python 4.blackbox_weight_optimization.py --n_targets 20 --val_ratio 0.2 --max_iter 5
    python 4.blackbox_weight_optimization.py --n_targets 100 --val_ratio 0  # 无验证集
"""
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

import os
import sys
import json
import time
import glob
import random
import pickle
import argparse
import traceback
from datetime import datetime
from collections import OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

# ── 项目路径 ──
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../"))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from Utils.config_loader import load_config
from Utils.json_utils import save_json, load_json
from Utils.data_utils import get_dataset_series, get_datasets_task_type
from Utils.algorithm_registry import get_registry, instantiate_model, set_device, set_n_jobs, assign_gpu
from Utils.algorithm_evaluator import (
    preprocess_data, evaluate_model, evaluate_single_config,
    EVAL_SEEDS, EVAL_TEST_SIZE,
)
from DATA.Storage.feature_extraction import extract_features, load_meta_cache, _META_CACHE
from DATA.Storage.retrieval import (
    compute_sim, build_compatible_algos,
    generate_baselines, csv_name_to_kb_name,
)
from DATA.Storage.kb_index import build_kb_index

# ── 输出目录 ──
EXP_DIR = os.path.dirname(os.path.abspath(__file__))
# 可修改此变量来更改输出子目录名称（例如改成 "20260715第2次运行结果"）
OUTPUT_DIR_NAME = "20260718第5次运行结果"
EXP_SUBDIR = os.path.join(EXP_DIR, "黑盒优化", OUTPUT_DIR_NAME)

# =====================================================================
# 日志
# =====================================================================
_log_file = None
_log_path = os.path.join(EXP_SUBDIR, "4.blackbox_weight_optimization.log")
_start_time = None
_eval_count = 0
_best_score_global = -np.inf
_baseline_score = None  # 基线得分，用于 evaluate_weights 日志对比
_best_weights_global = None
_eval_history = []
_last_progress_time = 0
_progress_interval = 60  # 秒
_opt_start_time = None


def _log(msg, with_ts=True):
    """带时间戳的日志输出。"""
    line = str(msg)
    if with_ts:
        now = datetime.now()
        elapsed = ""
        if _start_time is not None:
            dt = time.time() - _start_time
            elapsed = f" [+{dt:.0f}s]"
        ts = f"[{now.strftime('%H:%M:%S')}{elapsed}]"
        full_line = f"{ts} {line}"
    else:
        full_line = line
    print(full_line, flush=True)
    if _log_file:
        _log_file.write(full_line + "\n")
        _log_file.flush()


def _check_progress(score):
    """定期打印优化进度。"""
    global _last_progress_time
    now = time.time()
    if now - _last_progress_time >= _progress_interval:
        _last_progress_time = now
        elapsed = now - _opt_start_time if _opt_start_time else 0
        _log(f"    [进度] 评估={_eval_count}, 当前={score:.6f}, "
             f"最优={_best_score_global:.6f}, 已用时={elapsed:.0f}s")


# =====================================================================
# Phase 1: 测试集选取（复用 1_select_test_datasets.py 逻辑）
# =====================================================================

def scan_csv_for_stratification(filepath):
    """扫描 CSV 获取分层信息。复用 1_select_test_datasets.py 逻辑。"""
    try:
        header = pd.read_csv(filepath, nrows=0)
        if len(header.columns) < 2:
            return None
        n_samples = sum(1 for _ in open(filepath, encoding="utf-8", errors="replace")) - 1
        if n_samples <= 0:
            return None
        n_features = len(header.columns) - 1
        if n_samples < 1000:
            size_bucket = "small"
        elif n_samples < 10000:
            size_bucket = "medium"
        else:
            size_bucket = "large"
        file_name = os.path.basename(filepath)
        dataset_name = os.path.splitext(file_name)[0]
        source_dir = os.path.dirname(filepath)
        openml_result = get_datasets_task_type(dataset_name, source_dir)
        task_type = openml_result["verdict"]
        target_col = openml_result["target_col"]
        return {
            "file_name": file_name, "n_samples": n_samples,
            "n_features": n_features, "task_type": task_type,
            "size_bucket": size_bucket, "target_col": target_col,
            "file_path": filepath,
        }
    except Exception:
        return None


def _load_metadata_cache_from_existing(cfg, source_dir):
    """从已有的 dataset_metadata_cache.json 加载元信息（避免重复调用 OpenML）。"""
    # 搜索已有实验目录中的缓存
    exp_base = os.path.join(PROJECT_ROOT,
                            cfg["paths"]["Experimental_HPO_Results_OutPut"],
                            cfg["paths"]["OutPut_Filename"])
    cache_path = os.path.join(exp_base, cfg["paths"]["EX_Cache"], "dataset_metadata_cache.json")
    if not os.path.exists(cache_path):
        return None
    try:
        data = load_json(cache_path)
        if data is None:
            return None
        datasets = data.get("datasets", [])
        if not datasets:
            return None
        # 补全 file_path
        for ds in datasets:
            if "file_path" not in ds:
                ds["file_path"] = os.path.join(source_dir, ds["file_name"])
        _log(f"  从已有缓存加载: {cache_path} ({len(datasets)} 个数据集)")
        return datasets
    except Exception:
        return None


def stratified_sample(datasets, strata_key, target_count, seed):
    """分层采样（精确数量）。复用 1_select_test_datasets.py 逻辑。"""
    strata_groups = defaultdict(list)
    for ds in datasets:
        key = tuple(ds[k] for k in strata_key)
        strata_groups[key].append(ds)
    rng = random.Random(seed)
    total = len(datasets)
    allocations = {}
    remainder = {}
    allocated_so_far = 0
    for key, group in sorted(strata_groups.items()):
        n = len(group)
        exact = n / total * target_count
        floor_val = max(1, int(exact))
        allocations[key] = floor_val
        remainder[key] = exact - floor_val
        allocated_so_far += floor_val
    remaining_slots = target_count - allocated_so_far
    if remaining_slots > 0:
        sorted_keys = sorted(remainder.keys(), key=lambda k: remainder[k], reverse=True)
        for i in range(remaining_slots):
            allocations[sorted_keys[i % len(sorted_keys)]] += 1
    test_set, train_set, strata_stats = [], [], {}
    for key, group in sorted(strata_groups.items()):
        total_in_layer = len(group)
        n_test = min(allocations[key], total_in_layer)
        rng.shuffle(group)
        selected = group[:n_test]
        remaining = group[n_test:]
        test_set.extend(selected)
        train_set.extend(remaining)
        strata_stats[key] = {"total": total_in_layer, "test_count": n_test,
                             "train_count": total_in_layer - n_test}
    return test_set, train_set, strata_stats


def select_test_datasets(cfg, source_dir, n_targets=100):
    """选取测试数据集。优先加载已有 test_sets.json，否则重新分层采样。"""
    os.makedirs(EXP_SUBDIR, exist_ok=True)
    test_sets_path = os.path.join(EXP_SUBDIR, "test_sets.json")

    if os.path.exists(test_sets_path):
        data = load_json(test_sets_path)
        if data and len(data.get("test_sets", [])) > 0:
            all_test_sets = data["test_sets"]
            test_sets = all_test_sets[:n_targets] if n_targets < len(all_test_sets) else all_test_sets
            _log(f"  加载已有测试集: {test_sets_path} (共 {len(all_test_sets)} 个, 使用前 {len(test_sets)} 个)")
            return test_sets

    # 优先从已有实验缓存加载元信息（避免重复调用 OpenML API）
    all_datasets = _load_metadata_cache_from_existing(cfg, source_dir)

    if all_datasets is None:
        _log(f"  扫描 CSV 文件...")
        csv_files = sorted(glob.glob(os.path.join(source_dir, "*.csv")))
        _log(f"  发现 {len(csv_files)} 个 CSV")

        all_datasets = []
        for i, fpath in enumerate(csv_files, 1):
            info = scan_csv_for_stratification(fpath)
            if info:
                all_datasets.append(info)
            if i % 50 == 0:
                _log(f"    扫描 {i}/{len(csv_files)}...")

        _log(f"  成功扫描: {len(all_datasets)} 个数据集")
    else:
        _log(f"  加载: {len(all_datasets)} 个数据集")

    strata_key = ("task_type", "size_bucket")
    if n_targets >= len(all_datasets):
        test_set = list(all_datasets)
        strata_stats = {}
    else:
        test_set, _, strata_stats = stratified_sample(
            all_datasets, strata_key, n_targets, cfg["datasets"]["random_seed"])

    # 回归测试集最少 30 个
    reg_test = [ds for ds in test_set if ds["task_type"] == "regression"]
    cls_test = [ds for ds in test_set if ds["task_type"] == "classification"]
    MIN_REG = 30
    if len(reg_test) < MIN_REG:
        train_set_full = [ds for ds in all_datasets if ds not in test_set]
        reg_train = [ds for ds in train_set_full if ds["task_type"] == "regression"]
        if reg_train and cls_test:
            deficit = min(MIN_REG - len(reg_test), len(reg_train), len(cls_test))
            rng = random.Random(cfg["datasets"]["random_seed"] + 999)
            rng.shuffle(reg_train); rng.shuffle(cls_test)
            test_set = [ds for ds in test_set if ds not in cls_test[:deficit]] + reg_train[:deficit]

    # 打印分层统计
    by_strata = defaultdict(lambda: {"total": 0, "test": 0})
    for ds in all_datasets:
        by_strata[(ds["task_type"], ds["size_bucket"])]["total"] += 1
    for ds in test_set:
        by_strata[(ds["task_type"], ds["size_bucket"])]["test"] += 1
    _log(f"  {'类型':<14} {'规模':<10} {'总数':<6} {'测试':<6}")
    for (task, size), stats in sorted(by_strata.items()):
        _log(f"  {task:<14} {size:<10} {stats['total']:<6} {stats['test']:<6}")
    _log(f"  总计: {len(test_set)} 个测试数据集")

    test_sets_out = []
    for ds in test_set:
        test_sets_out.append({
            "file_name": ds["file_name"], "task_type": ds["task_type"],
            "target_col": ds.get("target_col", ""),
            "n_samples": ds["n_samples"], "n_features": ds["n_features"],
            "size_bucket": ds["size_bucket"],
        })
    test_sets_out.sort(key=lambda x: x["file_name"])
    save_json({
        "experiment": cfg["experiment"]["name"],
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "total_datasets": len(all_datasets),
        "test_count": len(test_sets_out),
        "random_seed": cfg["datasets"]["random_seed"],
        "test_sets": test_sets_out,
    }, test_sets_path)
    _log(f"  已保存: {test_sets_path}")
    return test_sets_out


# =====================================================================
# 数据集划分（训练集 / 验证集）
# =====================================================================

def split_train_val(test_sets, val_ratio=0.2, seed=42):
    """将测试集按分层采样划分为训练集和验证集。

    保持 task_type × size_bucket 的分布比例，
    确保验证集与训练集具有相似的构成。

    Returns:
        train_sets, val_sets: 两个子集列表
    """
    if val_ratio <= 0:
        return test_sets, []

    # 按 (task_type, size_bucket) 分组
    groups = defaultdict(list)
    for i, ds in enumerate(test_sets):
        key = (ds.get("task_type", "unknown"), ds.get("size_bucket", "unknown"))
        groups[key].append(i)

    rng = random.Random(seed + 777)
    train_idx = []
    val_idx = []

    for key, indices in sorted(groups.items()):
        rng.shuffle(indices)
        n_val = max(1, round(len(indices) * val_ratio))
        # 保证每组至少有 1 个在训练集中
        if len(indices) - n_val < 1:
            n_val = len(indices) - 1 if len(indices) > 1 else 0
        val_idx.extend(indices[:n_val])
        train_idx.extend(indices[n_val:])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    train_sets = [test_sets[i] for i in train_idx]
    val_sets = [test_sets[i] for i in val_idx]

    # 打印分层统计
    _log(f"  \n[数据集划分] 训练集 {len(train_sets)} 个 + 验证集 {len(val_sets)} 个 "
         f"(val_ratio={val_ratio})")
    _log(f"  {'类型':<14} {'规模':<10} {'训练':<6} {'验证':<6}")
    all_keys = set()
    for ds in train_sets:
        all_keys.add((ds.get("task_type", "?"), ds.get("size_bucket", "?")))
    for ds in val_sets:
        all_keys.add((ds.get("task_type", "?"), ds.get("size_bucket", "?")))
    for key in sorted(all_keys):
        n_train = sum(1 for ds in train_sets
                      if ds.get("task_type") == key[0] and ds.get("size_bucket") == key[1])
        n_val = sum(1 for ds in val_sets
                    if ds.get("task_type") == key[0] and ds.get("size_bucket") == key[1])
        if n_train + n_val > 0:
            _log(f"  {key[0]:<14} {key[1]:<10} {n_train:<6} {n_val:<6}")

    return train_sets, val_sets


# =====================================================================
# 轻量 KB 查询（避免 faiss 依赖）
# =====================================================================

class _LightweightKBQuery:
    """轻量级 KB 查询，只做 SQLite KV 查找，不依赖 faiss。"""
    def __init__(self, cfg):
        import sqlite3
        db_path = os.path.join(PROJECT_ROOT, cfg["paths"]["sqlite_db"])
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self._cache = {}  # rid → record dict

    def get(self, key):
        if key in self._cache:
            return self._cache[key]
        row = self.conn.execute(
            "SELECT value FROM kv_store WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        record = json.loads(row[0])
        self._cache[key] = record
        return record

    def close(self):
        self.conn.close()


# =====================================================================
# 数据加载 + 预计算
# =====================================================================

def _obj_mem(obj):
    """计算 DataFrame/Series/ndarray 的内存字节数。"""
    if hasattr(obj, "memory_usage"):
        mu = obj.memory_usage(deep=True)
        return int(mu.sum()) if hasattr(mu, "sum") else int(mu)
    if hasattr(obj, "nbytes"):
        return obj.nbytes
    return 0


def load_all_data(cfg, test_sets):
    """加载 KB、元特征、模型权重，预计算所有与权重无关的数据。"""
    # 1. KB 索引
    _log("\n[加载 KB 索引]")
    kb_index_path = os.path.join(PROJECT_ROOT, cfg["paths"]["kb_index"])
    with open(kb_index_path, "rb") as f:
        dataset_features, records_by_ds, algo_types_list, total_records = pickle.load(f)
    _log(f"  KB: {len(dataset_features)} 数据集, {total_records:,} 记录, "
         f"{len(algo_types_list)} 算法")

    # 2. 元特征缓存
    _log("\n[加载元特征缓存]")
    meta_norm_cache_path = os.path.join(PROJECT_ROOT, cfg["paths"]["meta_norm_cache"])
    load_meta_cache(meta_norm_cache_path)
    _log(f"  缓存: {meta_norm_cache_path}")

    # 3. KB 轻量查询（避免 faiss 依赖，直接查 SQLite）
    kb_storage = _LightweightKBQuery(cfg)
    _log(f"  KB 查询已就绪")

    # 4. 预提取 target 元特征
    _log("\n[预提取 target 元特征]")
    source_dir = cfg["datasets"]["source_dir"]
    target_features = {}
    for i, ts in enumerate(test_sets):
        fname = ts["file_name"]
        csv_path = os.path.join(source_dir, fname)
        if not os.path.exists(csv_path):
            _log(f"  [!] CSV 不存在: {fname}")
            continue
        feat = extract_features(csv_path, ts["task_type"], ts.get("target_col"))
        if feat is not None:
            target_features[fname.replace(".csv", "")] = feat
        if (i + 1) % 20 == 0:
            _log(f"  {i+1}/{len(test_sets)}...")
    _log(f"  成功: {len(target_features)} / {len(test_sets)}")

    # 6. 预处理 target CSV → (X, y)
    _log("\n[预处理 target CSV 数据]")
    target_data = {}
    for ts in test_sets:
        tname = ts["file_name"].replace(".csv", "")
        if tname not in target_features:
            continue
        csv_path = os.path.join(source_dir, ts["file_name"])
        is_cls = (ts["task_type"] == "classification")
        try:
            df = pd.read_csv(csv_path)
            X, y = preprocess_data(df, is_cls)
            target_data[tname] = (X, y)
        except Exception as e:
            _log(f"  [!] 预处理失败 {tname}: {e}")
    _log(f"  成功预处理: {len(target_data)} 个 target")
    total_mem = sum(
        _obj_mem(x) + _obj_mem(y)
        for x, y in target_data.values()
    ) / 1024 / 1024
    _log(f"  内存占用: {total_mem:.0f} MB")

    return {
        "dataset_features": dataset_features,
        "records_by_ds": records_by_ds,
        "algo_types_list": algo_types_list,
        "total_records": total_records,
        "kb_storage": kb_storage,
        "target_features": target_features,
        "target_data": target_data,
    }


# =====================================================================
# 评估缓存
# =====================================================================

class EvalCache:
    """评估结果缓存: (target, config_id) → avg_score。
    固定 seeds 使结果确定性，跨迭代可复用。
    """
    def __init__(self, cache_path):
        self.cache = {}
        self.cache_path = cache_path
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                # JSON key 为 "target|config_id"
                for k, v in data.items():
                    parts = k.split("|", 1)
                    if len(parts) == 2:
                        self.cache[(parts[0], parts[1])] = v
                _log(f"  缓存加载: {len(self.cache)} 条记录")
            except Exception as e:
                _log(f"  缓存加载失败: {e}, 使用空缓存")

    def get(self, target, rid):
        return self.cache.get((target, rid))

    def put(self, target, rid, score):
        self.cache[(target, rid)] = score

    def has(self, target, rid):
        return (target, rid) in self.cache

    def save(self):
        data = {f"{t}|{r}": s for (t, r), s in self.cache.items()}
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def __len__(self):
        return len(self.cache)

    def stats(self):
        return f"缓存 {len(self.cache)} 条"


# =====================================================================
# Phase 3: 真实评估（ThreadPool + 逐配置子进程，内存高效）
# =====================================================================

# 架构设计:
#   主进程持有所有数据 (X, y) → ThreadPool 共享内存（零拷贝）
#   每个 config 在独立 fork 子进程中运行 → process.terminate() 硬超时
#   内存: 171MB (共享) + N个子进程×50MB (CoW) ≈ 几百 MB
#   对比旧设计: ProcessPool(24)×嵌套孙进程 → 4GB+ OOM

import multiprocessing as _mp

# 使用 fork 模式: 子进程继承主进程已加载的模块和数据（CoW 共享）
try:
    _mp.set_start_method("fork", force=True)
except RuntimeError:
    pass  # 已设置过


def _config_eval_process(task, result_queue):
    """子进程: 运行 evaluate_single_config，结果写入 Queue。
    通过 fork 继承主进程的模块和数据，无需重新 import。
    """
    try:
        cid, result = evaluate_single_config(task)
        result_queue.put((cid, result))
    except Exception as e:
        rid = task[5]
        result_queue.put((rid, {"status": "failed", "config_id": rid, "error": str(e)[:200]}))


def _eval_one_config_subprocess(task, timeout_sec):
    """在子进程中评估单个 config，超时则 terminate()。

    Returns:
        (config_id, score, status_str)
        status_str: "ok" | "timeout" | "failed"
    """
    rid = task[5]
    q = _mp.Queue(1)
    p = _mp.Process(target=_config_eval_process, args=(task, q))
    p.start()
    p.join(timeout=timeout_sec)

    if p.is_alive():
        p.terminate()
        p.join(timeout=5)
        if p.is_alive():
            p.kill()
            p.join(timeout=2)
        return rid, 0.0, "timeout"

    try:
        if not q.empty():
            cid, result = q.get_nowait()
            if result.get("status") == "completed" and "avg_score" in result:
                return rid, result["avg_score"], "ok"
            else:
                err = result.get("error", "unknown")
                return rid, 0.0, f"failed:{err[:40]}"
    except Exception:
        pass
    return rid, 0.0, "failed"


def _thread_eval_one_config(tgt, rid, X, y, algo, hp, is_cls, seeds, test_size, timeout_sec):
    """线程 worker: 在子进程中评估单个 (target, config)。
    扁平化并行 — 所有配置直接提交到 ThreadPool，不再按 target 分组。
    借鉴 3_run_configs.py 的配置间并行策略。
    """
    task = (X, y, algo, hp, is_cls, rid, seeds, test_size)
    _, score, status = _eval_one_config_subprocess(task, timeout_sec)
    return tgt, rid, score, algo, status


def evaluate_new_configs(all_target_configs, target_data, cfg, eval_cache):
    """并行评估新配置（跳过已缓存）。

    架构改进（借鉴 3_run_configs.py）:
      - 扁平化并行: 所有 (target, config) 对直接提交到 ThreadPool
      - 不再按 target 分组顺序评估 → 更好的负载均衡
      - 并发数: parallel_workers（默认 24）
      - 每 500 个配置增量保存缓存，防止崩溃丢失进度

    Parameters:
        all_target_configs: {target_name: [(rid, algo, hp, is_cls), ...]}
        target_data: {target_name: (X, y)}
        cfg: 实验配置
        eval_cache: EvalCache 实例

    Returns:
        new_count: 本次新评估的配置数
    """
    n_workers = cfg.get("evaluation", {}).get("parallel_workers", 24)
    seeds = cfg.get("evaluation", {}).get("seeds", [42, 7, 15])
    test_size = cfg.get("evaluation", {}).get("test_size", 0.2)
    timeout_sec = cfg.get("evaluation", {}).get("timeout_minutes", 20) * 60

    # 扁平化: 展开所有 (target, config) 对
    flat_tasks = []  # [(tgt, rid, X, y, algo, hp, is_cls), ...]
    for tgt, configs in all_target_configs.items():
        if tgt not in target_data:
            continue
        X, y = target_data[tgt]
        for rid, algo, hp, is_cls in configs:
            if not eval_cache.has(tgt, rid):
                flat_tasks.append((tgt, rid, X, y, algo, hp, is_cls))

    if not flat_tasks:
        return 0

    # 缓存命中率统计
    total_configs = sum(len(configs) for configs in all_target_configs.values())
    total_new = len(flat_tasks)
    cache_hit = total_configs - total_new
    hit_rate = cache_hit / total_configs * 100 if total_configs > 0 else 0

    n_workers = min(n_workers, total_new)
    targets_involved = len(set(t[0] for t in flat_tasks))
    _log(f"    [缓存] {cache_hit}/{total_configs} 已缓存 "
         f"(命中率 {hit_rate:.1f}%), 新评估 {total_new} 个")
    _log(f"    新评估: {total_new} 个配置, {targets_involved} 个 targets, "
         f"{n_workers} threads (扁平化并行)")

    t0 = time.time()

    # 按配置复杂度排序: 基线配置优先（通常更快完成）
    baseline_tasks = [(t, r, X, y, a, h, c) for t, r, X, y, a, h, c in flat_tasks
                      if r.startswith("BASELINE_") or r.startswith("RANDOM_")]
    crs_tasks = [(t, r, X, y, a, h, c) for t, r, X, y, a, h, c in flat_tasks
                 if not (r.startswith("BASELINE_") or r.startswith("RANDOM_"))]
    ordered_tasks = baseline_tasks + crs_tasks

    completed = 0
    n_success = 0
    n_failed = 0
    tpool = ThreadPoolExecutor(max_workers=n_workers)
    try:
        fut_map = {}
        for tgt, rid, X, y, algo, hp, is_cls in ordered_tasks:
            f = tpool.submit(_thread_eval_one_config, tgt, rid, X, y,
                             algo, hp, is_cls, seeds, test_size, timeout_sec)
            fut_map[f] = (tgt, rid, algo)

        for fut in as_completed(fut_map):
            tgt, rid, algo = fut_map[fut]
            try:
                _, _, score, _, status = fut.result()
                eval_cache.put(tgt, rid, score)
                if status == "ok":
                    n_success += 1
                else:
                    n_failed += 1
                # 每个配置完成后打印 +/- 标记
                tgt_short = tgt[:20]
                mark = "+" if status == "ok" else "x"
                if status == "ok":
                    _log(f"      {mark} {tgt_short} {rid}: {score:.4f}  [{algo}]")
                else:
                    _log(f"      {mark} {tgt_short} {rid}: {score:.4f}  [{algo}] ({status})")
            except Exception as e:
                eval_cache.put(tgt, rid, 0.0)
                n_failed += 1
                _log(f"      x {tgt[:20]} {rid}: 0.0000  [error: {str(e)[:40]}]")
            completed += 1
            # 每 50 个配置打印汇总进度 + ETA
            if completed % 50 == 0 or completed == total_new:
                elapsed = time.time() - t0
                avg_per_cfg = elapsed / completed
                remain = avg_per_cfg * (total_new - completed)
                _log(f"    [进度] {completed}/{total_new} "
                     f"(成功 {n_success}, 失败 {n_failed}) | "
                     f"耗时 {elapsed:.0f}s | 预估剩余 {remain:.0f}s")
            # 每 500 个配置增量保存缓存
            if completed % 500 == 0:
                eval_cache.save()
    except KeyboardInterrupt:
        _log("  [!] 评估中断")
        tpool.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        try:
            tpool.shutdown(wait=False)
        except Exception:
            pass

    eval_cache.save()
    elapsed = time.time() - t0
    avg_per_cfg = elapsed / completed if completed > 0 else 0
    _log(f"    [完成] {completed}/{total_new} 配置 "
         f"(成功 {n_success}, 失败 {n_failed}) | "
         f"耗时 {elapsed:.0f}s | 平均 {avg_per_cfg:.2f}s/配置")
    return total_new


# =====================================================================
# Phase 2: CRS 推荐（参数化权重版，复用 2_crs_recommend.py 逻辑）
# =====================================================================

def crs_recommend_for_target(target_name, target_feat, dataset_features,
                              records_by_ds, algo_types_list,
                              view_weights, cfg, kb_storage=None,
                              excluded_series=None):
    """对单个 target 执行 Phase 1 + Phase 2 推荐（可调视图权重）。

    核心逻辑从 2_crs_recommend.py 的 process_one_test_dataset() 提取。
    相似度计算使用传入的 view_weights 替代 Config 固定权重。

    Returns:
        recommended: [(record_id, source_ds, algo_name, hyperparams, config_quality), ...]
    """
    top_k_sim = cfg.get("retrieval", {}).get("top_k_sim", 50)
    top_k_config = cfg.get("retrieval", {}).get("top_k_config", 35)
    n_push = cfg.get("retrieval", {}).get("n_push", 3)

    kb_name = target_name

    # Phase 1: 加权线性差分
    dataset_sim_list = compute_sim(
        target_feat, dataset_features,
        excluded_names={kb_name} if kb_name else None,
        excluded_series=excluded_series,
        weights=view_weights,
    )
    selected_datasets = dataset_sim_list[:top_k_sim]

    # Phase 2: 配置排序 + 同源约束
    compatible_algos = build_compatible_algos(algo_types_list,
        task_type=None)  # 不过滤，由调用方按 target 任务类型决定

    phase2_candidates = []
    for ds_name, s_sim, _ in selected_datasets:
        ds_recs = records_by_ds.get(ds_name)
        if ds_recs is None:
            continue

        config_qualities_arr = np.frombuffer(
            memoryview(ds_recs["config_qualities"]), dtype=np.float32)
        algos_arr = np.frombuffer(memoryview(ds_recs["algos"]), dtype=np.int8)
        ids_list = ds_recs["ids"]

        compat_mask = np.isin(algos_arr, list(compatible_algos))
        compat_indices = np.where(compat_mask)[0]
        if len(compat_indices) == 0:
            continue

        compat_cq = config_qualities_arr[compat_indices]
        cq_gt0_mask = compat_cq > 0
        cq_gt0_indices = compat_indices[cq_gt0_mask]
        if len(cq_gt0_indices) == 0:
            continue

        eligible_cq = config_qualities_arr[cq_gt0_indices]
        n_eligible = len(eligible_cq)
        if n_eligible <= n_push:
            top_local_idx = np.arange(n_eligible)
        else:
            top_local_idx = np.argpartition(-eligible_cq, n_push - 1)[:n_push]

        for local_pos in top_local_idx:
            orig_pos = int(cq_gt0_indices[local_pos])
            cq = float(config_qualities_arr[orig_pos])
            rid = ids_list[orig_pos]
            algo_idx = int(algos_arr[orig_pos])
            phase2_candidates.append((cq, rid, ds_name, algo_idx))

    # 全局排序 + 同源约束
    phase2_candidates.sort(key=lambda x: -x[0])
    final_list = []
    source_count = {}
    for cand in phase2_candidates:
        if len(final_list) >= top_k_config:
            break
        src_ds = cand[2]
        cnt = source_count.get(src_ds, 0)
        if cnt >= n_push:
            continue
        source_count[src_ds] = cnt + 1
        final_list.append(cand)

    # 查询超参数
    recommended = []
    for cq, rid, ds_name, algo_idx in final_list:
        hp = {}
        if kb_storage:
            rec_full = kb_storage.get(rid)
            if rec_full:
                hp = rec_full.get("Algorithm_Configuration", {}).get("Hyperparameters", {})
        algo_name = algo_types_list[algo_idx] if algo_idx < len(algo_types_list) else ""
        recommended.append((rid, ds_name, algo_name, hp, cq))

    return recommended


# =====================================================================
# 目标函数
# =====================================================================

def evaluate_weights(w_vector, data, cfg, eval_cache, test_sets, K=5):
    """评估一组6视图权重的 AvgRealPerf@K。

    Phase 1: 多视图加权相似度 S_sim = Σ(w_v × S_v) → top-k 相似数据集
    Phase 2: config_quality 排序 + n_push → top-k 配置
    Phase 3: 实际训练评估（缓存复用）
    → 返回 AvgRealPerf@K
    """
    global _eval_count, _best_score_global, _best_weights_global

    # w_vector 是6维视图权重
    view_weights = [float(w) for w in w_vector]

    all_target_scores = []
    all_target_configs = {}  # {target_name: [(rid, algo, hp, is_cls), ...]}

    for ts in test_sets:
        tname = ts["file_name"].replace(".csv", "")
        if tname not in data["target_features"]:
            continue

        target_feat = data["target_features"][tname]
        is_cls = (ts["task_type"] == "classification")

        # 留一法排除系列
        series = get_dataset_series(ts["file_name"])
        excluded_series = {series} if series and cfg.get("retrieval", {}).get("leave_one_out", True) else None

        # Phase 1+2: CRS 推荐（使用可调视图权重）
        recommended = crs_recommend_for_target(
            tname, target_feat, data["dataset_features"],
            data["records_by_ds"], data["algo_types_list"],
            view_weights, cfg,
            kb_storage=data["kb_storage"],
            excluded_series=excluded_series,
        )

        # 基线配置
        kb_name = csv_name_to_kb_name(ts["file_name"])
        baselines = generate_baselines(
            data["records_by_ds"], data["algo_types_list"],
            kb_name, cfg, kb_storage=data["kb_storage"],
            excluded_series=excluded_series, task_type=ts["task_type"],
        )

        # 合并: CRS 推荐 + 基线
        configs_for_target = []
        for rid, src_ds, algo, hp, cq in recommended:
            configs_for_target.append((rid, algo, hp, is_cls))
        for bl in baselines:
            bid = bl["config_id"]
            algo = bl["algorithm_type"]
            hp = bl.get("hyperparams", {})
            configs_for_target.append((bid, algo, hp, is_cls))

        all_target_configs[tname] = configs_for_target

    # Phase 3: 评估新配置（缓存跳过已有的）
    evaluate_new_configs(all_target_configs, data["target_data"], cfg, eval_cache)

    # 计算 AvgRealPerf@K
    for tname, configs in all_target_configs.items():
        scores = []
        for rid, *_ in configs:
            score = eval_cache.get(tname, rid)
            if score is not None:
                scores.append(score)
        if scores:
            scores.sort(reverse=True)
            top_k_avg = float(np.mean(scores[:K]))
            all_target_scores.append(top_k_avg)

    if not all_target_scores:
        return 0.0

    result = float(np.mean(all_target_scores))

    # 更新全局最优
    _eval_count += 1
    if result > _best_score_global:
        _best_score_global = result
        _best_weights_global = w_vector.copy()

    _eval_history.append((_eval_count, result, float(np.linalg.norm(w_vector))))

    # 每轮评分日志
    if _baseline_score is not None:
        delta = result - _baseline_score
        direction = "提升" if delta > 0 else "下降"
        _log(f"  [评估#{_eval_count}] AvgRealPerf@{K} = {result:.6f} "
             f"(基线 {_baseline_score:.6f}, {direction} {abs(delta):.6f})")
    else:
        _log(f"  [评估#{_eval_count}] AvgRealPerf@{K} = {result:.6f}")

    _check_progress(result)

    return result


# =====================================================================
# 优化
# =====================================================================

def run_optimization(evaluate_fn, init_weights, opt_dim, method="cma",
                     max_iter=20, seed=42):
    """运行单个优化起点。"""
    global _opt_start_time, _last_progress_time

    _log(f"\n  --- 优化起点: dim={opt_dim}, method={method}, max_iter={max_iter} ---")
    _opt_start_time = time.time()
    _last_progress_time = _opt_start_time

    if method == "cma":
        try:
            import cma
            opts = cma.CMAOptions()
            opts.set("maxiter", max_iter)
            opts.set("seed", seed)
            opts.set("verbose", -9)
            if opt_dim <= 50:
                opts.set("popsize", max(20, 4 + int(3 * np.log(max(opt_dim, 2)))))
            es = cma.CMAEvolutionStrategy(init_weights, max(np.std(init_weights), 0.1), opts)

            def cma_obj(x):
                return -evaluate_fn(x)

            es.optimize(cma_obj)
            result = es.result
            elapsed = time.time() - _opt_start_time
            _log(f"  [cma] 完成: {_eval_count} 次评估, "
                 f"最优={-result.fbest:.6f}, 耗时={elapsed:.0f}s")
            return np.array(result.xbest), -result.fbest
        except ImportError:
            _log("  [!] cma 包未安装, 切换到 DE")
            method = "de"

    if method == "de":
        from scipy.optimize import differential_evolution
        max_abs = max(np.max(np.abs(init_weights)), 1.0) * 3.0
        bounds = [(-max_abs, max_abs)] * opt_dim

        def de_obj(x):
            return -evaluate_fn(x)

        _de_gen = [0]
        def de_cb(xk, convergence=None):
            _de_gen[0] += 1
            if _de_gen[0] % 5 == 0:
                elapsed = time.time() - _opt_start_time
                _log(f"    [DE 代 {_de_gen[0]}] 评估={_eval_count}, "
                     f"最优={_best_score_global:.6f}, 已用时={elapsed:.0f}s")

        result = differential_evolution(
            de_obj, bounds, x0=init_weights,
            maxiter=max_iter, seed=seed, tol=1e-6,
            polish=True, callback=de_cb)
        elapsed = time.time() - _opt_start_time
        _log(f"  [de] 完成: {_eval_count} 次评估, "
             f"最优={-result.fun:.6f}, 耗时={elapsed:.0f}s")
        return result.x, -result.fun

    if method == "nelder":
        from scipy.optimize import minimize

        def nelder_obj(x):
            return -evaluate_fn(x)

        # 构造更宽的初始单纯形：每个维度扰动 ±0.2
        # 默认 Nelder-Mead 仅扰动 5%，对离散排序问题太小
        n = opt_dim
        sim = np.zeros((n + 1, n))
        sim[0] = init_weights
        for i in range(n):
            v = init_weights.copy()
            v[i] = max(0.0, v[i] + 0.2)  # 每个权重 +0.2
            sim[i + 1] = v

        result = minimize(
            nelder_obj, init_weights, method="Nelder-Mead",
            options={
                "initial_simplex": sim,
                "maxiter": max_iter * n * 2,
                "xatol": 1e-3,
                "fatol": np.inf,  # 禁用 fatol：目标函数离散阶梯状，用 fatol 会过早收敛
            })
        elapsed = time.time() - _opt_start_time
        _log(f"  [nelder] 完成: {_eval_count} 次评估, "
             f"最优={-result.fun:.6f}, 耗时={elapsed:.0f}s")
        return result.x, -result.fun

    raise ValueError(f"未知优化方法: {method}")


# =====================================================================
# 导出
# =====================================================================

def export_results(best_weights, best_score, baseline_score,
                   view_names, cfg, K=5,
                   val_baseline=None, val_best=None):
    """导出优化结果（6个视图权重）。

    Parameters:
        view_names: 6个视图的名称列表
        val_baseline: 验证集上基线得分（可选）
        val_best: 验证集上最优得分（可选）
    """
    # 完整系数（6个视图权重）
    full_coefficients = {}
    for i, name in enumerate(view_names):
        full_coefficients[name] = float(best_weights[i])

    improvement = best_score - baseline_score
    improvement_pct = improvement / max(abs(baseline_score), 1e-10) * 100

    # 验证集结果
    val_results = {}
    if val_baseline is not None and val_best is not None:
        val_improvement = val_best - val_baseline
        val_improvement_pct = val_improvement / max(abs(val_baseline), 1e-10) * 100
        val_results = {
            f"AvgRealPerf@{K}_val_baseline": float(val_baseline),
            f"AvgRealPerf@{K}_val_optimized": float(val_best),
            "val_improvement": float(val_improvement),
            "val_improvement_pct": float(val_improvement_pct),
        }

    # 详细结果
    result = {
        "optimized_weight": {
            "name": "black_box_optimized_view_weights",
            "description": f"端到端黑箱优化6视图权重 (AvgRealPerf@{K}, 真实评估)",
            "optimization_method": "CMA-ES / DE (真实模型训练)",
            "type": "multi_view_weighted_sum",
            "view_weights": full_coefficients,
            "results": {
                f"AvgRealPerf@{K}_optimized": float(best_score),
                f"AvgRealPerf@{K}_baseline": float(baseline_score),
                "improvement": float(improvement),
                "improvement_pct": float(improvement_pct),
                **val_results,
            },
            "optimization_details": {
                "n_evaluations": _eval_count,
                "n_dimensions": 6,
                "n_views": 6,
                "view_names": list(view_names),
                "cache_size": len(eval_cache) if 'eval_cache' in dir() else 0,
            },
        }
    }

    # 可直接替换到 Config 的权重文件
    model_weight_coeff = {
        "optimized_view_weights": {
            "name": "black_box_optimized_view_weights",
            "type": "multi_view_weighted_sum",
            "view_weights": full_coefficients,
        }
    }

    out1 = os.path.join(EXP_SUBDIR, "黑箱优化_结果_真实评估.json")
    save_json(result, out1)
    _log(f"  详细结果: {out1}")

    out2 = os.path.join(EXP_SUBDIR, "黑箱优化_权重系数_真实评估.json")
    save_json(model_weight_coeff, out2)
    _log(f"  权重系数: {out2}")

    out3 = os.path.join(EXP_SUBDIR, "黑箱优化_历史_真实评估.csv")
    with open(out3, "w", encoding="utf-8") as f:
        f.write("eval_count,score,weights_norm\n")
        for ec, sc, wn in _eval_history:
            f.write(f"{ec},{sc:.8f},{wn:.6f}\n")
    _log(f"  优化历史: {out3}")

    return out1, out2


# =====================================================================
# 主函数
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="端到端黑箱优化 CRS 权重（真实评估版）")
    parser.add_argument("--method", choices=["cma", "de", "nelder"], default="cma",
                        help="优化方法 (default: cma)")
    parser.add_argument("--max_iter", type=int, default=20,
                        help="最大迭代次数 (default: 20)")
    parser.add_argument("--n_targets", type=int, default=100,
                        help="测试数据集数量 (default: 100)")
    parser.add_argument("--K", type=int, default=5,
                        help="AvgRealPerf@K 的 K 值 (default: 5)")
    parser.add_argument("--val_ratio", type=float, default=0.2,
                        help="验证集比例 (default: 0.2, 设为 0 禁用验证集)")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子 (default: 42)")
    # ── 快速测试覆盖参数 ──
    parser.add_argument("--seeds", type=int, default=None,
                        help="覆盖评估 seeds 数量 (default: 从 cfg 读取, 通常为3)")
    parser.add_argument("--top_k_config", type=int, default=None,
                        help="覆盖 Phase 2 推荐配置数 (default: 从 cfg 读取, 通常为35)")
    parser.add_argument("--top_k_sim", type=int, default=None,
                        help="覆盖 Phase 1 相似数据集数 (default: 从 cfg 读取, 通常为50)")
    parser.add_argument("--parallel_workers", type=int, default=None,
                        help="覆盖并行 workers 数 (default: 从 cfg 读取, 通常为24)")
    parser.add_argument("--timeout_minutes", type=float, default=None,
                        help="覆盖单配置超时分钟数 (default: 从 cfg 读取, 通常为20)")
    args = parser.parse_args()

    global _log_file, _start_time, _best_score_global, _best_weights_global
    os.makedirs(EXP_SUBDIR, exist_ok=True)
    _log_file = open(_log_path, "w", encoding="utf-8")
    _start_time = time.time()

    _log("=" * 70)
    _log("  端到端黑箱优化 — CRS 相似度权重（真实评估版）")
    _log(f"  方法: {args.method}, 最大迭代: {args.max_iter}, K: {args.K}")
    _log(f"  目标数据集: {args.n_targets}")
    _log(f"  日志: {_log_path}")
    _log("=" * 70)

    # Step 1: 加载配置
    _log("\n[Step 1] 加载配置")
    cfg = load_config()

    # 设置全局设备/线程
    set_device(cfg.get("evaluation", {}).get("device", "cpu"))
    set_n_jobs(cfg.get("evaluation", {}).get("n_jobs", 2))

    # ── 命令行覆盖参数 ──
    overrides = []
    if args.seeds is not None:
        cfg.setdefault("evaluation", {})["seeds"] = list(range(args.seeds))
        overrides.append(f"seeds={list(range(args.seeds))}")
    if args.top_k_config is not None:
        cfg.setdefault("retrieval", {})["top_k_config"] = args.top_k_config
        overrides.append(f"top_k_config={args.top_k_config}")
    if args.top_k_sim is not None:
        cfg.setdefault("retrieval", {})["top_k_sim"] = args.top_k_sim
        overrides.append(f"top_k_sim={args.top_k_sim}")
    if args.parallel_workers is not None:
        cfg.setdefault("evaluation", {})["parallel_workers"] = args.parallel_workers
        overrides.append(f"parallel_workers={args.parallel_workers}")
    if args.timeout_minutes is not None:
        cfg.setdefault("evaluation", {})["timeout_minutes"] = args.timeout_minutes
        overrides.append(f"timeout_minutes={args.timeout_minutes}")
    if overrides:
        _log(f"  覆盖参数: {', '.join(overrides)}")

    # Step 2: 选取测试数据集
    _log("\n[Step 2] 选取测试数据集")
    source_dir = cfg["datasets"]["source_dir"]
    test_sets = select_test_datasets(cfg, source_dir, n_targets=args.n_targets)

    # 数据集划分：训练集 / 验证集
    train_sets, val_sets = split_train_val(test_sets, val_ratio=args.val_ratio, seed=args.seed)
    _log(f"  训练集 {len(train_sets)} 个, 验证集 {len(val_sets)} 个 (val_ratio={args.val_ratio})")

    # Step 3: 加载数据 + 预计算（处理全部数据集，train + val 都需要数据）
    _log("\n[Step 3] 加载数据 + 预计算")
    data = load_all_data(cfg, test_sets)

    # Step 4: 初始化评估缓存
    _log("\n[Step 4] 初始化评估缓存")
    os.makedirs(EXP_SUBDIR, exist_ok=True)
    cache_path = os.path.join(EXP_SUBDIR, "eval_cache.json")
    eval_cache = EvalCache(cache_path)

    # Step 5: 计算基线（当前 Config 默认6视图权重，训练集）
    _log("\n[Step 5] 计算基线（当前 Config 默认6视图权重，训练集）")
    w0 = np.array(cfg["meta_features"]["weights"], dtype=float)
    t0 = time.time()
    baseline_score = evaluate_weights(w0, data, cfg, eval_cache, train_sets, K=args.K)
    global _baseline_score
    _baseline_score = baseline_score
    _log(f"  基线 AvgRealPerf@{args.K}: {baseline_score:.6f}  (耗时 {time.time()-t0:.0f}s)")
    _log(f"  {eval_cache.stats()}")

    # Step 6: 运行优化
    _log(f"\n[Step 6] 运行优化 (method={args.method}, max_iter={args.max_iter})")
    _log("=" * 70)

    def evaluate_fn(w):
        return evaluate_weights(w, data, cfg, eval_cache, train_sets, K=args.K)

    try:
        best_weights, best_score = run_optimization(
            evaluate_fn, w0, 6,  # 6个视图权重
            method=args.method, max_iter=args.max_iter, seed=args.seed)
    except KeyboardInterrupt:
        _log("\n  [!] 优化中断, 使用当前最优结果")
        best_weights = _best_weights_global if _best_weights_global is not None else w0
        best_score = _best_score_global if _best_score_global > -np.inf else baseline_score

    # Step 7: 验证集评估
    if val_sets:
        _log(f"\n[Step 7] 验证集评估 ({len(val_sets)} 个数据集)")
        _log("=" * 70)
        # 保存当前 eval_count 状态，验证评估不计入优化统计
        val_baseline = evaluate_weights(w0, data, cfg, eval_cache, val_sets, K=args.K)
        _log(f"  [验证集] 基线 AvgRealPerf@{args.K} = {val_baseline:.6f}")

        if best_weights is not None:
            # 临时保存最佳权重，防止 evaluate_weights 覆盖
            _bak_best = _best_score_global
            _bak_weights = _best_weights_global
            val_best = evaluate_weights(best_weights, data, cfg, eval_cache, val_sets, K=args.K)
            # 恢复全局最优（验证集评估不应改变优化最优记录）
            _best_score_global = _bak_best
            _best_weights_global = _bak_weights
            _log(f"  [验证集] 优化 AvgRealPerf@{args.K} = {val_best:.6f}")
            val_delta = val_best - val_baseline
            direction = "提升" if val_delta > 0 else "下降"
            _log(f"  [验证集] {'='*10} {direction} {abs(val_delta):.6f} ({abs(val_delta)/max(abs(val_baseline),1e-10)*100:.2f}%) {'='*10}")
        else:
            val_best = None
    else:
        _log(f"\n[Step 7] 无验证集 (val_ratio=0)，跳过验证")
        val_baseline = None
        val_best = None

    # Step 8: 结果输出
    _log(f"\n[Step 8] 导出结果")
    _log("=" * 70)

    # 从 Config 提取6个视图名称（保持与 weights 顺序一致）
    view_names = []
    for key, val in cfg["meta_features"]["feature_views"].items():
        if key == "feature_nums":
            continue
        view_names.append(key)

    if best_score > baseline_score and best_weights is not None:
        export_results(best_weights, best_score, baseline_score,
                       view_names, cfg, K=args.K,
                       val_baseline=val_baseline, val_best=val_best)
        _log(f"\n  [训练集] 基线: {baseline_score:.6f}")
        _log(f"  [训练集] 最优: {best_score:.6f} (Δ = {best_score - baseline_score:+.6f})")
        if val_baseline is not None and val_best is not None:
            _log(f"  [验证集] 基线: {val_baseline:.6f}")
            _log(f"  [验证集] 最优: {val_best:.6f} (Δ = {val_best - val_baseline:+.6f})")
    else:
        _log(f"\n  未找到更优解")
        _log(f"  基线 AvgRealPerf@{args.K}: {baseline_score:.6f}")
        if best_score > -np.inf:
            _log(f"  最优: {best_score:.6f}")
        # 仍然导出当前权重结果
        export_results(w0, baseline_score, baseline_score,
                       view_names, cfg, K=args.K,
                       val_baseline=val_baseline, val_best=val_best)

    # 关闭 KB
    data["kb_storage"].close()

    t_total = time.time() - _start_time
    _log(f"\n{'=' * 70}")
    _log(f"  总耗时: {t_total / 3600:.1f} 小时 ({t_total:.0f} 秒)")
    _log(f"  总评估次数: {_eval_count}")
    _log(f"  {eval_cache.stats()}")
    _log(f"  日志: {_log_path}")
    _log(f"{'=' * 70}")

    if _log_file:
        _log_file.close()


if __name__ == "__main__":
    main()
