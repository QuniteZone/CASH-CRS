"""
HPOBench Tabular Data 提取工具

功能描述:
    该脚本用于从 HPOBench 的 Tabular Benchmark 中提取预计算的实验记录（CASH数据）。
    它直接读取 Parquet 数据文件，提取算法配置、超参数、保真度参数以及对应的性能指标，
    并将结果保存为 JSON 格式，便于构建元学习知识库或进行离线分析。

主要功能:
    1. 自动扫描或指定提取的任务ID (Dataset ID)。
    2. 支持多种算法模型 (RF, XGB, LR, SVM, NN)。
    3. 合并超参数 (Configuration) 和保真度 (Fidelity) 信息。
    4. 提取指定数据划分 (Validation/Test) 的性能分数。
    5. 数据去重，避免重复记录。
    6. 支持自动下载缺失的 HPOBench 数据。

依赖:
    - hpobench
    - pandas
    - numpy
    - pyarrow (用于读取 parquet)
"""
import argparse
import json
import sys
import os
from pathlib import Path
from typing import List, Dict, Any, Optional
import warnings
# 过滤掉烦人的警告信息，以便看清真正的报错
warnings.filterwarnings("ignore") 

check_datasetID={'3': 'kr-vs-kp', '12': 'mfeat-factors', '31': 'credit-g', '53': 'vehicle', '3917': 'kc1', '7592': 'adult', '9952': 'phoneme', '9977': 'nomao', '9981': 'cnae-9', '10101': 'blood-transfusion-service-center', '14965': 'bank-marketing', '146195': 'connect-4', '146212': 'shuttle', '146606': 'higgs', '146818': 'Australian', '146821': 'car', '146822': 'segment', '167119': 'jungle_chess_2pcs_raw_endgame_complete', '167120': 'numerai28.6', '168329': 'helena', '168330': 'jannis', '168331': 'volkert', '168335': 'MiniBooNE', '168868': 'APSFailure', '168908': 'christine', '168909': 'dilbert', '168910': 'fabert', '168911': 'jasmine', '168912': 'sylvine'}

# Windows 兼容性补丁: HPOBench 在 config.py 中使用了 os.getuid()，但这在 Windows 上不可用
if os.name == 'nt' and not hasattr(os, 'getuid'):
    def getuid():
        return 0
    os.getuid = getuid

# 添加 HPOBench 到 sys.path 以便导入其模块
def _extend_sys_path(hpobench_dir: str):
    """
    将 HPOBench 库所在的目录添加到系统路径中，以便后续导入 hpobench 模块。
    """
    path = Path(hpobench_dir)
    if not path.exists():
        raise FileNotFoundError(f"HPOBench directory not found: {hpobench_dir}")
    # 如果存在 HPOBench/hpobench 结构，我们添加 HPOBench 目录
    if (path / "hpobench").exists():
        sys.path.insert(0, str(path))
    else:
        # 尝试父目录
        sys.path.insert(0, str(path.parent))

def infer_task_type(metric: str) -> str:
    """根据 metric 推断任务类型"""
    if not isinstance(metric, str) or not metric.strip():
        return "unknown"
    m = metric.strip().lower()
    cls_metrics = {
        "accuracy", "acc", "balanced_accuracy", "bal_acc",
        "f1", "f1_macro", "f1_micro", "f1_weighted",
        "macrof1", "precision", "recall",
        "roc_auc", "auc", "average_precision",
        "log_loss", "matthews_correlation_coefficient", "cohen_kappa",
    }
    reg_metrics = {
        "r2", "r2_score", "mean_absolute_error", "mean_squared_error",
        "root_mean_squared_error", "neg_rmse",
        "mean_squared_log_error", "median_absolute_error",
    }
    if m in cls_metrics:
        return "classification"
    elif m in reg_metrics:
        return "regression"
    else:
        return "unknown"


def _ensure_dir(file_path: str):
    """确保文件所在的目录存在，如果不存在则创建"""
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)

def _tabular_data_root(hpobench_module, data_dir: Optional[str]) -> Path:
    """获取 HPOBench TabularData 的根目录路径"""
    from hpobench import config_file
    if data_dir:
        # 用户提供的路径直接作为根目录 (例如指向 ModelData)
        return Path(data_dir)
    else:
        return config_file.data_dir / "TabularData"

def _tabular_task_paths(hpobench_module, model: str, task_id: str, data_dir: Optional[str]):
    """
    根据模型和任务ID，构建 Parquet 数据文件和元数据文件的路径。
    HPOBench Tabular 数据通常存储在 <data_dir>/TabularData/<model>/<task_id>/ 目录下。
    """
    root = _tabular_data_root(hpobench_module, data_dir)
    model_dir = root / model
    parquet = model_dir / task_id / f"{model}_{task_id}_data.parquet.gzip"
    metadata = model_dir / task_id / f"{model}_{task_id}_metadata.json"
    return parquet, metadata

def _iter_local_task_ids(hpobench_module, model: str, data_dir: Optional[str]) -> List[str]:
    """
    遍历本地数据目录，查找指定模型下已下载的所有任务ID。
    这对于没有显式任务列表的情况很有用，可以直接利用已有的数据。
    """
    root = _tabular_data_root(hpobench_module, data_dir)
    model_dir = root / model
    if not model_dir.is_dir():
        return []
    task_ids: List[str] = []
    for child in model_dir.iterdir():
        if not child.is_dir():
            continue
        tid = child.name
        # 简单检查是否看起来像任务ID（数字）
        if not tid.isdigit():
            continue
            
        parquet_file, metadata_file = _tabular_task_paths(hpobench_module, model, tid, data_dir)
        if parquet_file.exists() and metadata_file.exists():
            task_ids.append(tid)
    
    # 尽可能按数字顺序排序
    try:
        task_ids.sort(key=lambda x: int(x))
    except:
        task_ids.sort()
        
    return task_ids

def _ensure_data_downloaded(hpobench_module, model: str, data_dir: Optional[str]):
    """
    尝试通过加载一个虚拟任务来触发模型数据的下载。
    TabularDataManager 如果发现特定任务文件缺失，会下载整个模型的压缩包。
    """
    try:
        from hpobench.util.data_manager import TabularDataManager
    except ImportError:
        print("Error: hpobench.util.data_manager not found. Please install requirements.")
        return

    print(f"Checking data for model {model}...")
    # 使用一个虚拟的任务ID。DataManager 会检查该文件，失败后会下载并解压该模型的整个归档文件。
    # 我们捕获随后的加载错误，因为我们要的只是下载过程。
    dummy_id = "999999999" 
    
    try:
        dm = TabularDataManager(model, task_id=dummy_id, data_dir=data_dir)
        # 这将触发下载和解压（如果文件缺失）
        # 然后它会尝试读取 parquet 文件并失败（因为 dummy_id 不存在）
        dm.load()
    except Exception as e:
        # 检查是否为连接错误
        error_str = str(e)
        if "Connection" in error_str or "10061" in error_str or "getaddrinfo" in error_str:
            print(f"Error downloading data for {model}: {e}")
            print("Please download the data manually or check your internet connection/proxy settings.")
            print(f"URL for {model}: {TabularDataManager(model, dummy_id).url_to_use}")
        else:
            # 我们预期会发生错误（文件未找到等），只要下载/解压发生即可忽略
            pass
        
    # 验证数据是否已存在
    root = _tabular_data_root(hpobench_module, data_dir)
    model_dir = root / model
    if not model_dir.exists():
        print(f"Warning: Data directory not found: {model_dir}")
        print("If download failed, please manually download the data from:")
        print("  LR: https://ndownloader.figshare.com/files/30379038")
        print("  SVM: https://ndownloader.figshare.com/files/30379359")
        print("  RF: https://ndownloader.figshare.com/files/30469089")
        print("  XGB: https://ndownloader.figshare.com/files/30469920")
        print("  NN: https://ndownloader.figshare.com/files/30379005")
        print(f"And extract them to: {root}")
    else:
        print(f"Data directory for {model} is ready.")

def _extract_scores(info_dict: Dict, split: str = "val") -> Dict[str, float]:
    """
    从 info 字典中提取分数。
    输出键: 'acc', 'bal_acc' 等。
    """
    scores = {}
    # HPOBench Tabular 中的常见键结构：
    # "train_scores": {"acc": ..., "bal_acc": ...}
    # "val_scores": ...
    # "test_scores": ...
    
    key_map = {
        "val": "val_scores",
        "test": "test_scores",
        "train": "train_scores"
    }
    
    target_key = key_map.get(split, "val_scores")
    
    if target_key in info_dict:
        metrics = info_dict[target_key]
        if isinstance(metrics, dict):
            for k, v in metrics.items():
                scores[k] = v
    
    return scores

def extract_tabular_precomputed(
    hpobench_dir: str,
    models: List[str],
    task_ids: Optional[List[str]],
    data_dir: Optional[str],
    out_file: str,
    splits: List[str],
    max_rows_per_task: Optional[int],
    seed: int,
    download: bool
):
    """
    提取 HPOBench Tabular Benchmark 的预计算数据。
    
    Args:
        hpobench_dir: HPOBench 库的根目录
        models: 要提取的模型列表 (如 ['rf', 'xgb'])
        task_ids: 指定的任务ID列表，如果为 None 则自动扫描本地目录
        data_dir: 数据存储目录
        out_file: 输出 JSON 文件路径
        splits: 要提取的数据划分 (如 ['val', 'test'])
        max_rows_per_task: 每个任务提取的最大行数（用于测试）
        seed: 随机种子
        download: 是否尝试自动下载数据
    """
    _extend_sys_path(hpobench_dir)
    _ensure_dir(out_file)

    import hpobench
    from hpobench.benchmarks.ml.tabular_benchmark import TabularBenchmark
    
    # 如果指定了下载标志，尝试下载数据
    if download:
        for model in models:
            _ensure_data_downloaded(hpobench, model, data_dir)

    results = []
    seen_records = set()
    count = 0

    print(f"Starting extraction from HPOBench Tabular Data...")

    for model in models:
        # 确定要处理的任务ID列表
        effective_task_ids = task_ids
        if effective_task_ids is None:
            effective_task_ids = _iter_local_task_ids(hpobench, model, data_dir)
        
        if not effective_task_ids:
            print(f"No tasks found for model {model}. Use --download to fetch data if needed.")
            continue
            
        for task_id in effective_task_ids:
            parquet_file, metadata_file = _tabular_task_paths(hpobench, model, str(task_id), data_dir)
            if not (parquet_file.exists() and metadata_file.exists()):
                print(f"Skipping missing task: {model} - {task_id}")
                continue
        
            print(f"Processing model: {model}, task: {task_id}")

            try:
                # 实例化 benchmark 对象以便访问配置空间和加载数据
                # 注意：这里我们主要利用它来加载数据表，而不是运行 objective function
                bench = TabularBenchmark(model=model, task_id=int(task_id), data_dir=data_dir, rng=seed)
                hp_names = bench.configuration_space.get_hyperparameter_names()
                fid_names = bench.fidelity_space.get_hyperparameter_names()

                n_written = 0
                # 直接遍历原始数据表 (bench.table)
                # 这比调用 objective_function 更快，且能获取所有预计算记录
                for _, row in bench.table.iterrows():
                    # 1. 提取超参数配置 (Configuration)
                    cfg = {name: row[name] for name in hp_names if name in row}
                    # 2. 提取保真度参数 (Fidelity)
                    fid = {name: row[name] for name in fid_names if name in row}
                    
                    # 3. 合并配置和保真度
                    configuration = {**cfg, **fid}

                    # 4. 提取结果 (Result)
                    res = row["result"]
                    if isinstance(res, str):
                        try:
                            res = json.loads(res)
                        except Exception:
                            res = {"raw": res}
                    
                    if not isinstance(res, dict):
                        continue

                    # 结果结构通常包含 'info' 字段，其中有各划分的分数
                    info_content = res.get("info")
                    if not info_content:
                        # 回退：也许结果本身就是 info 字典
                        info_content = res
                    
                    # 5. 提取性能指标 (动态: 按优先级取第一个非空值)
                    for split in splits:
                        scores = _extract_scores(info_content, split)
                        metric_name = None
                        performance_score = None
                        for score_key in ["f1", "auc", "acc", "bal_acc"]:
                            val = scores.get(score_key)
                            if val is not None:
                                performance_score = val
                                metric_name = score_key
                                break
                        
                        if performance_score is None:
                            # 如果没有准确率，暂时跳过
                            continue

                        # 6. 去重逻辑
                        str_task_id = str(task_id)
                        dataset_name = check_datasetID.get(str_task_id, str_task_id)
                        
                        # 尝试从 OpenML Task ID 获取 Dataset ID
                        try:
                            import openml
                            openml_task = openml.tasks.get_task(int(task_id), download_data=False)
                            real_dataset_id = openml_task.dataset_id
                            dataset_id = f"{dataset_name}_{real_dataset_id}"
                        except Exception:
                            dataset_id = f"{dataset_name}_{str_task_id}"

                        # 排序键以确保字符串表示的一致性
                        config_str = json.dumps(configuration, sort_keys=True)
                        
                        signature = (dataset_id, model, config_str, performance_score)
                        
                        if signature in seen_records:
                            continue
                        
                        seen_records.add(signature)

                        # 7. 构建最终记录
                        record = {
                            "algorithm": model,
                            "configuration": configuration,
                            "performance_score": performance_score,
                            "metric": metric_name,
                            "task_type": infer_task_type(metric_name),
                            "dataset_id": dataset_id
                        }
                        results.append(record)
                        count += 1
                        n_written += 1
                    
                    if max_rows_per_task is not None and n_written >= max_rows_per_task:
                        break
            except Exception as e:
                print(f"Error processing model {model}, task {task_id}: {e}")
                import traceback
                traceback.print_exc()
                continue

    print(f"Extracted {len(results)} records. Saving to {out_file}...")
    
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    
    print("Done.")


def main():
    # 硬编码路径配置，无需命令行参数
    hpobench_dir = os.path.join(os.path.expanduser("~"), r"acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/参考、阅读论文/HPOBench/HPOBench")
    out_file = os.path.join(os.path.expanduser("~"), r"acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/4.HPOBench/data/hpobench_cash_data.json")
    data_dir = os.path.join(os.path.expanduser("~"), r"acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/4.HPOBench/ModelData")

    # 其他参数配置
    models = ["lr", "svm", "rf", "xgb", "nn"]
    task_ids = None  # 自动扫描
    splits = ["val", "test"]
    max_rows_per_task = None
    seed = 1
    download = False  # 数据已存在，无需下载

    extract_tabular_precomputed(
        hpobench_dir=hpobench_dir,
        models=models,
        task_ids=task_ids,
        data_dir=data_dir,
        out_file=out_file,
        splits=splits,
        max_rows_per_task=max_rows_per_task,
        seed=seed,
        download=download
    )

if __name__ == "__main__":
    main()
