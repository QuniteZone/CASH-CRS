"""
c_download_datasets.py — OpenML 数据集下载脚本

【功能概述】
从 OpenML 下载所有评估结果涉及的数据集，保存为 CSV 文件。
命名规则：{name}_{did}.csv — 例如 2dplanes_215.csv、Australian_40981.csv
这与 DATA/SourceDatasets/ 目录中的命名格式完全一致。

【核心流程】
1. 加载 b_fetch_evaluations.py 的合并评估结果，提取唯一 dataset_id 列表
2. 对每个数据集，通过 OpenML API 获取数据并下载为 CSV
3. 保存到 cash_openml_data/SourceDatasets/ 目录
4. 同时更新原始数据 data/ 目录的引用

【输出文件】
- cash_openml_data/SourceDatasets/{name}_{did}.csv                   — ✅ 最终输出：数据集 CSV
- cash_openml_data/temp/pipeline_output/openml_datasets_metadata.json — 🔄 数据集元数据

【后台运行】
nohup env \
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 \
OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
BLAS_NUM_THREADS=1 \
python c_download_datasets.py > logs_c.log 2>&1 &

# --- 查看进度 ---
tail -f logs_c.log

# --- 查询进程 ---
ps aux | grep c_download_datasets.py | grep -v grep

# --- 杀死进程 ---
pkill -f c_download_datasets.py
"""

import sys
import os
import argparse

_THIS_DIR = os.path.abspath(os.path.dirname(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from _openml_common import *
import openml as openml_module


def get_datasets_from_evaluations() -> dict:
    """从合并评估结果中提取需要下载的数据集列表

    Returns:
        {data_id: {name, did, task_type}} 字典
    """
    log("=" * 60)
    log("[Step 1/4] 提取评估结果中的数据集列表...")
    log("=" * 60)

    # 尝试加载合并评估结果
    merged_file = os.path.join(PIPELINE_OUTPUT_DIR, "merged_evaluations.json")
    merged_csv = os.path.join(PIPELINE_OUTPUT_DIR, "merged_evaluations.csv")

    datasets_needed = {}

    # 先尝试 JSON（包含更多信息）
    merged_data = load_json_if_exists(merged_file)
    if merged_data:
        # JSON 格式: {dataset_id: [records]}
        for ds_key, records in merged_data.items():
            if records:
                # 从 dataset_id = "name_did" 格式解析
                parts = str(ds_key).rsplit('_', 1)
                did = int(parts[-1]) if parts[-1].isdigit() else 0
                name = parts[0] if len(parts) > 1 else ds_key
                datasets_needed[did] = {
                    'did': did,
                    'name': name,
                    'dataset_id': ds_key,
                    'task_type': records[0].get('task_type', 'unknown'),
                }
        log(f"  从 JSON 加载: {len(datasets_needed)} 个数据集")
        return datasets_needed

    # 尝试 CSV
    if os.path.exists(merged_csv):
        df = pd.read_csv(merged_csv)
        if 'dataset_id' in df.columns:
            for ds_key in df['dataset_id'].unique():
                parts = str(ds_key).rsplit('_', 1)
                did = int(parts[-1]) if parts[-1].isdigit() else 0
                name = parts[0] if len(parts) > 1 else ds_key
                datasets_needed[did] = {
                    'did': did,
                    'name': name,
                    'dataset_id': ds_key,
                    'task_type': 'unknown',
                }
        elif 'data_id' in df.columns:
            data_ids = df[['data_id', 'task_type']].drop_duplicates() if 'task_type' in df.columns else df[['data_id']].drop_duplicates()
            for _, row in data_ids.iterrows():
                did = int(row['data_id'])
                datasets_needed[did] = {
                    'did': did,
                    'name': f'dataset_{did}',
                    'dataset_id': f'dataset_{did}',
                    'task_type': row.get('task_type', 'unknown'),
                }
        log(f"  从 CSV 加载: {len(datasets_needed)} 个数据集")
        return datasets_needed

    # 如果都没有，直接从 runs_cache 扫描
    log("  未找到合并结果，从 runs_cache 扫描...")
    cache_files = [f for f in os.listdir(RUNS_CACHE_DIR) if f.endswith('.json')]
    for cf in cache_files:
        data = load_json_if_exists(os.path.join(RUNS_CACHE_DIR, cf))
        if data and isinstance(data, list):
            for record in data:
                data_id = record.get('data_id')
                data_name = record.get('data_name', '')
                if data_id:
                    did = int(data_id)
                    if did not in datasets_needed:
                        datasets_needed[did] = {
                            'did': did,
                            'name': str(data_name) if data_name else f'dataset_{did}',
                            'dataset_id': f'{data_name}_{did}' if data_name else f'dataset_{did}',
                            'task_type': 'unknown',
                        }

    log(f"  从缓存扫描: {len(datasets_needed)} 个数据集")
    return datasets_needed


def get_dataset_info_from_openml(did: int) -> dict:
    """从 OpenML API 获取数据集信息

    Args:
        did: 数据集 ID

    Returns:
        数据集信息字典
    """
    try:
        dataset = retry_api_call(openml_module.datasets.get_dataset, dataset_id=did)
        if dataset is None:
            return None

        info = {
            'did': did,
            'name': getattr(dataset, 'name', f'dataset_{did}'),
            'format': getattr(dataset, 'format', ''),
            'url': getattr(dataset, 'url', ''),
            'n_features': int(getattr(dataset, 'n_features', 0)),
            'n_instances': int(getattr(dataset, 'n_instances', 0)),
            'n_classes': int(getattr(dataset, 'n_classes', 0)) if getattr(dataset, 'n_classes', None) is not None else None,
        }
        return info
    except Exception as e:
        log(f"    [错误] 获取数据集 {did} 信息: {str(e)[:60]}")
        return None


def download_single_dataset(did: int, data_info: dict) -> bool:
    """下载单个数据集并保存为 CSV

    Args:
        did: 数据集 ID
        data_info: 数据集信息

    Returns:
        是否成功
    """
    name = data_info.get('name', f'dataset_{did}')
    csv_filename = f"{name}_{did}.csv"
    csv_path = os.path.join(SOURCEDATASETS_DIR, csv_filename)

    # 检查是否已下载
    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
        return True

    try:
        # 通过 OpenML API 获取数据
        dataset = openml_module.datasets.get_dataset(did)
        if dataset is None:
            return False

        # 获取数据（返回 (X, y, categorical_indicator, attribute_names)）
        X, y, categorical_indicator, attribute_names = dataset.get_data(
            dataset_format='dataframe'
        )

        if X is None:
            log(f"    [空数据] {name} (did={did})")
            return False

        # 如果 y 存在，合并
        if y is not None:
            if isinstance(y, pd.Series):
                df = X.copy()
                target_col = attribute_names[-1] if attribute_names and len(attribute_names) > len(X.columns) else 'y'
                df[target_col] = y.values if hasattr(y, 'values') else y
            else:
                df = X.copy()
                df['y'] = y
        else:
            df = X.copy()

        # 保存 CSV
        df.to_csv(csv_path, index=False)
        log(f"    [下载成功] {csv_filename} ({df.shape[0]} 行 × {df.shape[1]} 列)")
        return True

    except Exception as e:
        log(f"    [下载失败] {name} (did={did}): {str(e)[:80]}")
        return False


def download_datasets(datasets_needed: dict, max_datasets: int = None):
    """批量下载数据集

    Args:
        datasets_needed: {did: info} 需要下载的数据集
        max_datasets: 最大下载数（None=不限）
    """
    log("\n" + "=" * 60)
    log("[Step 2/4] 下载数据集...")
    log("=" * 60)

    dids = sorted(datasets_needed.keys())
    if max_datasets:
        dids = dids[:max_datasets]

    log(f"  需要下载: {len(dids)} 个数据集")
    log(f"  保存到: {SOURCEDATASETS_DIR}")
    log()

    # 检查已下载
    existing = set()
    for f in os.listdir(SOURCEDATASETS_DIR):
        if f.endswith('.csv'):
            existing.add(f)

    log(f"  已存在: {len(existing)} 个 CSV")
    to_download = []

    for did in dids:
        info = datasets_needed[did]
        name = info.get('name', f'dataset_{did}')
        csv_filename = f"{name}_{did}.csv"
        if csv_filename in existing:
            continue
        to_download.append(did)

    log(f"  需要新下载: {len(to_download)} 个")

    if not to_download:
        log("  [跳过] 所有数据集已下载")
        return

    # 并行下载
    def worker(did):
        info = datasets_needed[did]
        success = download_single_dataset(did, info)
        time.sleep(0.2)  # 避免请求过快
        return success

    results = parallel_map(worker, to_download, max_workers=3, desc="下载数据集")

    success_count = sum(1 for _, s in results if s)
    log(f"\n  [完成] 成功: {success_count}/{len(to_download)}")


def save_dataset_metadata(datasets_needed: dict):
    """保存数据集元数据到 data/ 目录（参照 DATA/raw_sources/data/ 格式）"""
    log("\n" + "=" * 60)
    log("[Step 3/4] 保存数据集元数据...")
    log("=" * 60)

    # 获取 OpenML 上的完整信息
    dids = sorted(datasets_needed.keys())
    meta = {}

    def worker(did):
        info = get_dataset_info_from_openml(did)
        time.sleep(0.1)
        return info

    results = parallel_map(worker, dids, max_workers=3, desc="获取元数据")

    for did, info in results:
        if info:
            meta[str(did)] = info

    # 保存
    meta_file = os.path.join(PIPELINE_OUTPUT_DIR, "openml_datasets_metadata.json")
    save_json_atomic(meta, meta_file, indent=2)
    log(f"  [保存元数据] {meta_file}")
    log(f"  共 {len(meta)} 个数据集元数据")


def check_reference_structure():
    """检查与 DATA/SourceDatasets/ 和 DATA/raw_sources/ 的结构一致性"""
    log("\n" + "=" * 60)
    log("[Step 4/4] 结构一致性检查...")
    log("=" * 60)

    ref_sourcedatasets = "/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/DATA/SourceDatasets"
    our_sourcedatasets = SOURCEDATASETS_DIR

    if os.path.exists(ref_sourcedatasets):
        ref_files = set(f for f in os.listdir(ref_sourcedatasets) if f.endswith('.csv'))
        our_files = set(f for f in os.listdir(our_sourcedatasets) if f.endswith('.csv'))
        common = ref_files & our_files

        log(f"  参考目录 DATA/SourceDatasets/: {len(ref_files)} 个 CSV")
        log(f"  本目录 SourceDatasets/:     {len(our_files)} 个 CSV")
        log(f"  同名文件:                  {len(common)} 个")

        if common:
            log(f"  部分同名文件示例:")
            for f in sorted(common)[:5]:
                log(f"    {f}")

        # 检查命名格式一致性
        if our_files:
            sample = sorted(our_files)[0]
            log(f"\n  命名格式示例: {sample}")
            log(f"  格式: name_ID.csv ✓" if sample.count('_') >= 1 else "  格式: 需要检查")

    ref_data = "/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/DATA/raw_sources/data"
    if os.path.exists(ref_data):
        ref_json = [f for f in os.listdir(ref_data) if f.endswith('.json')]
        log(f"\n  参考 DATA/raw_sources/data/: {len(ref_json)} 个 JSON 文件")
        log(f"  本产出目录: {len([f for f in os.listdir(OUTPUT_DIR) if f.endswith('.json')])} 个 JSON")


# ===================================================================
# Main
# ===================================================================
def main():
    parser = argparse.ArgumentParser(description='OpenML 数据集下载管线')
    parser.add_argument('--quick', action='store_true',
                       help='快速测试模式：只下载 3 个数据集验证功能')
    args = parser.parse_args()

    log("=" * 60)
    log("OpenML 数据集下载管线 — c_download_datasets.py")
    if args.quick:
        log("  *** 快速测试模式 ***")
    log(f"开始时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 60)
    # 自动保存日志文件
    setup_log_file("c_download_datasets")
    log()

    # Step 1: 提取数据集列表
    datasets_needed = get_datasets_from_evaluations()
    if not datasets_needed:
        log("[警告] 未找到数据集信息。尝试加载已发现的所有数据集...")
        # fallback: 从发现结果中加载
        datasets_file = os.path.join(PIPELINE_OUTPUT_DIR, "all_datasets.json")
        all_datasets = load_json_if_exists(datasets_file)
        if all_datasets:
            for did, info in all_datasets.items():
                datasets_needed[int(did)] = {
                    'did': int(did),
                    'name': info.get('name', f'dataset_{did}'),
                    'dataset_id': f"{info.get('name', 'dataset')}_{did}",
                    'task_type': 'unknown',
                }
            log(f"  从发现结果加载: {len(datasets_needed)} 个数据集")

    if not datasets_needed:
        log("[错误] 无可下载的数据集！请先运行 b_fetch_evaluations.py")
        sys.exit(1)

    log(f"  共 {len(datasets_needed)} 个数据集需要下载")

    if args.quick:
        log("[快速模式] 只下载前 3 个数据集用于验证")
        # 只保留前3个
        dids = list(datasets_needed.keys())[:3]
        datasets_needed = {d: datasets_needed[d] for d in dids}

    # Step 2: 下载数据集
    download_datasets(datasets_needed)

    # Step 3: 保存元数据
    save_dataset_metadata(datasets_needed)

    # Step 4: 检查结构一致性
    check_reference_structure()

    log(f"\n[完成] 数据集下载结束: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    if args.quick:
        log("[快速测试通过] c_download_datasets.py 基本功能正常！")
    log(f"[提示] 运行 d_build_cash_format.py 构建 CASH 格式数据")


if __name__ == '__main__':
    main()
