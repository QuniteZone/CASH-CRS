"""
0.run_pipeline.py — CASH 数据管线统一入口

按顺序运行 6 个数据源的提取流程，最终生成:
  tools/1.AutoSklearn/data/1AutoSklearn.json
  tools/2.Exploring One Million/data/1ExploringOne.json
  tools/3.PMLB/data/1PMLB.json
  tools/4.HPOBench/data/1hpobench.json
  tools/5.TabRepo/data/1TabRepo.json
  tools/6.why/data/1WHY.json

【执行逻辑】
每个数据源的流程分为 3 个阶段:
  阶段1: 从原始论文数据提取配置记录 → 中间 JSON
  阶段2: 从 OpenML 下载数据集 CSV → data/*.csv
  阶段3: 重命名 dataset_id + 输出最终 JSON

每个阶段都会检查目标文件是否已存在，避免重复工作。

【依赖的外部数据】
  这些文件路径已在各脚本中硬编码，本脚本只负责调用它们:
  - Auto-sklearn 元学习文件: 参考、阅读论文/Auto-sklearn/...
  - Exploring One Million: 参考、阅读论文/Exploring One Million/...
  - PMLB: 参考、阅读论文/PMLB/...
  - HPOBench: 参考、阅读论文/HPOBench/...
  - TabRepo: 参考、阅读论文/TabRepo/...
  - WHY: 参考、阅读论文/why do/...

【运行方式】
  cd tools/
  python 0.run_pipleine.py
  # 或选择性运行:
  python 0.run_pipleine.py --skip-download  # 跳过 OpenML 下载
  python 0.run_pipleine.py --only 1,4       # 只跑源1和源4
"""

import os
import sys
import time
import shutil
import argparse

# ===================================================================
# 项目路径 (动态获取，与 __file__ 位置解耦)
# ===================================================================
_PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_PIPELINE_DIR)  # tools/ 的上一级 = 项目根


def _log(msg):
    """带时间戳 + flush 的日志输出。"""
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def _run_script(script_path, module_func=None, step_name="", required_outputs=None, skip_if_exist=None):
    """
    运行一个 Python 脚本中的指定函数或整个文件。

    Parameters
    ----------
    script_path : str
        脚本的完整路径。
    module_func : str or None
        "module:function" 格式，如 "extract_cash_data:analyze_and_extract"。
        为 None 时直接作为 __main__ 执行整个文件。
    step_name : str
        步骤描述，用于日志。
    required_outputs : list[str] or None
        如果这些文件都已存在，跳过此步骤。
    skip_if_exist : list[str] or None
        与 required_outputs 含义相同（兼容命名）。
    """
    outputs_to_check = required_outputs or skip_if_exist or []

    # 检查输出是否已存在
    if outputs_to_check:
        all_exist = all(os.path.exists(p) for p in outputs_to_check)
        if all_exist:
            _log(f"    [跳过] {step_name} — 输出文件已存在")
            return True

    _log(f"    [运行] {step_name} ...")

    # 确保脚本所在目录在 sys.path 中
    script_dir = os.path.dirname(script_path)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)

    try:
        if module_func:
            # 执行指定函数
            module_name, func_name = module_func.split(":")
            import importlib
            mod = importlib.import_module(module_name)
            func = getattr(mod, func_name)
            func()
        else:
            # 作为 __main__ 执行整个文件
            with open(script_path, 'r', encoding='utf-8') as f:
                code = f.read()
            compiled = compile(code, script_path, 'exec')
            exec(compiled, {'__name__': '__main__', '__file__': script_path})

        _log(f"    [完成] {step_name}")
        return True

    except Exception as e:
        _log(f"    [失败] {step_name}: {e}")
        import traceback
        traceback.print_exc()
        return False


def _copy_file(src, dst, step_name=""):
    """带检查的文件复制。"""
    if os.path.exists(dst):
        _log(f"    [跳过] {step_name} — 目标文件已存在: {dst}")
        return True
    if not os.path.exists(src):
        _log(f"    [失败] {step_name} — 源文件不存在: {src}")
        return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    _log(f"    [完成] {step_name} → {dst}")
    return True


# ===================================================================
# 源1: AutoSklearn
# ===================================================================

def run_source_1(skip_download=False):
    """运行 1.AutoSklearn 的完整提取流程。"""
    _log("")
    _log("=" * 55)
    _log("源1: 1.AutoSklearn")
    _log("=" * 55)

    base = os.path.join(_PIPELINE_DIR, "1.AutoSklearn")
    data_dir = os.path.join(base, "data")

    # 中间产物路径
    full_csv = os.path.join(data_dir, "AutoSklearnFull.csv")
    no_preproc_json = os.path.join(data_dir, "AutoSklearnNoFeatureProcessing.json")
    final_json = os.path.join(data_dir, "1AutoSklearn.json")

    # ---- 阶段1: 提取 Auto-sklearn 元学习数据 ----
    # extract_cash_data.py 解析 Auto-sklearn 的 ARFF 文件 → AutoSklearnFull.csv
    _run_script(
        os.path.join(base, "extract_cash_data.py"),
        module_func="extract_cash_data:analyze_and_extract",
        step_name="[AutoSklearn] 阶段1a: 提取 ARFF 数据 → AutoSklearnFull.csv",
        required_outputs=[full_csv],
    )

    # filter_cash_data.py 筛选 no_preprocessing → JSON
    _run_script(
        os.path.join(base, "filter_cash_data.py"),
        module_func="filter_cash_data:filter_data",
        step_name="[AutoSklearn] 阶段1b: 过滤 → AutoSklearnNoFeatureProcessing.json",
        required_outputs=[no_preproc_json],
    )

    # ---- 阶段2: 下载数据集 CSV ----
    if not skip_download:
        _run_script(
            os.path.join(base, "download_openml_data.py"),
            module_func="download_openml_data:main",
            step_name="[AutoSklearn] 阶段2: 从 OpenML 下载数据集 CSV",
        )

    # ---- 阶段3: 重命名 dataset_id + 输出最终 JSON ----
    # main_run.py Step 3 用 openml_cache 中的 XML 将 dataset_id 从原名改为 Name_ID
    _run_script(
        os.path.join(base, "main_run.py"),
        module_func="__main__",
        step_name="[AutoSklearn] 阶段3: 重命名 dataset_id → Name_ID 格式",
        required_outputs=[no_preproc_json],
    )

    # 复制为最终文件名
    _copy_file(no_preproc_json, final_json,
               "[AutoSklearn] 输出最终 JSON → 1AutoSklearn.json")


# ===================================================================
# 源2: Exploring One Million
# ===================================================================

def run_source_2(skip_download=False):
    """运行 2.Exploring One Million 的完整提取流程。"""
    _log("")
    _log("=" * 55)
    _log("源2: 2.Exploring One Million")
    _log("=" * 55)

    base = os.path.join(_PIPELINE_DIR, "2.Exploring One Million")
    data_dir = os.path.join(base, "data")

    no_preproc_json = os.path.join(data_dir, "ExploringOneMillionNoFeatureProcessing.json")
    final_json = os.path.join(data_dir, "1ExploringOne.json")

    # ---- 阶段1: 提取 ----
    _run_script(
        os.path.join(base, "main_extract.py"),
        module_func="__main__",
        step_name="[ExploringOne] 阶段1: 提取 CSV → ExploringOneMillionNoFeatureProcessing.json",
        required_outputs=[no_preproc_json],
    )

    # ---- 阶段2: 下载数据集 CSV ----
    if not skip_download:
        _run_script(
            os.path.join(base, "download_datasets.py"),
            module_func="download_datasets:main",
            step_name="[ExploringOne] 阶段2: 从 OpenML 下载数据集 CSV",
        )

    # ---- 阶段3: 输出最终 JSON ----
    # ExploringOne 在 main_extract.py 中已经在内存中完成了 dataset_123 → Name_ID 的转换
    # 所以 no_preproc_json 中的 dataset_id 已经是 Name_ID 格式，直接复制即可
    _copy_file(no_preproc_json, final_json,
               "[ExploringOne] 输出最终 JSON → 1ExploringOne.json")


# ===================================================================
# 源3: PMLB
# ===================================================================

def run_source_3(skip_download=False):
    """运行 3.PMLB 的完整提取流程。"""
    _log("")
    _log("=" * 55)
    _log("源3: 3.PMLB")
    _log("=" * 55)

    base = os.path.join(_PIPELINE_DIR, "3.PMLB")
    data_dir = os.path.join(base, "data")

    clean_json = os.path.join(data_dir, "PMLB_benchmarks_clean.json")
    mapping_file = os.path.join(data_dir, "id_mapping.json")
    final_json_before_dl = os.path.join(data_dir, "PMLB_benchmarks_final.json")
    final_json = os.path.join(data_dir, "1PMLB.json")

    # ---- 阶段1: 从 TSV 提取 ----
    _run_script(
        os.path.join(base, "extract_pmlb_data.py"),
        module_func="extract_pmlb_data:main",
        step_name="[PMLB] 阶段1a: 提取 TSV → PMLB_benchmarks_clean.json",
        required_outputs=[clean_json],
    )

    # ---- 阶段2: 构建 ID 映射 + 重命名 ----
    # 2a: 从已有 CSV 文件名构建映射 (build_mapping.py → id_mapping.json)
    _run_script(
        os.path.join(base, "build_mapping.py"),
        module_func="__main__",
        step_name="[PMLB] 阶段2a: 构建 dataset_id 映射",
        required_outputs=[mapping_file],
    )

    # 2b: 补充 OpenML 查询缺失的映射 (build_full_mapping.py → 更新 id_mapping.json)
    _run_script(
        os.path.join(base, "build_full_mapping.py"),
        module_func="__main__",
        step_name="[PMLB] 阶段2b: 补充缺失映射 (查询 OpenML)",
        required_outputs=[mapping_file],
    )

    # 2c: 用映射重命名 clean.json → final.json
    _run_script(
        os.path.join(base, "update_pmlb_json.py"),
        module_func="__main__",
        step_name="[PMLB] 阶段2c: 重命名 dataset_id → Name_ID 格式",
        required_outputs=[final_json_before_dl],
    )

    # ---- 阶段3: 下载数据集 CSV ----
    if not skip_download:
        _run_script(
            os.path.join(base, "download_datasets_pmlb.py"),
            module_func="download_datasets_pmlb:main",
            step_name="[PMLB] 阶段3: 从 OpenML 下载数据集 CSV",
        )

    # 输出最终 JSON
    _copy_file(final_json_before_dl, final_json,
               "[PMLB] 输出最终 JSON → 1PMLB.json")


# ===================================================================
# 源4: HPOBench
# ===================================================================

def run_source_4(skip_download=False):
    """运行 4.HPOBench 的完整提取流程。"""
    _log("")
    _log("=" * 55)
    _log("源4: 4.HPOBench")
    _log("=" * 55)

    base = os.path.join(_PIPELINE_DIR, "4.HPOBench")
    data_dir = os.path.join(base, "data")

    raw_json = os.path.join(data_dir, "hpobench_cash_data.json")
    agg_json = os.path.join(data_dir, "hpobench_cash_data_aggregated.json")
    final_json = os.path.join(data_dir, "1hpobench.json")

    # ---- 阶段1a: 从 HPOBench parquet 提取 ----
    _run_script(
        os.path.join(base, "extract_cash_runs.py"),
        module_func="extract_cash_runs:main",
        step_name="[HPOBench] 阶段1a: 提取 Parquet → hpobench_cash_data.json",
        required_outputs=[raw_json],
    )

    # ---- 阶段1b: 聚合去重 ----
    _run_script(
        os.path.join(base, "process_hpobench_data_simple_v2.py"),
        module_func="process_hpobench_data_simple_v2:process_data",
        step_name="[HPOBench] 阶段1b: 聚合去重 → hpobench_cash_data_aggregated.json",
        required_outputs=[agg_json],
    )

    # ---- 阶段2: 下载数据集 CSV ----
    if not skip_download:
        _run_script(
            os.path.join(base, "download_hpobench_datasets_final.py"),
            module_func="download_hpobench_datasets_final:main",
            step_name="[HPOBench] 阶段2: 从 OpenML 下载数据集 CSV",
        )

    # ---- 阶段3: 输出最终 JSON ----
    _copy_file(agg_json, final_json,
               "[HPOBench] 输出最终 JSON → 1hpobench.json")


# ===================================================================
# 源5: TabRepo
# ===================================================================

def run_source_5(skip_download=False):
    """运行 5.TabRepo 的完整提取流程。"""
    _log("")
    _log("=" * 55)
    _log("源5: 5.TabRepo")
    _log("=" * 55)

    base = os.path.join(_PIPELINE_DIR, "5.TabRepo")
    data_dir = os.path.join(base, "data")

    records_json = os.path.join(data_dir, "TabRepo_Records.json")
    final_json = os.path.join(data_dir, "1TabRepo.json")

    # ---- 阶段1: 从 TabRepo parquet 提取 ----
    _run_script(
        os.path.join(base, "generate_tabrepo_json.py"),
        module_func="generate_tabrepo_json:main",
        step_name="[TabRepo] 阶段1: 提取 Parquet → TabRepo_Records.json",
        required_outputs=[records_json],
    )

    # ---- 阶段2: 下载数据集 CSV ----
    if not skip_download:
        _run_script(
            os.path.join(base, "download_tabrepo_datasets.py"),
            module_func="download_tabrepo_datasets:main",
            step_name="[TabRepo] 阶段2: 从 OpenML 下载数据集 CSV",
        )

    # ---- 阶段3: 输出最终 JSON ----
    _copy_file(records_json, final_json,
               "[TabRepo] 输出最终 JSON → 1TabRepo.json")


# ===================================================================
# 源6: WHY
# ===================================================================

def run_source_6(skip_download=False):
    """运行 6.why 的完整提取流程。"""
    _log("")
    _log("=" * 55)
    _log("源6: 6.why")
    _log("=" * 55)

    base = os.path.join(_PIPELINE_DIR, "6.why")
    data_dir = os.path.join(base, "data")

    why_json = os.path.join(data_dir, "why_benchmark_data.json")
    final_json = os.path.join(data_dir, "1WHY.json")

    # ---- 阶段1: 从 WHY 基准 CSV 提取 ----
    _run_script(
        os.path.join(base, "process_csv_to_json_v2.py"),
        module_func="process_csv_to_json_v2:process_benchmark_data",
        step_name="[WHY] 阶段1a: 提取 CSV → why_benchmark_data.json",
        required_outputs=[why_json],
    )

    # 修复 JSON 合规性（清理 -Infinity / NaN）
    _run_script(
        os.path.join(base, "fix_json_compliance.py"),
        module_func="fix_json_compliance:clean_json_data",
        step_name="[WHY] 阶段1b: 修复 JSON 合规性",
        required_outputs=[why_json],
    )

    # ---- 阶段2: 下载数据集 CSV + 更新 JSON 中的 dataset_id ----
    if not skip_download:
        _run_script(
            os.path.join(base, "download_why_datasets.py"),
            module_func="download_why_datasets:main",
            step_name="[WHY] 阶段2: 从 OpenML 下载数据集 CSV (同时更新 JSON)",
        )

    # ---- 阶段3: 输出最终 JSON ----
    _copy_file(why_json, final_json,
               "[WHY] 输出最终 JSON → 1WHY.json")


# ===================================================================
# ExtractFromCacheAndRefactor — 集中式 OpenML 提取 + JSON 更新
# ===================================================================

def run_extract_from_cache(skip_download=False):
    """
    运行 ExtractFromCacheAndRefactor.py。

    该脚本统一扫描各工具的 openml_cache 目录，
    将 OpenML 缓存数据导出为 CSV，同时更新 JSON 中的 dataset_id。
    这是各源在单独完成阶段1后，统一执行阶段2+3的替代方案。
    """
    if skip_download:
        _log("  [跳过] ExtractFromCacheAndRefactor — 已跳过下载")
        return

    _log("")
    _log("=" * 55)
    _log("ExtractFromCacheAndRefactor — 统一提取 + 重命名")
    _log("=" * 55)

    _run_script(
        os.path.join(_PIPELINE_DIR, "ExtractFromCacheAndRefactor.py"),
        module_func="ExtractFromCacheAndRefactor:main",
        step_name="[统一] 从 OpenML 缓存提取 CSV + 更新 JSON dataset_id",
    )


# ===================================================================
# 主入口
# ===================================================================

def main():
    parser = argparse.ArgumentParser(
        description="CASH 数据管线 — 生成 6 个原始源 JSON 文件"
    )
    parser.add_argument(
        "--only", type=str, default=None,
        help="只运行指定的源，逗号分隔。如 --only 1,4 (1=AutoSklearn, 2=ExploringOne, "
             "3=PMLB, 4=HPOBench, 5=TabRepo, 6=WHY)"
    )
    parser.add_argument(
        "--skip-download", action="store_true", default=False,
        help="跳过 OpenML 数据集下载（只重新生成 JSON）"
    )
    parser.add_argument(
        "--use-cache-refactor", action="store_true", default=False,
        help="使用 ExtractFromCacheAndRefactor 统一处理 CSV 提取 + JSON 更新 "
             "（替代各源独立的 download 脚本）"
    )
    args = parser.parse_args()

    start_time = time.time()
    _log("=" * 55)
    _log("CASH 数据管线启动")
    _log(f"项目根目录: {_PROJECT_ROOT}")
    _log(f"跳过 OpenML 下载: {args.skip_download}")
    _log(f"使用统一缓存提取: {args.use_cache_refactor}")
    _log("=" * 55)

    # 确定要运行的源
    sources_to_run = [1, 2, 3, 4, 5, 6]
    if args.only:
        sources_to_run = [int(x.strip()) for x in args.only.split(",")]

    source_functions = {
        1: run_source_1,
        2: run_source_2,
        3: run_source_3,
        4: run_source_4,
        5: run_source_5,
        6: run_source_6,
    }

    # 运行选中的源
    for src_id in sources_to_run:
        if src_id not in source_functions:
            _log(f"[警告] 未知源编号: {src_id}，跳过")
            continue
        try:
            source_functions[src_id](skip_download=args.skip_download)
        except Exception as e:
            _log(f"[错误] 源{src_id} 执行失败: {e}")
            import traceback
            traceback.print_exc()

    # 如果启用，运行统一提取
    if args.use_cache_refactor:
        run_extract_from_cache(skip_download=args.skip_download)

    elapsed = time.time() - start_time
    _log("")
    _log("=" * 55)
    _log(f"管线运行完毕！总耗时: {elapsed:.0f}s ({elapsed / 60:.1f}min)")
    _log("=" * 55)

    # 检查最终产物
    expected = {
        "1.AutoSklearn": "1AutoSklearn.json",
        "2.Exploring One Million": "1ExploringOne.json",
        "3.PMLB": "1PMLB.json",
        "4.HPOBench": "1hpobench.json",
        "5.TabRepo": "1TabRepo.json",
        "6.why": "1WHY.json",
    }
    _log("")
    _log("最终产物检查:")
    for subdir, fname in expected.items():
        fpath = os.path.join(_PIPELINE_DIR, subdir, "data", fname)
        if os.path.exists(fpath):
            size_mb = os.path.getsize(fpath) / (1024 * 1024)
            _log(f"  [OK]   {subdir}/data/{fname} ({size_mb:.1f} MB)")
        else:
            _log(f"  [MISS] {subdir}/data/{fname}")


if __name__ == "__main__":
    main()
