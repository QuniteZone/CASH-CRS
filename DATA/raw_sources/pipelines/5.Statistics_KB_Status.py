"""
统计知识库状态

输出日志到 DATA/raw_sources/data/kb_statistics.log（覆盖式写入）。
输出数据集 × 算法记录数及行列合计到 DATA/Storage/Knowledge_Base_Statistics.xlsx。
需要安装 openpyxl；同名数据集跨来源合并，算法沿用注册表的别名映射。

统计内容：
  1. 各来源的数据集数量与算法配置数量（含占比）
  2. 各算法数量（含占比），分类/回归任务数量（含占比）
  3. 交叉分析：来源 × 任务类型，来源 × 算法

运行方式：
  cd CASH项目根目录
  python DATA/raw_sources/pipelines/5.Statistics_KB_Status.py
"""

import json
import os
import sys
import time
from datetime import datetime
from collections import defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

# ── 项目路径 ───────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))       # DATA/raw_sources/pipelines/
RAW_SOURCES_DIR = os.path.dirname(SCRIPT_DIR)                 # DATA/raw_sources/
DATA_DIR = os.path.dirname(RAW_SOURCES_DIR)                   # DATA/
PROJECT_ROOT = os.path.dirname(DATA_DIR)                      # 项目根目录
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from Utils.algorithm_registry import get_registry

# ── 日志配置（仅文件日志，无标准输出） ─────────────────────
LOG_DIR = os.path.join(RAW_SOURCES_DIR, "data")
LOG_FILE = os.path.join(LOG_DIR, "kb_statistics.log")
os.makedirs(LOG_DIR, exist_ok=True)


def log(msg, start_time=None, console=True):
    """写入带时间戳的日志行 + 可选控制台输出。

    Parameters
    ----------
    console : bool
        为 True 时额外打印到控制台（进度场景用）。
    """
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if start_time is not None:
        elapsed = time.time() - start_time
        line = f"[{ts}] {msg} (已耗时 {elapsed:.1f}s)"
    else:
        line = f"[{ts}] {msg}"
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    if console:
        print(line, flush=True)


def fmt_pct(n, total):
    """格式化百分比字符串。"""
    if total == 0:
        return "0.00%"
    return f"{100.0 * n / total:.2f}%"


def sep(title):
    """输出分隔线标题（同时输出到控制台）。"""
    log("", console=True)
    log("=" * 70, console=True)
    log(f"  {title}", console=True)
    log("=" * 70, console=True)


def export_dataset_algorithm_counts(counts, output_path):
    """按数据集名称跨来源合并，导出记录数量矩阵及行列合计。"""
    datasets = sorted(counts)
    algorithms = sorted({algo for values in counts.values() for algo in values})
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Dataset Algorithm Counts"
    sheet.append(["Dataset", *algorithms, "Total"])
    total_col = len(algorithms) + 2
    last_algo_col = get_column_letter(total_col - 1)
    for row, dataset in enumerate(datasets, start=2):
        sheet.append([
            dataset,
            *[counts[dataset].get(algo, 0) for algo in algorithms],
            f"=SUM(B{row}:{last_algo_col}{row})" if algorithms else "=0",
        ])
        sheet.cell(row, 1).data_type = "s"
    total_row = len(datasets) + 2
    sheet.cell(total_row, 1, "Total")
    for col in range(2, total_col + 1):
        letter = get_column_letter(col)
        sheet.cell(total_row, col, f"=SUM({letter}2:{letter}{total_row - 1})" if datasets else "=0")
    for cell in sheet[1]:
        cell.data_type = "s"
    sheet["A1"].comment = Comment(
        f"Source: DATA/Storage/cash_kb.db, kv_store; generated {datetime.now():%Y-%m-%d %H:%M:%S}. "
        "Rows merge identical Dataset_Meta_Info.Name values across sources. "
        "Algorithm names use Utils.algorithm_registry aliases. Cells count records, not unique configurations.",
        "KB Statistics",
    )
    for row in sheet:
        for cell in row:
            emphasis = cell.row in (1, total_row) or cell.column == total_col
            cell.font = Font(name="Arial", size=11, bold=emphasis,
                             color="FFFFFF" if cell.row == 1 else "000000")
            if emphasis:
                cell.fill = PatternFill("solid", fgColor="1F4E78" if cell.row == 1 else "D9E2F3")
            if cell.column > 1 and cell.row > 1:
                cell.number_format = "#,##0"
            if cell.row == 1:
                cell.alignment = Alignment(wrap_text=True, vertical="center")
    sheet.column_dimensions["A"].width = 42
    for col in range(2, total_col + 1):
        sheet.column_dimensions[get_column_letter(col)].width = 20
    sheet.row_dimensions[1].height = 42
    sheet.freeze_panes = "B2"
    sheet.auto_filter.ref = f"A1:{get_column_letter(total_col)}{total_row - 1}"
    workbook.save(output_path)
    workbook.close()


# ===================================================================
# 主流程
# ===================================================================
def main():
    start_time = time.time()
    # 第一步：清空日志（覆盖式写入）
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] 知识库统计报告开始\n")
        f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] 数据库: DATA/Storage/cash_kb.db\n")
    # 同时输出到控制台
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] 知识库统计报告开始", flush=True)
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] 数据库: DATA/Storage/cash_kb.db", flush=True)
    log(f"日志文件: {LOG_FILE}")

    # ── 加载算法注册表 ──
    registry, alias_map = get_registry()
    log(f"算法注册表已加载: {len(registry)} 个基础算法, {len(alias_map)} 个别名映射")

    # ── 连接数据库 ──
    import sqlite3
    db_path = os.path.join(PROJECT_ROOT, "DATA/Storage/cash_kb.db")
    conn = sqlite3.connect(Path(db_path).as_uri() + "?mode=ro", uri=True)
    cursor = conn.cursor()

    # 获取总记录数
    cursor.execute("SELECT COUNT(*) FROM kv_store")
    total_records = cursor.fetchone()[0]
    log(f"知识库总记录数: {total_records:,}", console=True)
    log("", console=True)

    # ── 统计用累加器 ──
    # 来源统计: source → { "records": count, "datasets": set }
    source_stats = defaultdict(lambda: {"records": 0, "datasets": set()})
    # 算法统计: canonical_algo → count (records)
    algo_stats = defaultdict(int)
    # 任务类型统计: task_type_label → count
    task_stats = defaultdict(int)
    # 交叉统计: (source, task_type_label) → count
    cross_task = defaultdict(int)
    # 交叉统计: (source, canonical_algo) → count
    cross_algo = defaultdict(int)
    # 原始算法名 → 规范化名 缓存（减少 registry 查询）
    algo_normalize_cache = {}
    dataset_algorithm_counts = defaultdict(lambda: defaultdict(int))
    skipped = 0

    # ── 遍历所有记录 ──
    BATCH_SIZE = 50000
    cursor.execute("SELECT key, value FROM kv_store")
    processed = 0
    last_log = time.time()

    log("开始遍历知识库记录 ...", console=True)
    while True:
        rows = cursor.fetchmany(BATCH_SIZE)
        if not rows:
            break

        for key, value_str in rows:
            try:
                record = json.loads(value_str)
            except json.JSONDecodeError:
                skipped += 1
                continue

            # ── 提取字段 ──
            source = record.get("Source", "Unknown")

            ds_name = record.get("Dataset_Meta_Info", {}).get("Name", "Unknown")

            # 算法名（原始，需要用注册表规范化）
            algo_raw = record.get("Algorithm_Configuration", {}).get(
                "Algorithm", "Unknown"
            )

            # 任务类型（从元特征的 task_type 字段获取：0.5=分类, 0.0=回归）
            task_val = (
                record.get("Dataset_Meta_Info", {})
                .get("Meta_Features", {})
                .get("Explicit", {})
                .get("task_type", None)
            )
            if task_val == 0.5:
                task_label = "Classification"
            elif task_val == 0.0:
                task_label = "Regression"
            else:
                task_label = f"Unknown({task_val})"

            # ── 规范化算法名 ──
            if algo_raw in algo_normalize_cache:
                algo_canonical = algo_normalize_cache[algo_raw]
            else:
                algo_canonical = alias_map.get(algo_raw, algo_raw)
                algo_normalize_cache[algo_raw] = algo_canonical

            # ── 累加计数 ──
            source_stats[source]["records"] += 1
            source_stats[source]["datasets"].add(ds_name)

            algo_stats[algo_canonical] += 1
            task_stats[task_label] += 1
            cross_task[(source, task_label)] += 1
            cross_algo[(source, algo_canonical)] += 1
            dataset_algorithm_counts[ds_name][algo_canonical] += 1

            processed += 1

        # 进度日志
        now = time.time()
        if now - last_log >= 3.0:  # 每 3 秒输出一次进度
            pct = 100.0 * processed / total_records
            speed = processed / (now - start_time)
            eta = (total_records - processed) / speed if speed > 0 else 0
            log(
                f"  进度: {processed:,}/{total_records:,} ({fmt_pct(processed, total_records)}) "
                f"| 速度: {speed:.0f} 条/秒 | 预计剩余: {eta:.0f}s",
                start_time=start_time, console=True,
            )
            last_log = now

    conn.close()

    # ── 按算法名排序（从多到少） ──
    sorted_algos = sorted(algo_stats.items(), key=lambda x: -x[1])
    sorted_tasks = sorted(task_stats.items(), key=lambda x: -x[1])
    sorted_sources = sorted(source_stats.items(), key=lambda x: -x[1]["records"])

    # ── 总完成 ──
    total_time = time.time() - start_time
    log(
        f"遍历完成: 共处理 {processed:,} 条记录, 耗时 {total_time:.1f}s",
        start_time=start_time, console=True,
    )

    # ===================================================================
    # 输出统计报告
    # ===================================================================

    # ──── 1. 各来源统计 ────
    sep("1. 各来源数据集数量与算法配置数量")

    log(f"  {'来源':<20} {'数据集数':>10} {'配置记录数':>15} {'占比':>8}")
    log(f"  {'-'*55}")
    for src, stats in sorted_sources:
        ds_cnt = len(stats["datasets"])
        rec_cnt = stats["records"]
        log(
            f"  {src:<20} {ds_cnt:>10} {rec_cnt:>15,} {fmt_pct(rec_cnt, total_records):>8}"
        )
    log(f"  {'-'*55}")
    log(
        f"  {'合计':<20} {sum(len(s['datasets']) for s in source_stats.values()):>10}"
        f" {total_records:>15,} {'100.00%':>8}"
    )

    # ──── 2. 各算法统计 ────
    sep("2. 各算法配置数量与占比")

    log(f"  {'算法类型':<30} {'配置记录数':>15} {'占比':>8}")
    log(f"  {'-'*55}")
    for algo, cnt in sorted_algos:
        log(f"  {algo:<30} {cnt:>15,} {fmt_pct(cnt, total_records):>8}")
    log(f"  {'-'*55}")
    log(f"  {'合计':<30} {total_records:>15,} {'100.00%':>8}")

    # ──── 2. 任务类型统计 ────
    sep("2. 分类 / 回归任务数量与占比")

    log(f"  {'任务类型':<20} {'配置记录数':>15} {'占比':>8}")
    log(f"  {'-'*45}")
    for task_label, cnt in sorted_tasks:
        log(f"  {task_label:<20} {cnt:>15,} {fmt_pct(cnt, total_records):>8}")
    log(f"  {'-'*45}")
    log(f"  {'合计':<20} {total_records:>15,} {'100.00%':>8}")

    # ──── 3. 交叉分析：来源 × 任务类型 ────
    sep("3. 交叉分析：各来源的分类 / 回归情况")

    # 获取所有任务类型
    all_task_labels = sorted(set(t for (_, t) in cross_task.keys()))
    header = f"  {'来源':<20}"
    for t in all_task_labels:
        header += f" {t:>15}"
    header += f" {'合计':>15}"
    log(header)
    log(f"  {'-' * (20 + 15 * (len(all_task_labels) + 1))}")
    for src, stats in sorted_sources:
        row = f"  {src:<20}"
        for t in sorted(all_task_labels):
            row += f" {cross_task.get((src, t), 0):>15,}"
        row += f" {stats['records']:>15,}"
        log(row)

    # ──── 3. 交叉分析：各来源 × 全部算法（完整输出，不截断） ────
    sep("3. 交叉分析：各来源的全部算法分布")

    for src, stats in sorted_sources:
        src_algo_counts = [
            (algo, cnt)
            for (s, algo), cnt in cross_algo.items()
            if s == src
        ]
        src_algo_counts.sort(key=lambda x: -x[1])
        src_recs = stats["records"]

        log(f"  ── {src}（共 {src_recs:,} 条记录, {len(src_algo_counts)} 种算法） ──")
        log(f"  {'算法类型':<30} {'配置记录数':>15} {'占比(来源内)':>15}")
        for algo, cnt in src_algo_counts:
            log(f"  {algo:<30} {cnt:>15,} {fmt_pct(cnt, src_recs):>15}")
        log("")

    excel_path = os.path.join(DATA_DIR, "Storage", "Knowledge_Base_Statistics.xlsx")
    export_dataset_algorithm_counts(dataset_algorithm_counts, excel_path)
    log(f"Excel 已输出到: {excel_path}")
    log(f"Excel 数据集数（跨来源按名称去重）: {len(dataset_algorithm_counts)}")
    log(f"Excel 记录总数: {processed:,}; 无法解析的 JSON 记录数: {skipped:,}")

    # ──── 汇总完成 ────
    sep("统计完成")
    log(f"总耗时: {total_time:.1f}s ({total_time/60:.1f} 分钟)", console=True)
    log(f"共处理: {processed:,} 条记录", console=True)
    log(f"数据集来源: {len(source_stats)} 个", console=True)
    log(f"算法类型（规范化后）: {len(algo_stats)} 种", console=True)
    log(f"日志已输出到: {LOG_FILE}", console=True)


if __name__ == "__main__":
    main()
