"""
分析 phase3_evaluations 结果 + 基线 RS/BO/AMG 结果，输出对比表格
"""
import sys
import os
import json

# 路径注入
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "../.."))
sys.path.insert(0, _PROJECT_ROOT)

from Utils.config_loader import load_config

# ANSI 加粗
BOLD = "\033[1m"
RESET = "\033[0m"

def fmt_score(val, width=12, bold=False):
    """格式化分数，可选加粗。加粗时 ANSI 码不计入显示宽度。"""
    if val is None:
        s = "N/A"
    else:
        s = f"{val:.6f}"
    padded = f"{s:<{width}}"
    if bold:
        return f"{BOLD}{padded}{RESET}"
    return padded


# ── 加载配置 ──
config = load_config()
paths = config["paths"]

phase3_dir = paths["phase3_dir"]  # 已经由 config_loader 拼成绝对路径
baseline_outputs_dir = os.path.join(_SCRIPT_DIR, "outputs")

def truncate_name(name, max_len=22):
    """将数据集名缩减到 max_len 字符，中间用 .. 替代。"""
    if len(name) <= max_len:
        return name
    half = (max_len - 2) // 2
    return f"{name[:half]}..{name[-half:]}"


# 5 个基线 config_id 前缀
BASELINE_PREFIXES = [
    "BASELINE_RandomForest",
    "BASELINE_XGBoost",
    "BASELINE_SVM",
    "BASELINE_LogisticRegression",
    "BASELINE_MLP",
]


def get_baseline_scores(output_path):
    """从 baseline outputs JSON 中提取 RS_best, BO_best, AMG_best 的 avg_score。"""
    if not os.path.exists(output_path):
        return None, None, None
    with open(output_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    results = data.get("evaluation", {}).get("results", {})
    rs = results.get("RS_best", {}).get("avg_score")
    bo = results.get("BO_best", {}).get("avg_score")
    amg = results.get("AMG_best", {}).get("avg_score")
    return rs, bo, amg


# ── 扫描 phase3 目录 ──
phase3_files = sorted([
    f for f in os.listdir(phase3_dir)
    if f.endswith("_evaluation.json")
])

print(f"phase3_evaluations 数据集总数: {len(phase3_files)}")

# 收集所有行数据
rows = []
all_top1 = []
all_top3 = []
all_top5 = []
all_rs = []
all_bo = []
all_amg = []

for fname in phase3_files:
    fpath = os.path.join(phase3_dir, fname)
    with open(fpath, "r", encoding="utf-8") as f:
        data = json.load(f)

    dataset_id = data.get("dataset_id", fname.replace("_evaluation.json", ""))
    task_type = data.get("task_type", "?")
    results = data.get("evaluation", {}).get("results", {})

    # 排除 5 个基线
    non_baseline = []
    for cid, r in results.items():
        if any(cid.startswith(prefix) for prefix in BASELINE_PREFIXES):
            continue
        if r.get("status") != "completed" or "avg_score" not in r:
            continue
        non_baseline.append((cid, r["avg_score"], r.get("algorithm", "")))

    # 按 avg_score 降序
    non_baseline.sort(key=lambda x: x[1], reverse=True)

    scores = [x[1] for x in non_baseline]
    top1 = scores[0] if len(scores) >= 1 else None
    top3_avg = sum(scores[:3]) / 3 if len(scores) >= 3 else (sum(scores) / len(scores) if scores else None)
    top5_avg = sum(scores[:5]) / 5 if len(scores) >= 5 else (sum(scores) / len(scores) if scores else None)
    top1_algo = non_baseline[0][2] if non_baseline else ""

    # 基线 outputs 对应文件
    baseline_fname = fname
    baseline_fpath = os.path.join(baseline_outputs_dir, baseline_fname)
    rs, bo, amg = get_baseline_scores(baseline_fpath)

    has_all_baselines = (rs is not None and bo is not None and amg is not None)
    rows.append((dataset_id, task_type, top1, top1_algo, top3_avg, top5_avg, rs, bo, amg, has_all_baselines))

    if top1 is not None:
        all_top1.append(top1)
    if top3_avg is not None:
        all_top3.append(top3_avg)
    if top5_avg is not None:
        all_top5.append(top5_avg)
    if rs is not None:
        all_rs.append(rs)
    if bo is not None:
        all_bo.append(bo)
    if amg is not None:
        all_amg.append(amg)

# ── 排序：有三个基线得分的排前面 ──
rows.sort(key=lambda r: (not r[9], r[0]))  # has_all_baselines=True 排前，内部按数据集名排序

# ── 打印表格 ──
NAME_W = 22
header = f"{'dataset':<{NAME_W}} {'type':<15} {'top1_algo':<28} {'top1_score':<12} {'top3_avg':<12} {'top5_avg':<12} {'RS_best':<12} {'BO_best':<12} {'AMG_best':<12}"
sep = "─" * len(header)

print(f"\n{'=' * len(header)}")
print("  CRS (Phase3) 非基线 Top-1/3/5   vs   RS / BO / AMG 基线得分")
print(f"  行数: {len(rows)}  |  注: 基线列为空 = 该数据集尚未跑完基线")
print(f"{'=' * len(header)}")
print()
print(header)
print(sep)

for row in rows:
    ds, ttype, t1, t1_algo, t3, t5, rs, bo, amg, has_all = row
    ds_short = truncate_name(ds, NAME_W)

    # 三个基线中的最优值
    baseline_vals = [v for v in (rs, bo, amg) if v is not None]
    best_baseline = max(baseline_vals) if baseline_vals else None

    t1_bold = best_baseline is not None and t1 is not None and t1 >= best_baseline
    t3_bold = best_baseline is not None and t3 is not None and t3 >= best_baseline
    t5_bold = best_baseline is not None and t5 is not None and t5 >= best_baseline

    # 基线加粗：若基线分数 >= top1，则该基线加粗
    rs_bold = rs is not None and t1 is not None and rs >= t1
    bo_bold = bo is not None and t1 is not None and bo >= t1
    amg_bold = amg is not None and t1 is not None and amg >= t1

    t1_str = fmt_score(t1, 12, t1_bold)
    t3_str = fmt_score(t3, 12, t3_bold)
    t5_str = fmt_score(t5, 12, t5_bold)
    rs_str = fmt_score(rs, 12, rs_bold)
    bo_str = fmt_score(bo, 12, bo_bold)
    amg_str = fmt_score(amg, 12, amg_bold)
    print(f"{ds_short:<{NAME_W}} {ttype:<15} {t1_algo:<28} {t1_str} {t3_str} {t5_str} {rs_str} {bo_str} {amg_str}")

print(sep)

# ── 汇总行 ──
avg_top1 = sum(all_top1) / len(all_top1) if all_top1 else 0
avg_top3 = sum(all_top3) / len(all_top3) if all_top3 else 0
avg_top5 = sum(all_top5) / len(all_top5) if all_top5 else 0
avg_rs = sum(all_rs) / len(all_rs) if all_rs else 0
avg_bo = sum(all_bo) / len(all_bo) if all_bo else 0
avg_amg = sum(all_amg) / len(all_amg) if all_amg else 0

avg_best_baseline = max(avg_rs, avg_bo, avg_amg)
t1b = avg_top1 >= avg_best_baseline
t3b = avg_top3 >= avg_best_baseline
t5b = avg_top5 >= avg_best_baseline
t1_avg = fmt_score(avg_top1, 12, t1b)
t3_avg = fmt_score(avg_top3, 12, t3b)
t5_avg = fmt_score(avg_top5, 12, t5b)
rs_avg = fmt_score(avg_rs, 12, avg_rs >= avg_top1)
bo_avg = fmt_score(avg_bo, 12, avg_bo >= avg_top1)
amg_avg = fmt_score(avg_amg, 12, avg_amg >= avg_top1)
total_line = f"{'=== 平均 (AVERAGE) ===':<{NAME_W}} {'':<15} {'':<28} {t1_avg} {t3_avg} {t5_avg} {rs_avg} {bo_avg} {amg_avg}"
print(total_line)
with_baselines = sum(1 for r in rows if r[9])
without_baselines = len(rows) - with_baselines
print(f"\n  统计: 有基线数据集: {with_baselines}, 无基线数据集: {without_baselines}")
print(f"  {len(all_rs)}/{len(rows)} 个数据集有 RS 基线, {len(all_bo)}/{len(rows)} 有 BO 基线, {len(all_amg)}/{len(rows)} 有 AMG 基线")
