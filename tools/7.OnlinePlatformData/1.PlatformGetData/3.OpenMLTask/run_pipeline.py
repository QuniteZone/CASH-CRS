"""
run_pipeline.py — OpenML CASH 数据获取管线一键启动脚本

【功能】
按依赖顺序执行 a→b→c→d→e 五个脚本，每个脚本均以 nohup 方式启动，
输出重定向到独立日志文件。前一步失败则终止后续步骤。

【依赖关系】
a (discover) ─→ b (eval) ─┬→ c (download datasets)
                            └→ d (build CASH format) ─→ e (statistics)

【目录结构】
cash_openml_data/
├── openml_cash_records.json     ← ✅ 最终输出：CASH 数据（单指标优先）
├── SourceDatasets/              ← ✅ 最终输出：数据集 CSV
├── temp/                        ← 🔄 中间产物（可随时删除）
│   ├── pipeline_output/         ← 步骤间传递的中间文件
│   ├── runs_cache/              ← OpenML API 缓存
│   ├── setups_cache/            ← 超参数缓存
│   └── datasets/                ← 数据集缓存
└── logs/                        ← 📋 运行日志

【使用方式】
nohup python run_pipeline.py > run_pipeline_console.log 2>&1 &

nohup python run_pipeline.py --quick > run_pipeline_console.log 2>&1 &

【查看进度】
tail -f run_pipeline_console.log
tail -f cash_openml_data/logs/pipeline_step_*.log

【查询进程】
ps aux | grep run_pipeline | grep -v grep

【杀死进程】
kill -f run_pipeline.py || true

"""

import subprocess
import sys
import os
import time
import argparse
from datetime import datetime

# ===================================================================
# 路径配置
# ===================================================================
_THIS_DIR = os.path.abspath(os.path.dirname(__file__))
_OUTPUT_DIR = os.path.join(_THIS_DIR, "cash_openml_data")
PIPELINE_OUTPUT_DIR = os.path.join(_OUTPUT_DIR, "temp", "pipeline_output")
LOG_DIR = os.path.join(_OUTPUT_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

# 脚本列表：(文件名, 显示名称, 前置依赖文件列表, 超时分钟)
# 只有前置依赖全部存在时才会启动该脚本
SCRIPTS = [
    ("a_discover_openml.py", "数据发现", [], 120),
    ("b_fetch_evaluations.py", "评估获取",
     [os.path.join(PIPELINE_OUTPUT_DIR, "target_flows.json")], 720),
    ("c_download_datasets.py", "数据集下载",
     [os.path.join(PIPELINE_OUTPUT_DIR, "merged_evaluations.json")], 120),
    ("d_build_cash_format.py", "CASH 格式构建",
     [os.path.join(PIPELINE_OUTPUT_DIR, "merged_evaluations.json")], 30),
    ("e_view_statistics.py", "统计查看",
     [os.path.join(_OUTPUT_DIR, "openml_cash_records.json")], 10),
]


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str = ""):
    """带时间戳的控制台输出"""
    print(f"[{timestamp()}] {msg}", flush=True)


def check_dependencies(deps: list) -> list:
    """检查依赖文件是否存在，返回缺失文件列表"""
    missing = []
    for dep in deps:
        if not os.path.exists(dep):
            missing.append(dep)
    return missing


def run_script_nohup(script_name: str, display_name: str,
                     quick: bool = False, timeout_minutes: int = 120) -> bool:
    """以 nohup 方式运行脚本，等待完成

    Args:
        script_name: 脚本文件名
        display_name: 显示用名称
        quick: 是否快速模式
        timeout_minutes: 超时分钟数

    Returns:
        是否成功 (exit code == 0)
    """
    script_path = os.path.join(_THIS_DIR, script_name)
    step_log = os.path.join(LOG_DIR, f"pipeline_step_{script_name.replace('.py', '')}.log")

    if not os.path.exists(script_path):
        log(f"  [错误] 脚本不存在: {script_path}")
        return False

    # 使用 python3.10（openml 包仅在此版本可用）
    _python = "python3.10" if os.path.exists("/usr/bin/python3.10") else sys.executable
    cmd = [_python, script_path]
    if quick:
        cmd.append("--quick")

    log(f"  启动: {display_name}")
    log(f"  命令: {' '.join(cmd)}")
    log(f"  日志: {step_log}")
    log(f"  超时: {timeout_minutes} 分钟")

    start = time.time()
    with open(step_log, 'w', encoding='utf-8') as f:
        f.write(f"[{timestamp()}] 启动: {' '.join(cmd)}\n")
        f.write(f"[{timestamp()}] 超时: {timeout_minutes} 分钟\n")
        f.flush()

        process = subprocess.Popen(
            cmd,
            stdout=f,
            stderr=subprocess.STDOUT,
            encoding='utf-8',
        )

        # 轮询等待，显示进度
        while True:
            try:
                process.wait(timeout=30)
                break  # 进程结束
            except subprocess.TimeoutExpired:
                elapsed = int(time.time() - start)
                if elapsed > timeout_minutes * 60:
                    log(f"  [超时] {display_name} 运行超过 {timeout_minutes} 分钟，终止")
                    process.kill()
                    f.write(f"[{timestamp()}] [超时] 运行超过 {timeout_minutes} 分钟，已终止\n")
                    return False
                # 每 2 分钟输出一次进度
                if elapsed % 120 < 30:
                    log(f"  [运行中] {display_name} ({elapsed // 60} 分 {elapsed % 60} 秒)")

    elapsed = int(time.time() - start)
    success = process.returncode == 0

    if success:
        log(f"  [完成] {display_name} ({elapsed // 60} 分 {elapsed % 60} 秒, exit=0)")
    else:
        log(f"  [失败] {display_name} ({elapsed // 60} 分 {elapsed % 60} 秒, exit={process.returncode})")
        # 输出日志尾部便于排查
        try:
            with open(step_log, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            tail = ''.join(lines[-20:])
            log(f"  [日志尾部]\n{tail}")
        except Exception:
            pass

    return success


# ===================================================================
# Main
# ===================================================================
def main():
    parser = argparse.ArgumentParser(
        description="OpenML CASH 数据获取管线 — 一键启动"
    )
    parser.add_argument('--quick', action='store_true',
                        help='快速测试模式：所有脚本都传 --quick')
    parser.add_argument('--skip-completed', action='store_true',
                        help='跳过已有输出文件的步骤（断点续跑）')
    parser.add_argument('--from', dest='from_step', type=int, default=0,
                        help='从第几步开始 (0-based, 默认 0)')
    args = parser.parse_args()

    log("=" * 70)
    log("OpenML CASH 数据获取管线 — run_pipeline.py")
    if args.quick:
        log("  *** 快速测试模式 ***")
    log(f"开始时间: {timestamp()}")
    log(f"工作目录: {_THIS_DIR}")
    log(f"日志目录: {LOG_DIR}")
    log("=" * 70)
    log()

    n_total = len(SCRIPTS)
    n_success = 0
    n_skipped = 0

    for idx, (script_name, display_name, deps, timeout) in enumerate(SCRIPTS):
        if idx < args.from_step:
            log(f"[{idx + 1}/{n_total}] {display_name} — 跳过 (--from={args.from_step})")
            n_skipped += 1
            continue

        log(f"[{idx + 1}/{n_total}] {display_name} ({script_name})")

        # 检查前置依赖
        missing = check_dependencies(deps)
        if missing:
            log(f"  [跳过] 依赖文件缺失:")
            for m in missing:
                log(f"    - {m}")
            log(f"  [提示] 前一步可能未成功运行")
            # 如果启用了 --skip-completed，跳过但不失败
            if args.skip_completed:
                log(f"  [跳过] --skip-completed 模式")
                n_skipped += 1
                continue
            else:
                log(f"  [终止] 管线中断")
                break

        # 执行
        ok = run_script_nohup(script_name, display_name,
                              quick=args.quick, timeout_minutes=timeout)
        if ok:
            n_success += 1
        else:
            log(f"[终止] {display_name} 失败，管线中断")
            break

        log()  # 空行分隔

    # 汇总
    log("=" * 70)
    log("管线执行汇总")
    log("=" * 70)
    log(f"  总步骤:  {n_total}")
    log(f"  成功:    {n_success}")
    log(f"  跳过:    {n_skipped}")
    log(f"  结束时间: {timestamp()}")

    if n_success == n_total:
        log(f"  [全部完成] 管线执行成功！")
        log(f"  CASH 数据文件: {os.path.join(_OUTPUT_DIR, 'openml_cash_records.json')}")
        log(f"  统计报告: {os.path.join(PIPELINE_OUTPUT_DIR, 'stats_report.json')}")
        return 0
    else:
        log(f"  [未完成] 管线未完整执行 (成功 {n_success}/{n_total})")
        return 1


if __name__ == '__main__':
    sys.exit(main())
