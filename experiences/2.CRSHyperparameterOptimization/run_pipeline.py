"""
run_pipeline.py — CRS 超参数优化完整流水线

依次运行：
  1. 1_select_test_datasets.py   — 测试集选取（分层采样）
  2. 2_crs_recommend.py          — CRS 推荐与配置收集
  3. 3_run_configs.py            — 统一环境实际运行（nohup 后台启动，等待完成）
  4. 4_score_weights.py          — 权重评分与最优选择
  5. 4.1compare_weights.py       — Top-1 vs Top-2 权重对比
  6. 5_analyze_results.py        — 结果分析与可视化

用法:
    python run_pipeline.py                              # 默认 config
    python run_pipeline.py --config config/xxx.yaml      # 指定配置
"""

import os
import sys
import time
import subprocess
import argparse


EXP_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHON = sys.executable

# Phase 3 专用的 nohup 环境变量
PHASE3_ENV = {
    "LD_PRELOAD": "/usr/lib/x86_64-linux-gnu/libgomp.so.1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "BLAS_NUM_THREADS": "1",
}

# ──────────────────────────────────────────────
# 阶段定义
# ──────────────────────────────────────────────
PHASES = [
    {
        "key": "1_select_test_datasets",
        "script": "1_select_test_datasets.py",
        "desc": "测试集选取（分层采样）",
        "check": lambda cfg: _check_phase1_done(cfg),
    },
    {
        "key": "2_crs_recommend",
        "script": "2_crs_recommend.py",
        "desc": "CRS 推荐与配置收集（留一法）",
        "check": lambda cfg: _check_phase2_done(cfg),
    },
    {
        "key": "3_run_configs",
        "script": "3_run_configs.py",
        "desc": "统一环境实际运行（nohup 后台）",
        "check": lambda cfg: _check_phase3_done(cfg),
    },
    {
        "key": "4_score_weights",
        "script": "4_score_weights.py",
        "desc": "权重评分与最优选择",
        "check": lambda cfg: _check_phase4_done(cfg),
    },
    {
        "key": "4.1compare_weights",
        "script": "4.1compare_weights.py",
        "desc": "Top-1 vs Top-2 权重对比",
        "check": lambda cfg: _check_phase41_done(cfg),
    },
    {
        "key": "5_analyze_results",
        "script": "5_analyze_results.py",
        "desc": "结果分析与可视化",
        "check": lambda cfg: _check_phase5_done(cfg),
    },
]


# ──────────────────────────────────────────────
# 完成检测
# ──────────────────────────────────────────────
def _load_config(config_path):
    """延迟加载 config（仅在需要检测时加载）。"""
    sys.path.insert(0, os.path.join(EXP_DIR, "../.."))
    from Utils.config_loader import load_config
    return load_config(config_path)


def _check_phase1_done(cfg):
    """检查 Phase 1 输出: test_sets.json 存在且 test_sets 列表非空。"""
    path = cfg["paths"]["test_sets"]
    if not os.path.exists(path):
        return False
    try:
        import json
        with open(path) as f:
            data = json.load(f)
        return len(data.get("test_sets", [])) > 0
    except Exception:
        return False


def _check_phase2_done(cfg):
    """检查 Phase 2 输出: phase2_dir 下有 recommendation.json 文件。"""
    phase2_dir = cfg["paths"]["phase2_dir"]
    if not os.path.isdir(phase2_dir):
        return False
    files = [f for f in os.listdir(phase2_dir) if f.endswith("_recommendation.json")]
    return len(files) > 0


def _check_phase3_done(cfg):
    """检查 Phase 3 输出: phase3_dir 下有 evaluation.json 文件。"""
    phase3_dir = cfg["paths"]["phase3_dir"]
    if not os.path.isdir(phase3_dir):
        return False
    files = [f for f in os.listdir(phase3_dir) if f.endswith("_evaluation.json")]
    return len(files) > 0


def _check_phase4_done(cfg):
    """检查 Phase 4 输出: phase4_dir 下有 scoring 结果。"""
    phase4_dir = cfg["paths"]["phase4_dir"]
    if not os.path.isdir(phase4_dir):
        return False
    files = [f for f in os.listdir(phase4_dir) if f.endswith("_scoring.json")]
    return len(files) > 0


def _check_phase41_done(cfg):
    """检查 Phase 4.1 输出: 比较结果文件。"""
    phase4_dir = cfg["paths"]["phase4_dir"]
    if not os.path.isdir(phase4_dir):
        return False
    # 查找 weight_comparison 相关输出
    pattern = os.path.join(phase4_dir, "*weight_comparison*")
    import glob
    return len(glob.glob(pattern)) > 0


def _check_phase5_done(cfg):
    """检查 Phase 5 输出: analysis_tables.json。"""
    phase4_dir = cfg["paths"]["phase4_dir"]
    tables_path = os.path.join(phase4_dir, "analysis_tables.json")
    return os.path.exists(tables_path)


# ──────────────────────────────────────────────
# 运行函数
# ──────────────────────────────────────────────
def _run_script(script_name, desc, config_path=None):
    """通过 subprocess 运行一个 Python 脚本。（前台阻塞）"""
    cmd = [PYTHON, script_name]
    if config_path:
        cmd.extend(["--config", config_path])

    print(f"\n{'=' * 70}")
    print(f"  [RUN] {desc}")
    print(f"  CMD:  {' '.join(cmd)}")
    print(f"{'=' * 70}\n")

    result = subprocess.run(cmd, cwd=EXP_DIR)
    if result.returncode != 0:
        print(f"\n[✗] {desc} 失败 (exit code={result.returncode})")
        return False
    print(f"\n[✓] {desc} 完成")
    return True


def _kill_process_group(proc):
    """终止进程组（含所有子进程），避免僵尸遗留。"""
    import signal as _sig
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, _sig.SIGTERM)
        # 给 5 秒优雅退出
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(pgid, _sig.SIGKILL)
            proc.wait(timeout=3)
    except ProcessLookupError:
        pass
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _run_phase3_background(config_path=None):
    """
    以 nohup 方式启动 3_run_configs.py（带专用环境变量），并等待完成。

    通过 subprocess.Popen 直接启动 nohup，避免 shell 的 & 让父进程
    误以为子进程已退出。stdout/stderr 重定向到 run_phase3.log。

    安全机制
    --------
    - 完成检测：当 phase3_dir 下的 evaluation.json 数量与预期推荐文件数量一致
      且超过 5 分钟无变化时，判定 Phase 3 实际已完成，自动终止进程。
    - 硬超时：超过 PHASE3_HARD_TIMEOUT_HOURS 小时后强制终止。
    """
    script = "3_run_configs.py"
    log_file = os.path.join(EXP_DIR, "run_phase3.log")
    desc = "统一环境实际运行（nohup 后台）"

    # 构建命令（不含 shell 重定向 &，用 Popen 的 stdout/stderr 参数代替）
    cmd = ["nohup", "env"]
    for k, v in PHASE3_ENV.items():
        cmd.append(f"{k}={v}")
    cmd.append(PYTHON)
    cmd.append(script)
    if config_path:
        cmd.extend(["--config", config_path])

    print(f"\n{'=' * 70}")
    print(f"  [RUN] {desc}")
    print(f"  CMD:  {' '.join(cmd)} > {log_file} 2>&1")
    print(f"  LOG:  {log_file}")
    print(f"{'=' * 70}\n")

    # 打开日志文件
    log_fh = open(log_file, "w")

    # 启动进程：preexec_fn=os.setsid 使 nohup 成为新 session leader，
    # 不受 pipeline 进程的 Ctrl+C 影响
    proc = subprocess.Popen(
        cmd,
        cwd=EXP_DIR,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )

    print(f"  PID: {proc.pid}")
    print(f"  等待进程完成...（日志实时输出如下）\n")

    # 加载配置以获取目录信息
    _cfg = _load_config(config_path)
    phase3_dir = _cfg.get("paths", {}).get("phase3_dir",
        os.path.join(EXP_DIR, "phase3_evaluations"))
    phase2_dir = _cfg.get("paths", {}).get("phase2_dir",
        os.path.join(EXP_DIR, "phase2_recommendations"))

    # 计算预期 evaluation 文件数（每个推荐文件对应一个 evaluation）
    expected_count = len([
        f for f in os.listdir(phase2_dir) if f.endswith("_recommendation.json")
    ]) if os.path.isdir(phase2_dir) else 0

    poll_interval = 30  # 30 秒
    last_tail = ""
    last_done_count = 0
    last_done_time = time.time()
    start_wall = time.time()
    PHASE3_HARD_TIMEOUT_HOURS = 6  # 硬超时：6 小时后无论如何都终止

    def _count_eval_done():
        """统计已完成 evaluation 文件数量。"""
        if not os.path.isdir(phase3_dir):
            return 0
        return len([
            f for f in os.listdir(phase3_dir) if f.endswith("_evaluation.json")
        ])

    while True:
        try:
            ret = proc.poll()
        except Exception:
            ret = None

        if ret is not None:
            log_fh.close()
            if ret == 0:
                print(f"\n[✓] {desc} 完成")
                return True
            else:
                # 非正常退出（可能是 os._exit(0) 的退出码）
                # 检查 evaluation 是否已经全部完成
                done_count = _count_eval_done()
                if expected_count > 0 and done_count >= expected_count:
                    print(f"\n[✓] {desc} 已完成全部 {done_count}/{expected_count} 个数据集"
                          f"（进程退出码={ret}）")
                    return True
                print(f"\n[✗] {desc} 失败 (exit code={ret})")
                return False

        # ── 安全检查 1：完成检测 ──
        # 当 evaluation.json 数量 >= 预期值且超过 5 分钟未增加时，
        # 说明数据已落盘，进程可能卡在 shutdown，直接终止
        done_count = _count_eval_done()
        if done_count > 0:
            if done_count != last_done_count:
                last_done_count = done_count
                last_done_time = time.time()
            elif expected_count > 0 and done_count >= expected_count:
                stalled = time.time() - last_done_time
                if stalled > 300:  # 5 分钟无变化
                    print(f"\n  [!] Phase 3 evaluations 全部完成"
                          f"（{done_count}/{expected_count}），"
                          f"但进程已卡住 {stalled:.0f}s，强制终止")
                    _kill_process_group(proc)
                    log_fh.close()
                    print(f"\n[✓] {desc} 已完成（强制终止卡死的 shutdown）")
                    return True

        # ── 安全检查 2：硬超时 ──
        elapsed_hours = (time.time() - start_wall) / 3600
        if elapsed_hours > PHASE3_HARD_TIMEOUT_HOURS:
            print(f"\n  [!] Phase 3 超过硬超时 {PHASE3_HARD_TIMEOUT_HOURS}h，强制终止")
            _kill_process_group(proc)
            log_fh.close()
            done = _count_eval_done()
            if done > 0:
                print(f"\n[✓] {desc} 已完成 {done} 个数据集（超时强制终止）")
                return True
            print(f"\n[✗] {desc} 超时且无任何已完成数据")
            return False

        # 打印日志尾部，方便查看进度
        try:
            with open(log_file) as f:
                content = f.read()
            tail = content[-500:].rstrip()
            if tail != last_tail:
                for line in tail.split("\n"):
                    print(f"  | {line}")
                last_tail = tail
        except Exception:
            pass

        time.sleep(poll_interval)


# ──────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="CRS 超参数优化实验流水线")
    parser.add_argument("--config", default=None,
                        help="YAML 配置文件路径（默认 Config/default.yaml）")
    parser.add_argument("--force", action="store_true",
                        help="强制重新运行所有阶段（忽略已完成检测）")
    args = parser.parse_args()

    # 加载配置（用于完成检测）
    config = _load_config(args.config)

    print("=" * 70)
    print(f"  {config['experiment']['name']}")
    print(f"  Version: {config['experiment']['version']}")
    print(f"  {config['experiment']['description']}")
    print("=" * 70)

    all_success = True
    for phase in PHASES:
        # 检测是否已完成
        if not args.force and phase["check"](config):
            print(f"\n[SKIP] {phase['desc']} 已完成，跳过。")
            continue

        # 特殊处理 Phase 3（nohup 后台启动）
        if phase["key"] == "3_run_configs":
            success = _run_phase3_background(config_path=args.config)
        else:
            success = _run_script(phase["script"], phase["desc"],
                                  config_path=args.config)

        if not success:
            all_success = False
            break

    # 汇总
    print("\n" + "=" * 70)
    if all_success:
        print("  流水线执行完成！")
    else:
        print("  流水线未完成，已完成的阶段将自动跳过。")
        print("  修复问题后重新运行即可。")
    print("=" * 70)

    return 0 if all_success else 1


if __name__ == "__main__":
    sys.exit(main())
