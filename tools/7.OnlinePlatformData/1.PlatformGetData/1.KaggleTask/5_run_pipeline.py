"""
5_run_pipeline.py — Kaggle CASH 数据管线编排器

将3个步骤串联为完整管线：
  步骤1: 2_fetch_kaggle.py   — 拉取竞赛列表 + Notebook提取
  步骤2: 3_evaluate_configs.py — 评估配置质量（含基线对比）
  步骤3: 4_convert_schema.py   — 仅保留超过基线的配置 → output/final_result/

用法：
  # 全量运行（推荐 nohup）
  nohup env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 BLAS_NUM_THREADS=1 \
    python 5_run_pipeline.py full > run_pipeline.log 2>&1 &

  # 测试模式（限制数量，快速验证）
  

  # 仅运行指定步骤
  python 5_run_pipeline.py step1 --fresh  # 重新抓取
  python 5_run_pipeline.py step2          # 仅评估
  python 5_run_pipeline.py step3          # 仅转换

  # 查看管线状态
  python 5_run_pipeline.py status

  # 清理状态（重新开始）
  python 5_run_pipeline.py clean
"""
import os, sys, time, json, subprocess, argparse

# 路径设置
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../../../"))

from paths import (
    ensure_dirs, meta_path, log_path, META_DIR, LOGS_DIR,
    CASH_DATA_DIR, crawler_state_path,
)

STATUS_FILE = meta_path("pipeline_status.json")

# ============================================================
# 状态管理
# ============================================================

def load_status():
    default = {
        "version": 2,
        "pipeline_status": "idle",
        "current_step": 0,
        "steps": {
            "1_fetch": {"status": "pending", "started": None, "finished": None, "error": None},
            "2_evaluate": {"status": "pending", "started": None, "finished": None, "error": None},
            "3_convert": {"status": "pending", "started": None, "finished": None, "error": None},
        },
        "stats": {},
        "last_updated": None,
    }
    if os.path.isfile(STATUS_FILE):
        try:
            with open(STATUS_FILE) as f: return json.load(f)
        except: pass
    return default


def save_status(status):
    status["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(STATUS_FILE, "w", encoding="utf-8") as f:
        json.dump(status, f, ensure_ascii=False, indent=2)


def update_step(status, step, key, value):
    if step in status["steps"]:
        status["steps"][step][key] = value
    save_status(status)


# ============================================================
# 环境设置
# ============================================================

CONDA_ENV_PYTHON = "/home/qinguozhong/acmis_qgz/python_env/CASH31006_2/bin/python"

def get_python():
    """返回正确的 Python 解释器（优先使用 conda 环境）"""
    if os.path.isfile(CONDA_ENV_PYTHON):
        return CONDA_ENV_PYTHON
    return sys.executable

def get_env():
    """返回推荐的环境变量设置"""
    env = os.environ.copy()
    env.setdefault("LD_PRELOAD", "/usr/lib/x86_64-linux-gnu/libgomp.so.1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("BLAS_NUM_THREADS", "1")
    return env


# ============================================================
# 步骤执行
# ============================================================

def run_step1_fetch(fresh=False, max_comps=0):
    """步骤1：拉取竞赛 + Notebook提取"""
    logger.info("=" * 60)
    logger.info("[步骤1] 2_fetch_kaggle.py — 拉取表格竞赛 + Notebook提取")
    logger.info("=" * 60)

    script = os.path.join(SCRIPT_DIR, "2_fetch_kaggle.py")
    cmd = [get_python(), script]
    if fresh:
        cmd.append("--fresh")

    # 若限制数量，临时修改环境变量
    env = get_env()
    if max_comps > 0:
        logger.info("测试模式: 最多 %d 个竞赛", max_comps)
        # 通过环境变量传递限制
        env["KAGGLE_TEST_MAX_COMPS"] = str(max_comps)

    logger.info("命令: %s", " ".join(cmd))
    logger.info("开始时间: %s", time.strftime("%Y-%m-%d %H:%M:%S"))

    result = subprocess.run(cmd, env=env, cwd=SCRIPT_DIR,
                            capture_output=True, text=True, timeout=72000)

    # 输出日志
    for line in result.stdout.split("\n"):
        if line.strip():
            logger.info("[fetch] %s", line)
    if result.returncode != 0:
        for line in result.stderr.split("\n"):
            if line.strip():
                logger.error("[fetch ERR] %s", line)
        logger.error("步骤1 失败，返回码: %d", result.returncode)
        return False

    logger.info("步骤1 完成，返回码: %d", result.returncode)
    return True


def run_step2_evaluate():
    """步骤2：评估配置"""
    logger.info("=" * 60)
    logger.info("[步骤2] 3_evaluate_configs.py — 评估配置质量")
    logger.info("=" * 60)

    script = os.path.join(SCRIPT_DIR, "3_evaluate_configs.py")
    cmd = [get_python(), script]
    env = get_env()

    logger.info("命令: %s", " ".join(cmd))

    result = subprocess.run(cmd, env=env, cwd=SCRIPT_DIR,
                            capture_output=True, text=True, timeout=72000)

    for line in result.stdout.split("\n"):
        if line.strip():
            logger.info("[evaluate] %s", line)
    if result.returncode != 0:
        for line in result.stderr.split("\n"):
            if line.strip():
                logger.error("[evaluate ERR] %s", line)
        logger.error("步骤2 失败，返回码: %d", result.returncode)
        return False

    logger.info("步骤2 完成，返回码: %d", result.returncode)
    return True


def run_step3_convert():
    """步骤3：转换到CASH格式"""
    logger.info("=" * 60)
    logger.info("[步骤3] 4_convert_schema.py — 转换到CASH格式")
    logger.info("=" * 60)

    script = os.path.join(SCRIPT_DIR, "4_convert_schema.py")
    cmd = [get_python(), script]
    env = get_env()

    logger.info("命令: %s", " ".join(cmd))

    result = subprocess.run(cmd, env=env, cwd=SCRIPT_DIR,
                            capture_output=True, text=True, timeout=3600)

    for line in result.stdout.split("\n"):
        if line.strip():
            logger.info("[convert] %s", line)
    if result.returncode != 0:
        for line in result.stderr.split("\n"):
            if line.strip():
                logger.error("[convert ERR] %s", line)
        logger.error("步骤3 失败，返回码: %d", result.returncode)
        return False

    logger.info("步骤3 完成，返回码: %d", result.returncode)
    return True


# ============================================================
# 管线编排
# ============================================================

def run_full_pipeline(fresh=False, max_comps=0):
    """全量运行管线"""
    ensure_dirs()
    status = load_status()
    status["pipeline_status"] = "running"
    save_status(status)

    overall_start = time.time()

    # ---- 步骤1 ----
    update_step(status, "1_fetch", "status", "running")
    update_step(status, "1_fetch", "started", time.strftime("%Y-%m-%d %H:%M:%S"))
    success = run_step1_fetch(fresh=fresh, max_comps=max_comps)
    if success:
        update_step(status, "1_fetch", "status", "completed")
    else:
        update_step(status, "1_fetch", "status", "failed")
        update_step(status, "1_fetch", "error", "see logs for details")
        status["pipeline_status"] = "failed"
        save_status(status)
        logger.error("管线在步骤1失败，终止")
        return False
    update_step(status, "1_fetch", "finished", time.strftime("%Y-%m-%d %H:%M:%S"))

    # ---- 步骤2 ----
    update_step(status, "2_evaluate", "status", "running")
    update_step(status, "2_evaluate", "started", time.strftime("%Y-%m-%d %H:%M:%S"))
    success = run_step2_evaluate()
    if success:
        update_step(status, "2_evaluate", "status", "completed")
    else:
        update_step(status, "2_evaluate", "status", "failed")
        update_step(status, "2_evaluate", "error", "see logs for details")
        status["pipeline_status"] = "failed"
        save_status(status)
        logger.error("管线在步骤2失败，终止")
        return False
    update_step(status, "2_evaluate", "finished", time.strftime("%Y-%m-%d %H:%M:%S"))

    # ---- 步骤3 ----
    update_step(status, "3_convert", "status", "running")
    update_step(status, "3_convert", "started", time.strftime("%Y-%m-%d %H:%M:%S"))
    success = run_step3_convert()
    if success:
        update_step(status, "3_convert", "status", "completed")
    else:
        update_step(status, "3_convert", "status", "failed")
        update_step(status, "3_convert", "error", "see logs for details")
        status["pipeline_status"] = "failed"
        save_status(status)
        logger.error("管线在步骤3失败")
        return False
    update_step(status, "3_convert", "finished", time.strftime("%Y-%m-%d %H:%M:%S"))

    # ---- 完成 ----
    elapsed = time.time() - overall_start
    status["pipeline_status"] = "completed"
    save_status(status)

    logger.info("=" * 60)
    logger.info("管线全量运行完成！")
    logger.info("总耗时: %.1f 秒 (%.1f 分钟)", elapsed, elapsed / 60)
    logger.info("状态文件: %s", STATUS_FILE)
    logger.info("结果: %s", CASH_DATA_DIR)
    logger.info("=" * 60)
    return True


def show_status():
    """显示管线状态"""
    status = load_status()
    print("=" * 60)
    print(f"Kaggle CASH 管线状态")
    print(f"状态: {status.get('pipeline_status', 'unknown')}")
    print(f"最后更新: {status.get('last_updated', 'N/A')}")
    print("=" * 60)
    for step_name, step_info in status.get("steps", {}).items():
        s = step_info.get("status", "?")
        icon = {"pending": "○", "running": "▶", "completed": "✓", "failed": "✗"}.get(s, "?")
        started = step_info.get("started") or ""
        finished = step_info.get("finished") or ""
        error = step_info.get("error") or ""
        print(f"  {icon} {step_name}: {s}")
        if started: print(f"      开始: {started}")
        if finished: print(f"      完成: {finished}")
        if error: print(f"      错误: {error}")
    print()
    stats = status.get("stats", {})
    if stats:
        print("统计:", json.dumps(stats, indent=2, ensure_ascii=False))
    print("=" * 60)

    # 文件检查
    from paths import final_result_path, eval_results_path, kaggle_processed_path
    checks = [
        ("竞赛列表", meta_path("competitions_list.json")),
        ("最终结果", final_result_path()),
        ("评估结果", eval_results_path()),
        ("优质配置", kaggle_processed_path()),
        ("Crawler状态", crawler_state_path()),
    ]
    print("\n文件检查:")
    for name, path in checks:
        exists = os.path.isfile(path)
        size = os.path.getsize(path) if exists else 0
        status_icon = "✓" if exists else "✗"
        print(f"  {status_icon} {name}: {path}")
        if exists:
            print(f"      大小: {size:,} bytes")


def clean():
    """清理所有管线状态和数据"""
    print("清理管线状态...")
    # 删除状态文件
    if os.path.isfile(STATUS_FILE):
        os.remove(STATUS_FILE)
        print(f"  删除: {STATUS_FILE}")
    # 删除 crawler 状态
    cs = crawler_state_path()
    if os.path.isfile(cs):
        os.remove(cs)
        print(f"  删除: {cs}")
    # 删除 meta 目录
    for f in os.listdir(META_DIR):
        fp = os.path.join(META_DIR, f)
        if os.path.isfile(fp):
            os.remove(fp)
            print(f"  删除: {fp}")
    # 删除日志
    for f in os.listdir(LOGS_DIR):
        fp = os.path.join(LOGS_DIR, f)
        if os.path.isfile(fp):
            os.remove(fp)
            print(f"  删除: {fp}")
    print("清理完成。下次运行将从零开始。")


# ============================================================
# 日志
# ============================================================
import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger("pipeline")

# 确保日志目录存在
ensure_dirs()
_file_handler = logging.FileHandler(log_path("pipeline.log"), encoding="utf-8", mode="w")
_file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S"))
logger.addHandler(_file_handler)


# ============================================================
# CLI 入口
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kaggle CASH 管线")
    parser.add_argument("mode", nargs="?", default="full",
                        choices=["full", "test", "step1", "step2", "step3", "status", "clean"],
                        help="运行模式: full(全量), test(测试), step1/2/3(单步), status(状态), clean(清理)")
    parser.add_argument("--max-comps", type=int, default=0, help="测试模式下的最大竞赛数")
    parser.add_argument("--max-eval", type=int, default=0, help="测试模式下的最大评估配置数")
    parser.add_argument("--fresh", action="store_true", help="从零重新开始（忽略crawler状态）")

    args = parser.parse_args()

    if args.mode == "status":
        show_status()
    elif args.mode == "clean":
        clean()
    elif args.mode == "step1":
        run_step1_fetch(fresh=args.fresh, max_comps=args.max_comps)
    elif args.mode == "step2":
        run_step2_evaluate()
    elif args.mode == "step3":
        run_step3_convert()
    elif args.mode == "test":
        # 测试模式：数量限制 + 快速验证
        max_comps = args.max_comps or 5
        logger.info("测试模式: max_comps=%d, max_eval=%s", max_comps, args.max_eval or "不限")
        run_full_pipeline(fresh=True, max_comps=max_comps)
    else:  # full
        run_full_pipeline(fresh=args.fresh, max_comps=args.max_comps)
