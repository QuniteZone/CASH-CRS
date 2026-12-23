"""
批量运行多个方法，默认使用 Config/experiments/main_7methods_30ds_b100_qwen4.yaml。

各方法参数从实验级 YAML 的 methods 块读取；本脚本只负责按顺序调用统一 CLI，
并汇总成功/失败结果。常用命令::

    cd Methods
    python _shared/tools/run_all_baselines.py
    python _shared/tools/run_all_baselines.py --dataset wine
    python _shared/tools/run_all_baselines.py --methods RS,BO --max-iterations 20
    python _shared/tools/run_all_baselines.py --dry-run      # 只打印各方法有效配置
    python _shared/tools/run_all_baselines.py --config Config/experiments/main_7methods_30ds_b100_qwen4.yaml
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Mapping

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SHARED_DIR = os.path.dirname(_SCRIPT_DIR)
sys.path.insert(0, _SHARED_DIR)

from baselines.core.config import (  # noqa: E402
    canonical_method_name,
    load_config_file,
    project_root,
    run_method_cli,
)
from baselines.core.utils import get_logger  # noqa: E402

log = get_logger()

DEFAULT_PLAN_PATH = (project_root() / "Config" / "experiments" /
                     "main_7methods_30ds_b100_qwen4.yaml")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="按实验级 YAML 批量运行多个方法",
    )
    parser.add_argument("--config", default=None,
                        help="实验配置文件；默认 Config/experiments/main_7methods_30ds_b100_qwen4.yaml")
    parser.add_argument("--methods", default=None,
                        help="逗号分隔的方法名，覆盖计划中的 methods")
    parser.add_argument("--dataset", default=None,
                        help="统一数据集，覆盖计划中的 dataset")
    parser.add_argument("--dataset-catalog", default=None,
                        help="统一数据集目录；默认 Config/datasets.yaml")
    parser.add_argument("--max-iterations", type=int, default=None,
                        help="统一迭代预算，覆盖计划中的 max_iterations")
    parser.add_argument("--seed", type=int, default=None,
                        help="统一随机种子")
    parser.add_argument("--profile", default=None,
                        help="KRG-CASH：检索配置档名称")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="对所有方法生效的临时覆盖，可重复")
    parser.add_argument("--stop-on-error", dest="stop_on_error",
                        action="store_true", default=None,
                        help="任一方法失败后立即停止")
    parser.add_argument("--keep-going", dest="stop_on_error",
                        action="store_false",
                        help="任一方法失败后继续运行其余方法")
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印各方法合并后的有效配置，不执行实验")
    return parser


def _methods_from(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        rows = value.replace(";", ",").split(",")
    else:
        rows = list(value)
    return [str(row).strip() for row in rows if str(row).strip()]


def _build_method_argv(
    method: str,
    plan: Mapping[str, Any],
    args: argparse.Namespace,
) -> list[str]:
    argv: list[str] = []

    configs = plan.get("configs") or {}
    if isinstance(configs, Mapping) and configs.get(method):
        argv.extend(["--config", str(configs[method])])

    dataset = args.dataset if args.dataset is not None else plan.get("dataset")
    if dataset:
        argv.extend(["--dataset", str(dataset)])

    dataset_catalog = (
        args.dataset_catalog if args.dataset_catalog is not None
        else plan.get("dataset_catalog")
    )
    if dataset_catalog:
        argv.extend(["--dataset-catalog", str(dataset_catalog)])

    max_iterations = (
        args.max_iterations if args.max_iterations is not None
        else plan.get("max_iterations")
    )
    if max_iterations is not None:
        argv.extend(["--max-iterations", str(max_iterations)])

    seed = args.seed if args.seed is not None else plan.get("seed")
    if seed is not None:
        argv.extend(["--seed", str(seed)])

    if method == "KRG-CASH":
        profile = args.profile if args.profile is not None else plan.get("profile")
        if profile:
            argv.extend(["--profile", str(profile)])
    # 允许指定实验级配置作为子进程配置来源
    if plan.get("__config_path__"):
        argv.extend(["--config", str(plan["__config_path__"])])

    overrides = list(plan.get("overrides") or []) + list(args.set or [])
    per_method = (plan.get("method_overrides") or {}).get(method) or []
    overrides.extend(per_method)
    for assignment in overrides:
        argv.extend(["--set", str(assignment)])

    if args.dry_run:
        argv.append("--print-config")
    return argv


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    plan_path = args.config or DEFAULT_PLAN_PATH
    plan = load_config_file(plan_path)

    plan_methods = plan.get("methods")
    if isinstance(plan_methods, Mapping) and plan.get("default_methods"):
        plan_methods = plan.get("default_methods")
    methods = _methods_from(args.methods) or _methods_from(plan_methods)
    if not methods:
        raise ValueError(f"{plan_path} 未配置任何 methods")

    stop_on_error = (
        args.stop_on_error if args.stop_on_error is not None
        else bool(plan.get("stop_on_error", False))
    )

    log.info("=" * 60)
    log.info("Batch run plan: %s", plan_path)
    log.info("Methods: %s", ", ".join(methods))
    if args.dry_run:
        log.info("Dry run: only printing effective configs")
    log.info("=" * 60)

    succeeded: dict[str, str] = {}
    printed: list[str] = []
    failed: dict[str, str] = {}
    for index, raw_method in enumerate(methods, start=1):
        method = canonical_method_name(raw_method)
        method_argv = _build_method_argv(method, plan, args)
        log.info("[%d/%d] %s %s", index, len(methods), method,
                 " ".join(method_argv) or "(default config)")
        try:
            output = run_method_cli(method, method_argv)
        except Exception as exc:  # noqa: BLE001 - 批量运行需要汇总单个失败
            failed[method] = f"{type(exc).__name__}: {exc}"
            log.exception("%s failed: %s", method, exc)
            if stop_on_error:
                log.error("stop_on_error=true，终止后续方法")
                break
            continue
        if output:
            succeeded[method] = output
        else:
            printed.append(method)
        log.info("%s done -> %s", method, output or "(config printed)")

    log.info("=" * 60)
    if args.dry_run:
        log.info("Dry run finished: %d configs printed, %d failed",
                 len(printed), len(failed))
    else:
        log.info("Batch finished: %d succeeded, %d failed",
                 len(succeeded), len(failed))
    for method, output in succeeded.items():
        log.info("  OK   %s -> %s", method, output)
    for method, message in failed.items():
        log.info("  FAIL %s -> %s", method, message)
    log.info("=" * 60)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
