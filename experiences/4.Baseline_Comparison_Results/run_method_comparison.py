#!/usr/bin/env python
"""一键启动多方法基线对比（RS / BO / HB / AC / AMG / LLM-CASH / CASH-CRS）。

公平性由“统一 runner + 统一数据划分 + 显式预算”保证：

- 每个方法、数据集、种子都是独立子进程，互不共享模型缓存或全局随机状态；
- 局部搜索方法与 CASH-CRS 默认 50 trial；LLM 方法默认 25 trial；
- AC 只支持分类，回归数据集会被跳过并记录原因；
- AC 强制 ``allow_target_overlap=false``，禁止运行资产与评估集重叠；
- LLM 方法默认不运行，必须显式 ``--include-llm --confirm-llm-cost``；
- 线程数固定为 1，避免不同方法的 CPU 竞争导致耗时不可比。

常用命令::

    cd <项目根目录>

    # 查看方法与默认预算
    python experiences/4.Baseline_Comparison_Results/run_method_comparison.py --list-methods

    # 先看命令
    python experiences/4.Baseline_Comparison_Results/run_method_comparison.py --dry-run

    # pilot：RS/BO/AC/CASH-CRS × 6 数据集 × 1 种子
    python experiences/4.Baseline_Comparison_Results/run_method_comparison.py

    # 加入 LLM 方法（会产生 API 费用）
    python experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
        --include-llm --confirm-llm-cost

    # 全量 35 个数据集
    python experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
        --preset all --workers 2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from common import (
    DEFAULT_CATALOG_PATH,
    DEFAULT_RESULTS_DIR,
    DEFAULT_RUNS_DIR,
    EXPERIENCE_ROOT,
    METHOD_REGISTRY,
    PROJECT_ROOT,
    RunSpec,
    canonical_method_name,
    ensure_preflight,
    execute_runs,
    format_seconds,
    load_catalog,
    load_config_file,
    parse_csv_list,
    preflight,
    print_preflight,
    safe_component,
    select_datasets,
    summarize_statuses,
    timestamp_slug,
    write_json,
)

DEFAULT_PLAN_PATH = EXPERIENCE_ROOT / "configs" / "comparison_plan.yaml"
LLM_DEFAULT_BUDGET = 25
CASH_CRS_DEFAULT_BUDGET = 25
LOCAL_DEFAULT_BUDGET = 50


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="一键运行多方法基线对比（每个 run 独立子进程）",
    )
    parser.add_argument("--plan", default=str(DEFAULT_PLAN_PATH),
                        help="对比计划 YAML；默认 configs/comparison_plan.yaml")
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG_PATH),
                        help="数据集目录；默认 Config/datasets_benchmark.yaml")
    parser.add_argument("--preset", choices=["pilot", "all", "custom"], default=None,
                        help="数据集预设；custom 需配合 --datasets")
    parser.add_argument("--datasets", default=None,
                        help="逗号分隔的数据集名称，覆盖 plan 中的预设")
    parser.add_argument("--methods", default=None,
                        help="逗号分隔的方法名，覆盖 plan.default_methods")
    parser.add_argument("--include-llm", action="store_true",
                        help="加入 AMG / LLM-CASH（会产生 API 费用）")
    parser.add_argument("--confirm-llm-cost", action="store_true",
                        help="确认已知晓 LLM 调用费用与配额消耗")
    parser.add_argument("--seeds", default=None,
                        help="逗号分隔的随机种子；默认取 plan.seeds")
    parser.add_argument("--experiment", default=None,
                        help="实验名；默认取 plan.experiment")
    parser.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR),
                        help="运行目录；默认 experiences/4.Baseline_Comparison_Results/runs")
    parser.add_argument("--results-dir", default=None,
                        help="该实验的审计与汇总目录；默认 results/<experiment>")
    parser.add_argument("--workers", type=int, default=1,
                        help="局部方法的并发子进程数")
    parser.add_argument("--llm-workers", type=int, default=1,
                        help="LLM 方法的并发子进程数；默认串行，避免触发限流")
    parser.add_argument("--timeout", type=int, default=None,
                        help="统一覆盖单次运行超时秒数")
    parser.add_argument("--force", action="store_true",
                        help="即使已有成功结果也新建 attempt 重跑")
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印将执行的命令，不创建目录")
    parser.add_argument("--check-kb", action="store_true",
                        help="额外检查目标数据集是否与知识库同名/同系列（加载 kb_index.pkl）")
    parser.add_argument("--audit-source", action="store_true",
                        help="额外比较 DATA/SourceDatasets 同名文件的内容哈希")
    parser.add_argument("--list-methods", action="store_true",
                        help="列出计划中的方法、预算与默认选择，然后退出")
    return parser


def _plan_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _resolve_seeds(plan: Mapping[str, Any], args: argparse.Namespace) -> List[int]:
    raw = args.seeds if args.seeds is not None else plan.get("seeds", [42])
    if raw is None:
        raw = [42]
    if isinstance(raw, (int, str)):
        items = parse_csv_list(str(raw))
    else:
        items = [str(value) for value in raw]
    seeds: List[int] = []
    for item in items:
        try:
            seed = int(item)
        except ValueError as exc:
            raise ValueError(f"无效随机种子: {item!r}") from exc
        if seed not in seeds:
            seeds.append(seed)
    if not seeds:
        raise ValueError("至少需要一个随机种子")
    return seeds


def _canonical_plan(
    plan: Mapping[str, Any],
) -> tuple[Dict[str, Dict[str, Any]], List[str], List[str]]:
    """规范化 plan 中的方法表。

    返回 ``(methods, default_methods, llm_methods)``，全部使用 canonical 名。
    """
    methods: Dict[str, Dict[str, Any]] = {}
    for raw_name, raw_config in (plan.get("methods") or {}).items():
        name = canonical_method_name(raw_name)
        if name not in METHOD_REGISTRY:
            raise ValueError(f"plan 中有未知方法 {raw_name!r}")
        if name in methods:
            raise ValueError(f"plan 中方法重复: {raw_name!r}")
        methods[name] = dict(raw_config or {})

    def _canonical_list(values: Any, label: str) -> List[str]:
        result = []
        for raw in values or []:
            name = canonical_method_name(raw)
            if name not in methods:
                raise ValueError(f"plan.{label} 中的 {raw!r} 不在 methods 中")
            if name not in result:
                result.append(name)
        return result

    default_methods = _canonical_list(plan.get("default_methods"), "default_methods")
    llm_methods = _canonical_list(plan.get("llm_methods"), "llm_methods")
    if not default_methods:
        default_methods = [name for name in methods if name not in llm_methods]
    return methods, default_methods, llm_methods


def _select_methods(
    methods: Mapping[str, Mapping[str, Any]],
    default_methods: Sequence[str],
    llm_methods: Sequence[str],
    args: argparse.Namespace,
) -> List[str]:
    llm_set = set(llm_methods)
    if args.methods:
        selected = [canonical_method_name(item) for item in parse_csv_list(args.methods)]
        missing = [name for name in selected if name not in methods]
        if missing:
            raise KeyError(f"plan 中没有这些方法: {missing}；可用: {list(methods)}")
    else:
        selected = list(default_methods)
        if args.include_llm:
            selected.extend(name for name in llm_methods if name not in selected)

    selected = list(dict.fromkeys(selected))
    selected_llm = [name for name in selected if name in llm_set]

    if selected_llm and not args.include_llm:
        raise RuntimeError(
            f"{[METHOD_REGISTRY[name]['display'] for name in selected_llm]} 属于 LLM 方法；"
            "请显式加 --include-llm 以确认会产生 API 调用"
        )
    if selected_llm and not args.confirm_llm_cost:
        raise RuntimeError(
            "已选择 LLM 方法，但未加 --confirm-llm-cost。\n"
            "LLM 方法每个 trial 至少一次 API 调用，请先确认费用与配额；"
            "确认后重新运行并加上 --confirm-llm-cost。"
        )
    return selected


def _method_budget(name: str, config: Mapping[str, Any], llm_set: set[str]) -> int:
    if config.get("max_iterations") is not None:
        return int(config["max_iterations"])
    if name in llm_set:
        return LLM_DEFAULT_BUDGET
    if name == "CASH-CRS":
        return CASH_CRS_DEFAULT_BUDGET
    return LOCAL_DEFAULT_BUDGET


def _method_timeout(
    name: str,
    config: Mapping[str, Any],
    args: argparse.Namespace,
) -> int:
    if args.timeout is not None:
        return int(args.timeout)
    return int(config.get("timeout_seconds", 7200))


def _ac_overrides(config: Mapping[str, Any]) -> List[str]:
    """AC 必须禁止资产与评估集重叠；发现任何一次显式开启都直接拒绝。

    这里扫描**全部**匹配项而不是遇到第一个就返回：如果 plan 里既有 true
    又有 false，最终以最后一次赋值为准的行为太隐晦，容易在合并配置时
    悄悄破坏公平性。统一删除已有赋值，并在末尾追加一次 false。
    """
    overrides = [str(item) for item in config.get("overrides") or []]
    prefix = "method_options.allow_target_overlap="
    matched = False
    for item in overrides:
        compact = item.replace(" ", "")
        if not compact.startswith(prefix):
            continue
        matched = True
        value = compact.split("=", 1)[1].strip().lower()
        if value in {"true", "1", "yes"}:
            raise ValueError(
                "AC 的 method_options.allow_target_overlap=true 会破坏公平对比，"
                "请在 plan 中改为 false"
            )
        if value not in {"false", "0", "no"}:
            raise ValueError(
                f"AC 的 method_options.allow_target_overlap 取值无效: {item!r}；"
                "只允许 true/false"
            )

    if matched:
        # 去掉所有重复赋值，保证最终只剩一个明确的 false。
        overrides = [
            item for item in overrides
            if not item.replace(" ", "").startswith(prefix)
        ]
    return overrides + [prefix + "false"]


def _validate_cash_crs_profile(config: Mapping[str, Any]) -> str:
    profile = str(config.get("profile") or "default")
    path = PROJECT_ROOT / "Config" / "cash_crs" / "profiles" / f"{profile}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"CASH-CRS profile 不存在: {path}")
    return profile


def _merge_preflight_reports(reports: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """合并按方法分别预检的报告，保持顺序并去重。"""
    merged: Dict[str, Any] = {
        "datasets": {}, "llm": {}, "kb_overlap": None,
        "source_overlap": None, "errors": [], "warnings": [],
    }
    seen_warnings = set()
    seen_errors = set()
    for report in reports:
        merged["datasets"].update(report.get("datasets") or {})
        merged["llm"].update(report.get("llm") or {})
        if merged["kb_overlap"] is None and report.get("kb_overlap"):
            merged["kb_overlap"] = report["kb_overlap"]
        if merged["source_overlap"] is None and report.get("source_overlap"):
            merged["source_overlap"] = report["source_overlap"]
        for message in report.get("warnings") or []:
            if message not in seen_warnings:
                seen_warnings.add(message)
                merged["warnings"].append(message)
        for message in report.get("errors") or []:
            if message not in seen_errors:
                seen_errors.add(message)
                merged["errors"].append(message)
    return merged


def _build_specs(
    *,
    experiment: str,
    methods: Sequence[str],
    method_configs: Mapping[str, Mapping[str, Any]],
    llm_methods: Sequence[str],
    catalog: Mapping[str, Mapping[str, Any]],
    datasets: Sequence[str],
    seeds: Sequence[int],
    args: argparse.Namespace,
) -> tuple[List[RunSpec], List[Dict[str, str]]]:
    """生成运行规格，并记录因任务类型不兼容而跳过的方法-数据集组合。"""
    llm_set = set(llm_methods)
    specs: List[RunSpec] = []
    skipped: List[Dict[str, str]] = []

    for name in methods:
        config = dict(method_configs[name])
        supported = METHOD_REGISTRY[name]["task_types"]
        budget = _method_budget(name, config, llm_set)
        timeout = _method_timeout(name, config, args)
        # 所有检索系方法（CASH-CRS / KT / KTG / QG / KAMG / V8 / V9）都需要
        # 把 profile 传给子进程；不能只给 CASH-CRS 传，否则 plan 里的
        # `profile: cash_crs_kamg_v9` 会被 build_argv 的默认 "default" 覆盖。
        profile_value = (
            config.get("profile")
            or (config.get("method_options") or {}).get("profile")
        )
        profile = (
            _validate_cash_crs_profile({"profile": profile_value})
            if profile_value else None
        )

        overrides = [str(item) for item in config.get("overrides") or []]
        if name == "AC":
            overrides = _ac_overrides(config)

        applicable = []
        for dataset in datasets:
            task_type = str(catalog[dataset].get("task_type") or "auto").lower()
            if task_type not in supported:
                skipped.append({
                    "method": METHOD_REGISTRY[name]["display"],
                    "dataset": dataset,
                    "reason": f"仅支持 {sorted(supported)}，该数据集为 {task_type}",
                })
                continue
            applicable.append(dataset)

        for dataset in applicable:
            for seed in seeds:
                specs.append(RunSpec(
                    experiment=experiment,
                    method=name,
                    dataset=dataset,
                    seed=int(seed),
                    max_iterations=budget,
                    label="",
                    profile=profile,
                    overrides=list(overrides),
                    timeout=timeout,
                    tags={
                        "display_method": METHOD_REGISTRY[name]["display"],
                        "task_type": str(catalog[dataset].get("task_type") or "auto").lower(),
                        "llm": name in llm_set,
                        "plan_method": METHOD_REGISTRY[name]["display"],
                    },
                ))
    return specs, skipped


def _print_methods(
    methods: Mapping[str, Mapping[str, Any]],
    default_methods: Sequence[str],
    llm_methods: Sequence[str],
) -> None:
    llm_set = set(llm_methods)
    print(f"{'method':10s} {'默认':4s} {'LLM':4s} {'预算':>4s}  {'任务类型':18s} 说明")
    for name, config in methods.items():
        display = METHOD_REGISTRY[name]["display"]
        supported = ",".join(sorted(METHOD_REGISTRY[name]["task_types"]))
        budget = _method_budget(name, config, llm_set)
        default_mark = "是" if name in default_methods else ""
        llm_mark = "是" if name in llm_set else ""
        print(f"{display:10s} {default_mark:4s} {llm_mark:4s} {budget:4d}  "
              f"{supported:18s} {config.get('description', '')}")


def _estimate_llm_calls(
    selected: Sequence[str],
    llm_methods: Sequence[str],
    method_configs: Mapping[str, Mapping[str, Any]],
    catalog: Mapping[str, Mapping[str, Any]],
    datasets: Sequence[str],
    seeds: Sequence[int],
) -> int:
    """粗略估计 LLM trial 数（每个 trial 至少一次调用）。

    KT-CASH 例外：它不是每个 trial 调一次，而是每轮候选池（默认 4 条）
    调一次，因此按 ``max_iterations / n_candidates_per_round`` 折算。
    """
    llm_set = set(llm_methods)
    total = 0
    for name in selected:
        if name not in llm_set:
            continue
        supported = METHOD_REGISTRY[name]["task_types"]
        count = sum(
            1 for dataset in datasets
            if str(catalog[dataset].get("task_type") or "auto").lower() in supported
        )
        budget = _method_budget(name, method_configs[name], llm_set)
        if name == "KT-CASH":
            # 与 Config/methods/kt_cash.yaml 的默认切分一致：
            # n_initial 条检索配置不调 LLM，其余每 4 条一轮。
            budget = max(1, -(-(budget - 10) // 4))
        total += count * len(seeds) * budget
    return total


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)

    plan_path = _plan_path(args.plan)
    plan = load_config_file(plan_path)
    methods, default_methods, llm_methods = _canonical_plan(plan)

    if args.list_methods:
        _print_methods(methods, default_methods, llm_methods)
        return 0

    selected = _select_methods(methods, default_methods, llm_methods, args)

    catalog_path = Path(args.catalog).expanduser()
    if not catalog_path.is_absolute():
        catalog_path = (PROJECT_ROOT / catalog_path).resolve()
    catalog = load_catalog(catalog_path)

    preset = args.preset or str(plan.get("default_preset") or "pilot")
    if args.datasets:
        requested = parse_csv_list(args.datasets)
    elif preset == "custom":
        raise ValueError("--preset custom 需要同时提供 --datasets")
    else:
        dataset_sections = plan.get("datasets") or {}
        requested = list(dataset_sections.get(preset) or [])
        if preset == "all" and not requested:
            requested = None
    datasets = select_datasets(catalog, requested)
    if not datasets:
        raise ValueError("没有选中任何数据集")

    seeds = _resolve_seeds(plan, args)
    experiment = str(args.experiment or plan.get("experiment") or "method_comparison")
    runs_dir = Path(args.runs_dir).expanduser()
    results_dir = (
        Path(args.results_dir).expanduser()
        if args.results_dir
        else DEFAULT_RESULTS_DIR / safe_component(experiment)
    )

    specs, skipped = _build_specs(
        experiment=experiment,
        methods=selected,
        method_configs=methods,
        llm_methods=llm_methods,
        catalog=catalog,
        datasets=datasets,
        seeds=seeds,
        args=args,
    )

    print("=" * 72)
    print(f"多方法基线对比 | 实验: {experiment}")
    print(f"方法 {len(selected)} × 数据集 {len(datasets)} × 种子 {len(seeds)} "
          f"= {len(specs)} 次运行")
    print("方法: " + ", ".join(METHOD_REGISTRY[name]["display"] for name in selected))
    if skipped:
        print(f"因任务类型不兼容跳过 {len(skipped)} 个方法-数据集组合（如 AC × 回归）")
    if any(name in set(llm_methods) for name in selected):
        calls = _estimate_llm_calls(selected, llm_methods, methods, catalog, datasets, seeds)
        print(f"LLM 调用下限估计: {calls} 次（实际可能更高）")
    print(f"plan: {plan_path}")
    print(f"catalog: {catalog_path}")
    if args.dry_run:
        print("模式: DRY-RUN（只打印命令）")
    print("=" * 72)

    # AC 与回归数据集不兼容是预期行为，因此按方法分别预检，避免误报。
    reports = []
    audit_done = False
    for name in selected:
        supported = METHOD_REGISTRY[name]["task_types"]
        applicable = [
            dataset for dataset in datasets
            if str(catalog[dataset].get("task_type") or "auto").lower() in supported
        ]
        if not applicable:
            continue
        reports.append(preflight(
            catalog, applicable, [name],
            check_kb=args.check_kb and not audit_done,
            check_source=args.audit_source and not audit_done,
        ))
        audit_done = audit_done or args.check_kb or args.audit_source
    report = _merge_preflight_reports(reports)
    print_preflight(report)
    ensure_preflight(report)

    if not args.dry_run:
        results_dir.mkdir(parents=True, exist_ok=True)
        write_json(results_dir / "preflight.json", report)
        write_json(results_dir / "plan.json", {
            "script": Path(__file__).name,
            "experiment": experiment,
            "created_at": timestamp_slug(),
            "plan_file": str(plan_path),
            "catalog": str(catalog_path),
            "preset": preset,
            "datasets": datasets,
            "seeds": seeds,
            "methods": [METHOD_REGISTRY[name]["display"] for name in selected],
            "skipped": skipped,
            "total_runs": len(specs),
        })
        write_json(results_dir / "specs.json", {"specs": [
            {
                "method": spec.method_name,
                "dataset": spec.dataset,
                "seed": spec.seed,
                "max_iterations": spec.max_iterations,
                "profile": spec.profile,
                "overrides": spec.overrides,
                "tags": spec.tags,
            }
            for spec in specs
        ]})

    llm_set = set(llm_methods)
    local_specs = [spec for spec in specs if spec.method_name not in llm_set]
    llm_specs = [spec for spec in specs if spec.method_name in llm_set]

    results = execute_runs(
        local_specs,
        runs_dir=runs_dir,
        catalog_path=catalog_path,
        workers=args.workers,
        force=args.force,
        dry_run=args.dry_run,
        manifest_path=None if args.dry_run else results_dir / "manifest.jsonl",
    )
    if llm_specs:
        results.extend(execute_runs(
            llm_specs,
            runs_dir=runs_dir,
            catalog_path=catalog_path,
            workers=args.llm_workers,
            force=args.force,
            dry_run=args.dry_run,
            manifest_path=None if args.dry_run else results_dir / "manifest.jsonl",
        ))

    statuses = summarize_statuses(results)
    print("=" * 72)
    print("运行结束: " + ", ".join(f"{key}={value}" for key, value in sorted(statuses.items())))
    failed = [] if args.dry_run else [
        row for row in results if row.status not in {"success", "skipped"}
    ]
    if failed:
        print(f"未完成的运行 {len(failed)} 个：")
        for row in failed[:20]:
            print(f"  [{row.status}] {row.method_label} | {row.dataset} | seed={row.seed}"
                  f" | {row.error or row.run_dir}")
        if len(failed) > 20:
            print(f"  ... 其余 {len(failed) - 20} 个见 manifest.jsonl")
    print(f"累计子进程耗时: {format_seconds(sum(row.elapsed_seconds for row in results))}")

    if not args.dry_run:
        write_json(results_dir / "status.json", {
            "experiment": experiment,
            "finished_at": timestamp_slug(),
            "statuses": statuses,
            "skipped": skipped,
            "results": [row.to_dict() for row in results],
        })
        print(f"审计目录: {results_dir}")
        print("下一步: python experiences/4.Baseline_Comparison_Results/aggregate_results.py "
              f"--kind method --experiment {experiment}")
    print("=" * 72)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
