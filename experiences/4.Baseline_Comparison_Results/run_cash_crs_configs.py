#!/usr/bin/env python
"""对比 CASH-CRS 不同检索配置在基准数据集上的表现。

每个候选配置都是一次独立的 ``Methods/CASH-CRS/run.py`` 子进程：

- 检索参数通过 ``--set retrieval.*`` 传入，不改写任何 profile 文件；
- 不同候选、数据集、种子、重复次数各有独立目录，互不覆盖；
- 默认断点续跑：已成功且有 final 结果的运行会跳过，``--force`` 新建 attempt。

常用命令::

    cd <项目根目录>

    # 查看候选矩阵
    python experiences/4.Baseline_Comparison_Results/run_cash_crs_configs.py --list-candidates

    # 先看命令，不执行
    python experiences/4.Baseline_Comparison_Results/run_cash_crs_configs.py --dry-run

    # pilot：20 个数据集 × 13 个候选 × 1 个种子，固定 50 trial
    python experiences/4.Baseline_Comparison_Results/run_cash_crs_configs.py

    # 只跑指定数据集 / 种子
    python experiences/4.Baseline_Comparison_Results/run_cash_crs_configs.py \
        --datasets ionosphere_59,pol_201 --seeds 42,43

    # 每个候选跑到自己的 top_k_config（推荐队列上限）
    python experiences/4.Baseline_Comparison_Results/run_cash_crs_configs.py \
        --budget-mode full

    # 全部 35 个基准数据集，4 个并发子进程
    python experiences/4.Baseline_Comparison_Results/run_cash_crs_configs.py \
        --preset all --workers 4

后台运行与进程管理::

    # 1) nohup 启动，日志与 PID 分开保存
    mkdir -p experiences/4.Baseline_Comparison_Results/logs
    nohup python experiences/4.Baseline_Comparison_Results/run_cash_crs_configs.py \
        --plan experiences/4.Baseline_Comparison_Results/configs/cash_crs_similarity_candidates.yaml \
        --workers 4 > experiences/4.Baseline_Comparison_Results/logs/run_cash_crs_similarity.log 2>&1 &
    echo $! > experiences/4.Baseline_Comparison_Results/logs/run_cash_crs_similarity.pid

    # 2) 实时查看日志
    tail -f experiences/4.Baseline_Comparison_Results/logs/run_cash_crs_similarity.log

    # 3) 查询进程（方括号可避免 grep 命中自身）
    ps aux | grep "[r]un_cash_crs_configs"

    # 4) 停止进程
    kill "$(cat experiences/4.Baseline_Comparison_Results/logs/run_cash_crs_similarity.pid)"
    kill -9 <PID>    # 普通 kill 无效时使用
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
    PROJECT_ROOT,
    RunSpec,
    ensure_preflight,
    execute_runs,
    format_seconds,
    format_yaml_scalar,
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

DEFAULT_PLAN_PATH = EXPERIENCE_ROOT / "configs" / "cash_crs_candidates.yaml"
CASH_CRS_METHOD = "CASH-CRS"

# 必须由候选配置显式给出的检索参数。leave_one_out / similarity_decay
# 有全局限定值，允许在 defaults 中统一设置。
REQUIRED_RETRIEVAL_KEYS = ("top_k_sim", "top_k_config", "n_push", "algorithm_n_push")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="对比 CASH-CRS 的检索配置（每个配置独立子进程运行）",
    )
    parser.add_argument("--plan", default=str(DEFAULT_PLAN_PATH),
                        help="候选矩阵 YAML；默认 configs/cash_crs_candidates.yaml")
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG_PATH),
                        help="数据集目录；默认 Config/datasets_benchmark.yaml")
    parser.add_argument("--preset", choices=["pilot", "all", "custom"], default=None,
                        help="数据集预设；custom 需配合 --datasets")
    parser.add_argument("--datasets", default=None,
                        help="逗号分隔的数据集名称，覆盖 plan 中的预设")
    parser.add_argument("--seeds", default=None,
                        help="逗号分隔的随机种子；默认取 plan.seeds")
    parser.add_argument("--candidates", default=None,
                        help="只运行指定候选（逗号分隔的 name）")
    parser.add_argument("--budget-mode", choices=["fixed", "full"], default=None,
                        help="fixed=统一预算；full=每个候选跑到 top_k_config")
    parser.add_argument("--budget", type=int, default=None,
                        help="fixed 模式下的统一 trial 数，覆盖 plan.fixed_budget")
    parser.add_argument("--experiment", default=None,
                        help="实验名；默认取 plan.experiment")
    parser.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR),
                        help="运行目录；默认 experiences/4.Baseline_Comparison_Results/runs")
    parser.add_argument("--results-dir", default=None,
                        help="该实验的审计与汇总目录；默认 results/<experiment>")
    parser.add_argument("--workers", type=int, default=1,
                        help="并发子进程数；CASH-CRS 主要受 CPU 与知识库 IO 限制")
    parser.add_argument("--timeout", type=int, default=None,
                        help="单次运行超时秒数，覆盖 plan 中的设置")
    parser.add_argument("--force", action="store_true",
                        help="即使已有成功结果也新建 attempt 重跑")
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印将执行的命令，不创建目录")
    parser.add_argument("--check-kb", action="store_true",
                        help="额外检查目标数据集是否与知识库同名/同系列（加载 kb_index.pkl）")
    parser.add_argument("--audit-source", action="store_true",
                        help="额外比较 DATA/SourceDatasets 同名文件的内容哈希")
    parser.add_argument("--list-candidates", action="store_true",
                        help="列出候选配置并退出")
    return parser


def _plan_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (EXPERIENCE_ROOT.parents[1] / path).resolve()


def _resolve_seeds(plan: Mapping[str, Any], args: argparse.Namespace) -> List[int]:
    raw = args.seeds if args.seeds is not None else plan.get("seeds", [42])
    if raw is None:
        raw = [42]
    if isinstance(raw, (int, str)):
        items = parse_csv_list(str(raw))
    else:
        items = [str(value) for value in raw]
    seeds = []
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


def _resolve_candidate_names(
    candidates: Sequence[Mapping[str, Any]],
    requested: Optional[str],
) -> List[str]:
    names = [str(candidate.get("name", "")).strip() for candidate in candidates]
    if any(not name for name in names):
        raise ValueError("每个候选都必须有非空 name")
    if len(set(names)) != len(names):
        raise ValueError(f"候选 name 重复: {names}")

    if not requested:
        return names
    wanted = parse_csv_list(requested)
    missing = [name for name in wanted if name not in names]
    if missing:
        raise KeyError(f"plan 中没有这些候选: {missing}；可用: {names}")
    return wanted


def _merged_retrieval(
    candidate: Mapping[str, Any],
    defaults: Mapping[str, Any],
) -> Dict[str, Any]:
    """合并全局默认值与候选参数，并做类型与范围校验。"""
    retrieval: Dict[str, Any] = {
        "leave_one_out": bool(defaults.get("leave_one_out", True)),
        "similarity_decay": float(defaults.get("similarity_decay", 0.1)),
        # 相似度模式与系数文件也可在 defaults 中统一设置，候选可单独覆盖。
        "similarity_mode": defaults.get("similarity_mode", "multi_view"),
        "similarity_coeff_path": defaults.get("similarity_coeff_path"),
        "view_weights": defaults.get("view_weights"),
    }
    retrieval.update(dict(candidate.get("retrieval") or {}))

    missing = [key for key in REQUIRED_RETRIEVAL_KEYS if key not in retrieval]
    if missing:
        raise ValueError(f"候选 {candidate.get('name')!r} 缺少检索参数: {missing}")

    for key in ("top_k_sim", "top_k_config", "n_push"):
        value = int(retrieval[key])
        if value <= 0:
            raise ValueError(f"候选 {candidate.get('name')!r}: {key} 必须为正整数")
        retrieval[key] = value

    algorithm_cap = retrieval["algorithm_n_push"]
    if algorithm_cap is not None:
        algorithm_cap = int(algorithm_cap)
        if algorithm_cap <= 0:
            raise ValueError(
                f"候选 {candidate.get('name')!r}: algorithm_n_push 必须为正整数或 null"
            )
        retrieval["algorithm_n_push"] = algorithm_cap

    retrieval["leave_one_out"] = bool(retrieval["leave_one_out"])
    retrieval["similarity_decay"] = float(retrieval["similarity_decay"])
    if retrieval["similarity_decay"] <= 0:
        raise ValueError(f"候选 {candidate.get('name')!r}: similarity_decay 必须为正数")

    mode = retrieval["similarity_mode"]
    if not isinstance(mode, str) or mode.strip().lower() not in {
            "multi_view", "weighted_linear_diff"}:
        raise ValueError(
            f"候选 {candidate.get('name')!r}: similarity_mode 必须是 "
            "'multi_view' 或 'weighted_linear_diff'"
        )
    mode = mode.strip().lower()
    retrieval["similarity_mode"] = mode

    coeff_value = retrieval.get("similarity_coeff_path")
    if coeff_value is not None and (
            not isinstance(coeff_value, (str, Path)) or not str(coeff_value)):
        raise ValueError(
            f"候选 {candidate.get('name')!r}: similarity_coeff_path 必须是非空路径"
        )
    coeff_path = None
    if coeff_value is not None:
        coeff_path = Path(coeff_value).expanduser()
        if not coeff_path.is_absolute():
            coeff_path = (PROJECT_ROOT / coeff_path).resolve()
        if not coeff_path.is_file():
            raise FileNotFoundError(
                f"候选 {candidate.get('name')!r}: 找不到系数文件 {coeff_path}"
            )
    retrieval["similarity_coeff_path"] = str(coeff_path) if coeff_path else None
    if mode == "weighted_linear_diff" and coeff_path is None:
        raise ValueError(
            f"候选 {candidate.get('name')!r}: weighted_linear_diff 需要 "
            "similarity_coeff_path"
        )
    if mode == "multi_view" and coeff_path is not None:
        raise ValueError(
            f"候选 {candidate.get('name')!r}: similarity_coeff_path 只能与 "
            "weighted_linear_diff 一起使用"
        )

    view_weights = retrieval.get("view_weights")
    if view_weights is not None:
        if mode != "multi_view":
            raise ValueError(
                f"候选 {candidate.get('name')!r}: view_weights 只能用于 multi_view"
            )
        if isinstance(view_weights, (str, bytes, Mapping)):
            raise ValueError(
                f"候选 {candidate.get('name')!r}: view_weights 必须是数值列表"
            )
        try:
            values = [float(value) for value in view_weights]
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"候选 {candidate.get('name')!r}: view_weights 必须是数值列表"
            ) from exc
        if not values or not all(value == value and abs(value) != float("inf")
                                 for value in values):
            raise ValueError(
                f"候选 {candidate.get('name')!r}: view_weights 必须是有限数值列表"
            )
        retrieval["view_weights"] = values
    return retrieval


def _budget_for(
    candidate: Mapping[str, Any],
    retrieval: Mapping[str, Any],
    mode: str,
    fixed_budget: int,
) -> int:
    """确定单个候选的 trial 预算。

    优先级：候选自带 budget > full 模式的 top_k_config > fixed 全局预算。
    """
    if candidate.get("budget") is not None:
        budget = int(candidate["budget"])
    elif mode == "full":
        budget = int(retrieval["top_k_config"])
    else:
        budget = int(fixed_budget)
    if budget <= 0:
        raise ValueError(f"候选 {candidate.get('name')!r}: budget 必须为正整数")
    return budget


def _retrieval_overrides(retrieval: Mapping[str, Any]) -> List[str]:
    """把检索参数转成统一 CLI 的 ``--set``。

    相似度参数落在 ``retrieval.*``；视图权重属于元特征配置，落在
    ``meta_features.weights``。两者都只覆盖本次子进程，不改写 YAML。
    """
    overrides = [
        f"retrieval.top_k_sim={format_yaml_scalar(int(retrieval['top_k_sim']))}",
        f"retrieval.top_k_config={format_yaml_scalar(int(retrieval['top_k_config']))}",
        f"retrieval.n_push={format_yaml_scalar(int(retrieval['n_push']))}",
        "retrieval.algorithm_n_push="
        + format_yaml_scalar(retrieval["algorithm_n_push"]),
        "retrieval.leave_one_out="
        + format_yaml_scalar(bool(retrieval["leave_one_out"])),
        "retrieval.similarity_decay="
        + format_yaml_scalar(float(retrieval["similarity_decay"])),
        "retrieval.similarity_mode="
        + format_yaml_scalar(str(retrieval["similarity_mode"])),
    ]
    if retrieval.get("similarity_coeff_path"):
        overrides.append(
            "retrieval.similarity_coeff_path="
            + format_yaml_scalar(str(retrieval["similarity_coeff_path"]))
        )
    if retrieval.get("view_weights") is not None:
        overrides.append(
            "meta_features.weights="
            + format_yaml_scalar(list(retrieval["view_weights"]))
        )
    return overrides


def _build_specs(
    *,
    experiment: str,
    candidates: Sequence[Mapping[str, Any]],
    selected_names: Sequence[str],
    datasets: Sequence[str],
    seeds: Sequence[int],
    defaults: Mapping[str, Any],
    budget_mode: str,
    fixed_budget: int,
    timeout: int,
) -> List[RunSpec]:
    by_name = {str(candidate["name"]): candidate for candidate in candidates}
    specs: List[RunSpec] = []
    for name in selected_names:
        candidate = by_name[name]
        retrieval = _merged_retrieval(candidate, defaults)
        budget = _budget_for(candidate, retrieval, budget_mode, fixed_budget)
        profile = str(candidate.get("profile") or defaults.get("profile") or "default")
        overrides = _retrieval_overrides(retrieval)
        overrides.extend(str(item) for item in candidate.get("overrides") or [])

        queue_bound = min(
            int(retrieval["top_k_config"]),
            int(retrieval["top_k_sim"]) * int(retrieval["n_push"]),
        )
        tags = {
            "candidate": name,
            "description": candidate.get("description", ""),
            "budget_mode": budget_mode,
            "profile": profile,
            "retrieval": retrieval,
            "expected_queue_upper_bound": queue_bound,
        }

        for dataset in datasets:
            for seed in seeds:
                specs.append(RunSpec(
                    experiment=experiment,
                    method=CASH_CRS_METHOD,
                    dataset=dataset,
                    seed=int(seed),
                    max_iterations=budget,
                    label=name,
                    profile=profile,
                    overrides=list(overrides),
                    timeout=int(timeout),
                    tags=dict(tags),
                ))
    return specs


def _print_candidates(
    candidates: Sequence[Mapping[str, Any]],
    defaults: Mapping[str, Any],
) -> None:
    print(f"候选数: {len(candidates)}")
    print(
        f"{'name':30s} {'similarity':34s} {'sim':>4s} {'config':>6s} "
        f"{'push':>4s} {'alg_cap':>7s} {'队列上限':>8s}  说明"
    )
    for candidate in candidates:
        retrieval = _merged_retrieval(candidate, defaults)
        queue_bound = min(
            int(retrieval["top_k_config"]),
            int(retrieval["top_k_sim"]) * int(retrieval["n_push"]),
        )
        alg_cap = retrieval["algorithm_n_push"]
        mode = retrieval["similarity_mode"]
        if mode == "weighted_linear_diff":
            similarity = "weighted_diff:" + Path(
                retrieval["similarity_coeff_path"]).stem
        elif retrieval.get("view_weights") is not None:
            similarity = "multi_view:custom_weights"
        else:
            similarity = "multi_view:default_weights"
        print(
            f"{str(candidate['name']):30s} "
            f"{similarity:34s} "
            f"{int(retrieval['top_k_sim']):4d} "
            f"{int(retrieval['top_k_config']):6d} "
            f"{int(retrieval['n_push']):4d} "
            f"{str(alg_cap):>7s} "
            f"{queue_bound:8d}  "
            f"{candidate.get('description', '')}"
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)

    plan_path = _plan_path(args.plan)
    plan = load_config_file(plan_path)
    candidates = list(plan.get("candidates") or [])
    if not candidates:
        raise ValueError(f"{plan_path} 未配置 candidates")
    defaults = dict(plan.get("defaults") or {})

    if args.list_candidates:
        _print_candidates(candidates, defaults)
        return 0

    catalog_path = Path(args.catalog).expanduser()
    if not catalog_path.is_absolute():
        catalog_path = (PROJECT_ROOT / catalog_path).resolve()
    catalog = load_catalog(catalog_path)

    # 数据集：--datasets 优先；否则按 preset 取 plan 中的列表。
    preset = args.preset or str(plan.get("default_preset") or "pilot")
    if args.datasets:
        requested = parse_csv_list(args.datasets)
    elif preset == "custom":
        raise ValueError("--preset custom 需要同时提供 --datasets")
    else:
        dataset_sections = plan.get("datasets") or {}
        requested = list(dataset_sections.get(preset) or [])
        if preset == "all" and not requested:
            requested = None  # 空列表表示使用目录中的全部数据集
    datasets = select_datasets(catalog, requested)
    if not datasets:
        raise ValueError("没有选中任何数据集")

    seeds = _resolve_seeds(plan, args)
    selected_names = _resolve_candidate_names(candidates, args.candidates)

    budget_mode = args.budget_mode or str(plan.get("budget_mode") or "fixed")
    fixed_budget = int(args.budget if args.budget is not None else plan.get("fixed_budget", 25))
    timeout = int(
        args.timeout
        if args.timeout is not None
        else defaults.get("timeout_seconds", 7200)
    )

    experiment = str(args.experiment or plan.get("experiment") or "cash_crs_config_comparison")
    runs_dir = Path(args.runs_dir).expanduser()
    results_dir = (
        Path(args.results_dir).expanduser()
        if args.results_dir
        else DEFAULT_RESULTS_DIR / safe_component(experiment)
    )

    specs = _build_specs(
        experiment=experiment,
        candidates=candidates,
        selected_names=selected_names,
        datasets=datasets,
        seeds=seeds,
        defaults=defaults,
        budget_mode=budget_mode,
        fixed_budget=fixed_budget,
        timeout=timeout,
    )

    print("=" * 72)
    print(f"CASH-CRS 检索配置对比 | 实验: {experiment}")
    print(f"候选 {len(selected_names)} × 数据集 {len(datasets)} × 种子 {len(seeds)} "
          f"= {len(specs)} 次运行")
    print(f"预算模式: {budget_mode}"
          + (f"（每个候选 {fixed_budget} trial）" if budget_mode == "fixed" else "（top_k_config）"))
    print(f"plan: {plan_path}")
    print(f"catalog: {args.catalog}")
    if args.dry_run:
        print("模式: DRY-RUN（只打印命令）")
    print("=" * 72)

    report = preflight(
        catalog, datasets, [CASH_CRS_METHOD],
        check_kb=args.check_kb,
        check_source=args.audit_source,
    )
    print_preflight(report)
    ensure_preflight(report)

    # 预检报告可能很大（source_overlap）；dry-run 保持只读，不写盘。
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
            "budget_mode": budget_mode,
            "fixed_budget": fixed_budget if budget_mode == "fixed" else None,
            "candidates": selected_names,
            "total_runs": len(specs),
        })
        # 先落一份命令清单，便于复现与排查；正式运行后仍有每个 attempt 的 command.json。
        preview = []
        for spec in specs:
            # attempt 序号在运行前无法完全确定；这里只记录规格。
            preview.append({
                "method": spec.method_name,
                "candidate": spec.label,
                "dataset": spec.dataset,
                "seed": spec.seed,
                "max_iterations": spec.max_iterations,
                "profile": spec.profile,
                "overrides": spec.overrides,
                "tags": spec.tags,
            })
        write_json(results_dir / "specs.json", {"specs": preview})

    results = execute_runs(
        specs,
        runs_dir=runs_dir,
        catalog_path=catalog_path,
        workers=args.workers,
        force=args.force,
        dry_run=args.dry_run,
        manifest_path=None if args.dry_run else results_dir / "manifest.jsonl",
    )

    statuses = summarize_statuses(results)
    print("=" * 72)
    print("运行结束: " + ", ".join(f"{key}={value}" for key, value in sorted(statuses.items())))
    # dry-run 不产生真实结果，状态是 dry_run，不能当成失败。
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
    total_seconds = sum(row.elapsed_seconds for row in results)
    print(f"累计子进程耗时: {format_seconds(total_seconds)}")

    if not args.dry_run:
        write_json(results_dir / "status.json", {
            "experiment": experiment,
            "finished_at": timestamp_slug(),
            "statuses": statuses,
            "results": [row.to_dict() for row in results],
        })
        print(f"审计目录: {results_dir}")
        print("下一步: python experiences/4.Baseline_Comparison_Results/aggregate_results.py "
              f"--kind cash-crs --experiment {experiment}")
    print("=" * 72)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
