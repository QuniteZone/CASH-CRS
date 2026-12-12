"""为每个算法族冻结 3–4 个活跃参数。

活跃参数决定地形块的节点坐标。规则（与实现规划 §3.2 一致）：

* 候选只取 ``kind == numeric``、区间数 ≥2、且不属于 ``*_mode`` 辅助参数；
* 按**留出后**知识库记录中的出现次数降序，取前 4 个；
* 一个族可用数值参数不足 3 个时，有几个用几个，并在输出里记录。

冻结结果写到 ``DATA/Knowledge/ktg_cash/families.yaml``，构建与运行共用。

用法::

    cd DATA/Knowledge/ktg_cash/build
    python select_active_params.py             # 全量扫描后写 families.yaml
    python select_active_params.py --limit 500000
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import ktg_common


def count_coverage(records, intervals) -> dict[str, Counter]:
    coverage: dict[str, Counter] = defaultdict(Counter)
    for item in records:
        if item.get("excluded_benchmark"):
            continue
        family = item["family"]
        for name in item["params"]:
            coverage[family][name] += 1
    return coverage


def select_active(records, intervals) -> dict:
    coverage = count_coverage(records, intervals)
    from baselines.core.models import get_all_model_names

    task_types = {
        family: [task for task in ("classification", "regression")
                 if family in set(get_all_model_names(task))]
        for family in intervals["families"]
    }
    families: dict[str, dict] = {}
    for family in sorted(intervals["families"]):
        eligible = ktg_common.eligible_active_params(
            family, intervals, task_types.get(family) or [])
        ranked = sorted(eligible, key=lambda name: (-coverage[family][name], name))
        active = ranked[: ktg_common.ACTIVE_PARAMS_MAX]
        families[family] = {
            "task_types": task_types.get(family) or [],
            "active_params": active,
            "control_params": [
                name for name in ktg_common.control_params(
                    family, intervals, active, task_types.get(family) or [])
            ],
            "coverage": {name: int(coverage[family][name]) for name in active},
            "n_eligible": len(eligible),
            "shortfall": max(0, ktg_common.ACTIVE_PARAMS_MIN - len(active)),
        }
    return {
        "version": 1,
        "source": "cash_kb.db（排除 35 个基准数据集）",
        "selection": ("numeric, >=2 buckets, non-*_mode; "
                      "top-4 by record coverage"),
        "families": families,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=Path, default=ktg_common.FAMILIES_PATH)
    args = parser.parse_args(argv)

    intervals = ktg_common.load_intervals()
    print("扫描知识库（任务推断 + 参数映射）...", flush=True)
    records, summary = ktg_common.scan_kb(
        intervals=intervals, limit=args.limit, verbose=True)
    print(f"保留 {summary['kept']:,} 条 / {summary['rows']:,} 行；"
          f"数据集 {summary['datasets']}", flush=True)
    payload = select_active(records, intervals)
    ktg_common.kt_common.dump_yaml(payload, args.out)
    short = [family for family, entry in payload["families"].items()
             if entry["shortfall"]]
    print(f"写出 {args.out}；{len(payload['families'])} 个族；"
          f"活跃参数不足 3 个的族: {short or '无'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
