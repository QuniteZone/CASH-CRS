"""导出 KT-CASH 的参数区间定义 ``intervals.yaml``。

用法::

    cd DATA/Knowledge/kt_cash/build
    python derive_intervals.py                       # 默认 5 桶
    python derive_intervals.py --buckets 6 --out ../../../../DATA/Knowledge/kt_cash/intervals.yaml

区间完全由 ``Methods/_shared/baselines/core/search_space.py`` 的共享搜索空间
导出，因此离线分桶与在线 ``ADJUST`` 推进一档时使用同一套边界与代表值。
本脚本是纯静态分析：不读知识库、不训练模型、不消耗任何 LLM 额度。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import kt_common


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="导出 KT-CASH 参数区间定义")
    parser.add_argument("--buckets", type=int, default=5,
                        help="数值参数的桶数（默认 5）")
    parser.add_argument("--out", default=str(kt_common.INTERVALS_PATH),
                        help="输出路径（默认 DATA/Knowledge/kt_cash/intervals.yaml）")
    parser.add_argument("--json", action="store_true", help="同时打印 JSON 摘要")
    args = parser.parse_args(argv)

    if args.buckets < 2:
        parser.error("--buckets 至少为 2")

    payload = kt_common.derive_interval_spec(buckets=args.buckets)
    header = (
        "KT-CASH 参数区间定义（自动生成，请勿手工编辑）\n"
        "生成命令: python DATA/Knowledge/kt_cash/build/derive_intervals.py "
        f"--buckets {args.buckets}\n"
        "数据来源: Methods/_shared/baselines/core/search_space.py 的共享搜索空间\n"
        "说明: edges 为桶边界（左闭右开，末桶含上界）；representative 是\n"
        "      ADJUST 推进一档时写入的代表值；guard 表示该参数只在\n"
        "      guard.param 取 guard.values 时激活；categories 是\n"
        "      mixed 参数的常量桶。"
    )
    path = kt_common.dump_yaml(payload, args.out, header=header)

    detail = []
    for family, entry in payload["families"].items():
        params = entry["params"]
        numeric = sum(1 for spec in params.values() if spec["kind"] == "numeric")
        mixed = sum(1 for spec in params.values() if spec["kind"] == "mixed")
        categorical = sum(1 for spec in params.values() if spec["kind"] == "categorical")
        pairs = sum(len(kt_common.iter_bucket_pairs(spec)) for spec in params.values())
        detail.append((family, len(params), numeric, mixed, categorical, pairs))

    print(f"参数区间定义已写入: {path}")
    print(f"算法族 {len(detail)} 个，参数 {sum(row[1] for row in detail)} 个，"
          f"区间对 {sum(row[5] for row in detail)} 个")
    if args.json:
        print(json.dumps(
            [{"family": row[0], "params": row[1], "numeric": row[2],
              "mixed": row[3], "categorical": row[4], "pairs": row[5]}
             for row in detail], ensure_ascii=False, indent=2))
    for row in detail:
        if row[5] == 0:
            print(f"  警告: {row[0]} 没有可建规则的参数", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
