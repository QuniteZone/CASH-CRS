"""
fenxi.py — 知识库检索去重率极低的根因分析 + 解决方案
"""

import os
import json
from collections import Counter

TEMP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp_datasets")
DATASETS = ["biomed_481", "breast_45669", "kc2_1063", "mfeat-karhunen_16"]


def load_result(name):
    path = os.path.join(TEMP_DIR, f"{name}_crs_test.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def analysis_alpha_zero_problem(data):
    weights = data["weights"]
    alpha0_sets = {}
    for wid, w in weights.items():
        if w["alpha"] == 0.0:
            alpha0_sets[wid] = frozenset(item["config_id"] for item in w["top_50"])

    all_idsets = list(alpha0_sets.values())
    first_set = all_idsets[0]
    n_perfect = sum(1 for item in next(w for wid, w in weights.items() if w["alpha"] == 0.0)["top_50"]
                    if item["s_norm"] == 1.0 and item["s_rank"] == 1.0)

    print(f"  ├─ α=0 权重组数: {len(alpha0_sets)}")
    print(f"  ├─ Top-50 中 s_norm=1 & s_rank=1: {n_perfect}/50")
    print(f"  └─ 结论: α=0 的 {len(alpha0_sets)} 组仅贡献 '{len(first_set)}' 个唯一配置 "
          f"(占槽位 {len(alpha0_sets)*50} 个)")
    return first_set


def analysis_saturation_problem(data):
    weights = data["weights"]
    saturated_slots = 0
    total_slots = 0
    all_combos = set()
    for wid, w in weights.items():
        for item in w["top_50"]:
            total_slots += 1
            all_combos.add((item["s_norm"], item["s_rank"]))
            if item["s_norm"] == 1.0 and item["s_rank"] == 1.0:
                saturated_slots += 1

    sat_pct = saturated_slots / total_slots * 100 if total_slots else 0
    print(f"  ├─ 不同 (s_norm, s_rank) 组合数: {len(all_combos)}")
    print(f"  └─ 全饱和 (s_norm=1 & s_rank=1) 占槽位: {sat_pct:.1f}%")
    return sat_pct


def analysis_top_combo_domination(data):
    top_combos = data.get("top_algorithm_dataset_combos", [])
    total_slots = data["summary"]["total_slots"]
    print(f"  ├─ 出现频次最高的 (算法, 数据集):")
    cumulative = 0
    for i, combo in enumerate(top_combos[:10]):
        cnt = combo["appearances"]
        pct = cnt / total_slots * 100
        cumulative += pct
        print(f"  │   {i+1}. {combo['algorithm']:25s} ← {combo['dataset']:30s}  {cnt:5} 次 ({pct:.1f}%)")
    print(f"  └─ Top-10 占总槽位: {cumulative:.1f}%")
    return cumulative


def analysis_diversity_by_alpha(data):
    aa = data.get("alpha_group_analysis", {})
    print(f"  ├─ α 从 0 → 1 的多样性变化:")
    print(f"  │   {'α值':>6} | {'组数':>4} | {'唯一配置':>6} | {'每组配置':>7}")
    print(f"  │   {'-'*6} | {'-'*4} | {'-'*6} | {'-'*7}")
    for k, info in sorted(aa.items()):
        per = info["unique_configs"] / info["n_weight_groups"]
        print(f"  │   {k:>6} | {info['n_weight_groups']:>4} | {info['unique_configs']:>6} | {per:>6.1f}")
    vals = list(aa.values())
    first_u, last_u = vals[0]["unique_configs"], vals[-1]["unique_configs"]
    print(f"  └─ α: 0 → 1, 多样: {first_u} → {last_u} ({last_u/first_u:.1f}x)")


def main():
    print("=" * 70)
    print("  CRS 推荐去重率极低 —— 根因分析报告")
    print("=" * 70)

    for ds_name in DATASETS:
        data = load_result(ds_name)
        if data is None:
            continue
        s = data["summary"]
        print(f"\n{'─'*60}")
        print(f"  {ds_name}.csv  去重: {s['total_slots']} → {s['unique_configs_after_dedup']}")
        print(f"{'─'*60}")
        analysis_alpha_zero_problem(data)
        analysis_saturation_problem(data)
        analysis_top_combo_domination(data)
        analysis_diversity_by_alpha(data)

    print(f"\n{'='*70}")
    print("""问题根因（三层叠加的系统性塌缩，非代码 bug）：

第一层: α=0 的 21 组权重完全无效
  CRS = β·s_norm + γ·s_rank，s_norm=s_rank=1.0 → CRS ≡ 1.0
  → 21 组产出完全相同结果，有效信息为零

第二层: s_norm/s_rank 归一化饱和
  KB 中每个数据集的最佳记录都是 s_norm=s_rank=1.0
  大量记录完全同分，无法区分优先级

第三层: 同数据集多条记录扎堆
  一个数据集的多个最佳记录共享相似算法配置
  一条入选 → 同组多条跟进，压缩多样性

影响评估:
  虽然后续 Phase 4 可以通过查表评分（共享 config 不影响打分），
  但过少的唯一配置意味着:
  1) Phase 3 评估的配置太少 → 最优权重区分度不足
  2) 实验方案原文预期 ~175 唯一配置/数据集，实际仅 ~15
  3) α 越小组几乎完全无法区分优劣""")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
