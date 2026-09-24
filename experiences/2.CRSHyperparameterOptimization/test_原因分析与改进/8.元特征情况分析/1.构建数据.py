"""
构建用于分析元特征与最终性能增益的CSV数据集

目标：分析各元特征/组合特征 与 score_gain 的负相关性
      即：|diff| 越小（源与目标越相似） → gain_score 越高

diff 特征: |src - tgt|（绝对差异，非负，表示差异大小）
复合特征: 按系数正常计算 intercept + Σ(coef * |diff|)
         coef应为负值 → |diff|越大 → composite越大 → gain越低

最初 是基于第18次结果得到的。
"""

#从Config/default.yaml 中读取 第二、第三阶段数据

import json
import os
import sys

import math

import pandas as pd

# ── 日志：同时输出到终端和当前目录日志文件 ──
_log_file = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              os.path.splitext(os.path.basename(__file__))[0] + ".log"),
                 "w", encoding="utf-8")
class _DualOutput:
    def __init__(self, stream):
        self.stdout = stream
    def write(self, s):
        self.stdout.write(s)
        _log_file.write(s)
        _log_file.flush()
    def flush(self):
        self.stdout.flush()
        _log_file.flush()
    def isatty(self):
        return False
    def __getattr__(self, name):
        return getattr(self.stdout, name)
sys.stdout = _DualOutput(sys.stdout)
print(f"[日志文件] {_log_file.name}")

# 添加项目根目录到 sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../")))

from Utils.config_loader import load_config
from Utils.scoring import load_baseline_scores





# 默认加载 Config/default.yaml
config = load_config()

source_dir = config["datasets"]["source_dir"] # 数据集根目录

# ── 覆盖实验目录（不修改 default.yaml，仅在本脚本中生效） ──
from Utils.path_utils import get_project_root
OVERRIDE_OUTPUT = "20260711第二十三次实验_系数不定_两阶段_新知识库2"
exp_base = os.path.join(get_project_root(),
    config["paths"]["Experimental_HPO_Results_OutPut"], OVERRIDE_OUTPUT)
phase2_dir = os.path.join(exp_base, "phase2_recommendations")
phase3_dir = os.path.join(exp_base, "phase3_evaluations")

print(f"source_dir:{source_dir}")
print(f"phase2_dir:{phase2_dir}")
print(f"phase3_dir:{phase3_dir}")

# 加载元特征归一化缓存
meta_cache_path = config["paths"]["meta_norm_cache"]
with open(meta_cache_path, "r") as f:
    meta_cache = json.load(f)  # {dataset_name: {meta_feature: value}}
meta_feature_names = sorted(list(next(iter(meta_cache.values())).keys())) if meta_cache else []
print(f"元特征缓存: {len(meta_cache)} 个数据集, {len(meta_feature_names)} 维特征")
print()

# 加载基线得分，构建 {ds_name: {baseline_name: avg_score}} 映射
baseline_scores, random_scores = load_baseline_scores(phase3_dir)
# baseline_scores: {baseline_name: {ds_name: avg_score}}

# 转置为 {ds_name: {baseline_name: avg_score}}
baseline_map = {}
for baseline_name, ds_map in baseline_scores.items():
    for ds_name, avg_score in ds_map.items():
        if ds_name not in baseline_map:
            baseline_map[ds_name] = {}
        baseline_map[ds_name][baseline_name] = avg_score

baseline_names = sorted(baseline_scores.keys())
print(f"基线算法: {baseline_names}")
print(f"有基线得分的数据集: {len(baseline_map)}")
print()

# 加载第二阶段推荐数据，获取每个数据集的 config_id → source_dataset 映射 和 s_sim
source_dataset_map = {}  # {target_dataset_id: {config_id: source_dataset_name}}
s_sim_map = {}  # {target_dataset_id: {config_id: s_sim_value}}
selected_datasets_map = {}  # {target_id: [{name, s_sim}, ...]}（新格式中的相似数据集列表）
for file in sorted(os.listdir(phase2_dir)):
    if not file.endswith("_recommendation.json"):
        continue
    target_id = file.replace("_recommendation.json", "")
    fpath = os.path.join(phase2_dir, file)
    with open(fpath, "r") as f:
        data = json.load(f)
    recommended_configs = data.get("recommendation", {}).get("recommended_configs", [])
    config_to_source = {}
    config_to_s_sim = {}
    for item in recommended_configs:
        cid = item.get("config_id")
        source_ds = item.get("dataset_name", None)
        s_sim_val = item.get("s_sim", None)
        if cid and source_ds:
            config_to_source[cid] = source_ds
        if cid and s_sim_val is not None:
            config_to_s_sim[cid] = s_sim_val
    source_dataset_map[target_id] = config_to_source
    s_sim_map[target_id] = config_to_s_sim
    # 提取新格式中的 selected_datasets（完整的候选数据集列表）
    selected_ds = data.get("recommendation", {}).get("selected_datasets", [])
    if selected_ds:
        selected_datasets_map[target_id] = selected_ds
print(f"第二阶段推荐文件数: {len(source_dataset_map)}")
# 统计有 s_sim 的 target 数
n_with_s_sim = sum(1 for v in s_sim_map.values() if v)
n_total_s_sim = sum(len(v) for v in s_sim_map.values())
print(f"有 s_sim 的 target: {n_with_s_sim}, 共计 {n_total_s_sim} 条")
# 统计 selected_datasets
n_selected = sum(len(v) for v in selected_datasets_map.values())
print(f"有 selected_datasets 的 target: {len(selected_datasets_map)}, 共计 {n_selected} 条候选记录")
print()

# 读取第三阶段数据，嵌入5个基线得分
phase3_records = []

for file in sorted(os.listdir(phase3_dir)):
    if not file.endswith("_evaluation.json"):
        continue
    fpath = os.path.join(phase3_dir, file)
    with open(fpath, "r") as f:
        data = json.load(f)

    target_dataset_id = data["dataset_id"]
    results = data["evaluation"]["results"]

    # 该数据集各基线得分
    ds_baselines = baseline_map.get(target_dataset_id, {})
    # 该数据集的 config→source_dataset 映射
    ds_source_map = source_dataset_map.get(target_dataset_id, {})
    # 该数据集的 config→s_sim 映射（来自第二阶段推荐结果）
    ds_s_sim_map = s_sim_map.get(target_dataset_id, {})

    for config_id, result in results.items():
        if result.get("status") != "completed":
            continue
        # 过滤掉基线/随机配置（BASELINE_* 和 RANDOM_*），只保留CRS推荐配置
        if config_id.startswith("BASELINE_") or config_id.startswith("RANDOM_"):
            continue
        avg_score = result.get("avg_score")
        record = {
            "target_dataset_id": target_dataset_id,
            "config_id": config_id,
            "source_dataset": ds_source_map.get(config_id, None),
            "S_sim": ds_s_sim_map.get(config_id, None),
            "algorithm": result.get("algorithm", ""),
            "score_1": result.get("score_1"),
            "score_2": result.get("score_2"),
            "score_3": result.get("score_3"),
            "avg_score": avg_score,
            "std_score": result.get("std_score"),
        }
        # 嵌入 source / target / diff 三套元特征（各168维，共504维）
        src_meta = meta_cache.get(record["source_dataset"], {}) if record["source_dataset"] else {}
        tgt_meta = meta_cache.get(target_dataset_id, {})
        for mf_name in meta_feature_names:
            src_val = src_meta.get(mf_name, None)
            tgt_val = tgt_meta.get(mf_name, None)
            record[f"src_{mf_name}"] = src_val
            record[f"tgt_{mf_name}"] = tgt_val
            record[f"diff_{mf_name}"] = abs(src_val - tgt_val) if (src_val is not None and tgt_val is not None) else None

        # 嵌入5个基线得分
        for bname in baseline_names:
            record[bname] = ds_baselines.get(bname, None)
        # 最佳基线得分
        record["best_base"] = max(ds_baselines.values()) if ds_baselines else None
        # 实际得分增益
        record["score_gain"] = (avg_score - record["best_base"]) if (avg_score is not None and record["best_base"] is not None) else None
        phase3_records.append(record)

df_phase3 = pd.DataFrame(phase3_records)

# ── 多视图相似度计算（严格遵循 CASH-CRS 公式） ──
# 从配置中解析 view_config（与 DATA/Storage/feature_extraction.get_view_config 逻辑一致）
raw_views = config.get("views", None)
view_config = None
if raw_views and isinstance(raw_views, dict):
    validated = {}
    for vname, vc in raw_views.items():
        if not isinstance(vc, dict):
            continue
        features = vc.get("features", [])
        if not features or not isinstance(features, list):
            continue
        validated[vname] = {
            "weight": float(vc.get("weight", 1.0)),
            "denom_factor": float(vc.get("denom_factor", 0.5)),
            "features": list(features),
        }
    if validated:
        total_weight = sum(v["weight"] for v in validated.values())
        if total_weight > 0:
            for v in validated.values():
                v["weight"] = v["weight"] / total_weight
        else:
            inv = 1.0 / len(validated)
            for v in validated.values():
                v["weight"] = inv
        view_config = validated

if view_config:
    # 收集所有 KB 数据集名（优先从 selected_datasets 获取，更完整）
    kb_datasets = set()
    for datasets_list in selected_datasets_map.values():
        for item in datasets_list:
            name = item.get("name")
            if name:
                kb_datasets.add(name)
    if not kb_datasets:
        # fallback: 从 source_dataset_map 推断（兼容旧格式）
        kb_datasets = {
            src_name
            for tgt_id, src_map in source_dataset_map.items()
            for cid, src_name in src_map.items()
            if src_name
        }
    kb_datasets = sorted(kb_datasets)
    print(f"KB 数据集数量: {len(kb_datasets)} (来自 {'selected_datasets' if selected_datasets_map else 'source_dataset_map'})")

    # 对每个 unique target_dataset 预计算 per-view 全局最大距离
    unique_targets = df_phase3["target_dataset_id"].unique()
    target_max_dist = {}
    skipped_targets = 0
    for target_id in unique_targets:
        tgt_feat = meta_cache.get(target_id, {})
        if not tgt_feat:
            skipped_targets += 1
            continue
        max_dist = {vname: 0.0 for vname in view_config}
        for kb_name in kb_datasets:
            if kb_name == target_id:
                continue
            kb_feat = meta_cache.get(kb_name, {})
            if not kb_feat:
                continue
            for vname, vc in view_config.items():
                feat_list = vc["features"]
                common = [f for f in feat_list if f in tgt_feat and f in kb_feat]
                if not common:
                    continue
                sq_sum = 0.0
                for f in common:
                    v1 = tgt_feat[f]
                    v2 = kb_feat[f]
                    v1 = 0.0 if v1 is None or (isinstance(v1, float) and math.isnan(v1)) else float(v1)
                    v2 = 0.0 if v2 is None or (isinstance(v2, float) and math.isnan(v2)) else float(v2)
                    sq_sum += (v1 - v2) ** 2
                dist = math.sqrt(sq_sum)
                if dist > max_dist[vname]:
                    max_dist[vname] = dist
        target_max_dist[target_id] = max_dist
    print(f"已为 {len(target_max_dist)}/{len(unique_targets)} 个 target 预计算 per-view 最大距离"
          + (f", {skipped_targets} 个跳过(无元特征)" if skipped_targets else ""))

    # 逐记录计算视图相似度（仅填充尚未通过 phase2 JSON 设置的值）
    view_names = list(view_config.keys())
    for vname in view_names:
        df_phase3[f"view_{vname}"] = pd.NA
    if "S_sim" not in df_phase3.columns:
        df_phase3["S_sim"] = pd.NA

    has_src = df_phase3["source_dataset"].notna()
    computed = 0
    for idx in df_phase3.index[has_src]:
        row = df_phase3.loc[idx]
        target_id = row["target_dataset_id"]
        src_name = row["source_dataset"]

        tgt_feat = meta_cache.get(target_id, {})
        src_feat = meta_cache.get(src_name, {})
        if not tgt_feat or not src_feat:
            continue

        max_dist = target_max_dist.get(target_id, {})
        s_sim = 0.0

        for vname, vc in view_config.items():
            feat_list = vc["features"]
            common = [f for f in feat_list if f in tgt_feat and f in src_feat]
            if not common:
                continue
            sq_sum = 0.0
            for f in common:
                v1 = tgt_feat[f]
                v2 = src_feat[f]
                v1 = 0.0 if v1 is None or (isinstance(v1, float) and math.isnan(v1)) else float(v1)
                v2 = 0.0 if v2 is None or (isinstance(v2, float) and math.isnan(v2)) else float(v2)
                sq_sum += (v1 - v2) ** 2
            dist = math.sqrt(sq_sum)

            max_d = max_dist.get(vname, 1.0)
            denom = max(max_d * vc["denom_factor"], 1e-10)
            s_view = math.exp(-dist / denom)
            df_phase3.at[idx, f"view_{vname}"] = round(s_view, 6)
            s_sim += vc["weight"] * s_view

        # 仅当该记录没有从 phase2 JSON 获取到 S_sim 时，才用计算值填充
        if pd.isna(df_phase3.at[idx, "S_sim"]):
            df_phase3.at[idx, "S_sim"] = round(s_sim, 6)
        computed += 1

    print(f"视图相似度计算完成: {computed} 条记录")
    print(f"视图列表 ({len(view_names)}): {view_names}")
else:
    print("未配置多视图（views），跳过视图相似度计算")

# print(df_phase3.to_string(index=False))
print(df_phase3.head(10))
print(f"第三阶段数据: {len(df_phase3)} 条记录, {df_phase3['target_dataset_id'].nunique()} 个数据集, {df_phase3['config_id'].nunique()} 个配置")
n_view_cols = len([c for c in df_phase3.columns if c.startswith("view_")]) + (1 if "S_sim" in df_phase3.columns else 0)
view_str = f", +{n_view_cols} 维视图相似度" if n_view_cols else ""
print(f"总列数: {len(df_phase3.columns)} ({len(meta_feature_names) * 3} 维元特征(src+tgt+diff){view_str} + 其他字段)")

# ========================================================================
# 加载权重组合模型系数，构建复合评估特征
# ========================================================================
coef_json_path = os.path.join(os.path.dirname(__file__), "权重组合_模型系数.json")
if os.path.exists(coef_json_path):
    with open(coef_json_path, "r", encoding="utf-8") as f:
        model_coefs = json.load(f)

    composite_feature_names = [
        "first_OLS_All_Features",
        "first_Ridge_1",
        "first_Ridge_150",
        "first_Ridge_Pair",
        "first_Ridge_Struct_38",
        "first_Stacking_Feature",
        "first_Ridge_10",
        "first_Ridge_100",
        "first_Ridge_1000",
    ]

    for feat_name in composite_feature_names:
        info = model_coefs[feat_name]

        if info["type"] == "linear_weighted_sum":
            # 处理 same_as 引用（如 first_Ridge_Pair → first_Ridge_1）
            if isinstance(info["coefficients"], str) and info["coefficients"].startswith("same_as_"):
                ref_name = info["coefficients"].replace("same_as_", "")
                src = model_coefs[ref_name]
                coef_dict = src["coefficients"]
                intercept_val = src["intercept"]
            else:
                coef_dict = info["coefficients"]
                intercept_val = info["intercept"]

            # 向量化计算: composite = intercept + Σ(coef * diff_feature)
            result = pd.Series(intercept_val, index=df_phase3.index, dtype=float)
            for col_name, coef_val in coef_dict.items():
                if coef_val != 0.0 and col_name in df_phase3.columns:
                    result += coef_val * df_phase3[col_name]
            df_phase3[feat_name] = result

        elif info["type"] == "view_stacking":
            # 跨视图 Stacking: 各视图 Ridge 预测 → 线性叠加
            result = pd.Series(info["stacking_intercept"], index=df_phase3.index, dtype=float)
            for view in info["views"]:
                view_pred = pd.Series(view["intercept"], index=df_phase3.index, dtype=float)
                for col_name, coef_val in view["coefficients"].items():
                    if col_name in df_phase3.columns:
                        view_pred += coef_val * df_phase3[col_name]
                result += view["stacking_weight"] * view_pred
            df_phase3[feat_name] = result

    n_built = sum(1 for c in composite_feature_names if c in df_phase3.columns)
    print(f"\n已构建 {n_built} 个复合评估特征:")
    for c in composite_feature_names:
        if c in df_phase3.columns:
            print(f"  {c}: 均值={df_phase3[c].mean():.6f}, 标准差={df_phase3[c].std():.6f}")
else:
    print(f"\n未找到系数文件 {coef_json_path}，跳过复合特征构建")

# 保存为 CSV
output_dir = os.path.join(os.path.dirname(__file__))
os.makedirs(output_dir, exist_ok=True)
csv_path = os.path.join(output_dir, "phase3_with_meta_features.csv")
df_phase3.to_csv(csv_path, index=False)
print(f"已保存: {csv_path}")
print(f"文件大小: {os.path.getsize(csv_path) / 1024 / 1024:.1f} MB")
print()

# ===== 数据验证 =====
print("=" * 60)
print("数据完整性验证")
print("=" * 60)
has_source = df_phase3["source_dataset"].notna()
print(f"有 source_dataset 的记录: {has_source.sum()} / {len(df_phase3)} ({has_source.mean()*100:.1f}%)")
n_unique_source = df_phase3.loc[has_source, "source_dataset"].nunique()
print(f"唯一 source_dataset 数量: {n_unique_source}")
# 检查 source_dataset 是否都在 meta_cache 中
if has_source.any():
    missing_meta = df_phase3.loc[has_source, "source_dataset"].apply(lambda x: x not in meta_cache)
    print(f"source_dataset 不在 meta_cache 中的记录数: {missing_meta.sum()}")
    if missing_meta.any():
        print("  缺失示例:", df_phase3.loc[has_source].loc[missing_meta, "source_dataset"].unique()[:5])
# 检查同 (target, source) 组合的 diff 是否一致
group_check = df_phase3.loc[has_source].groupby(["target_dataset_id", "source_dataset"])[["diff_nr_inst"]].nunique()
multi_diff = (group_check > 1).sum().sum()
print(f"同 (target,source) 组合内 diff_nr_inst 不一致的组数: {multi_diff} (应为0)")
# 每个 target_dataset 平均约有多少 source records
recs_per_target = df_phase3.loc[has_source].groupby("target_dataset_id").size()
print(f"每 target_dataset 有 source 的记录数: 均值={recs_per_target.mean():.1f}, 范围=[{recs_per_target.min()}, {recs_per_target.max()}]")
print("验证完成")


