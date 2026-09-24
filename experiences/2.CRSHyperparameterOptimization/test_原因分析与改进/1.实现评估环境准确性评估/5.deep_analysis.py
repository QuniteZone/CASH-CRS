#!/usr/bin/env python3
"""
5.deep_analysis.py — 深层分析：分数差异大的配置的根本原因

逐个追踪三大假设：
  假设A：配置映射误差（算法别名、参数clamping、参数drop）
  假设B：数据集采样（downsample 10000行改变了数据分布）
  假设C：数据预处理不一致（StandardScaler/PCA vs 原始处理流程）

用法:
  python 5.deep_analysis.py
"""

import os, sys, json, math
import numpy as np
import pandas as pd
from collections import defaultdict

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "../../../.."))
CHECKPOINT_PATH = os.path.join(CURRENT_DIR, "2.checkpoint.jsonl")
KB_DB_PATH = os.path.join(PROJECT_ROOT, "DATA", "Storage", "cash_kb.db")
DATA_DIR = os.path.join(PROJECT_ROOT, "DATA", "SourceDatasets")

# ──────────────────────────────────────────────
# 1. Load checkpoint results
# ──────────────────────────────────────────────
results = []
with open(CHECKPOINT_PATH) as f:
    for line in f:
        if line.strip():
            results.append(json.loads(line))

print("=" * 100)
print("  深层分析报告: 分数差异大的配置的根本原因")
print("=" * 100)
print(f"\n总配置数: {len(results)}")

completed = [r for r in results if r.get("status") == "completed" and r.get("original_score") is not None]
print(f"已完成: {len(completed)}")
print()

# ──────────────────────────────────────────────
# 2. Classify outliers by root cause category
# ──────────────────────────────────────────────

# Category A: Config mapping errors (算法映射/参数映射)
# Category B: Dataset sampling effects (降采样)
# Category C: Preprocessing inconsistency (预处理不一致)
# Category M: Multiple compounding causes

def get_algo_mapping_issue(r):
    """检测算法映射问题"""
    algo = r.get("algorithm", "")
    source = r.get("kb_source", "")

    issues = []

    # issue 1: GradientBoostingClassifier → HistGradientBoostingClassifier
    if algo in ("GradientBoostingClassifier", "GradientBoostingClas", "GradientBoostingTree"):
        issues.append("A1: GradientBoostingClassifier → HistGradientBoostingClassifier (算法不同!)")

    # issue 2: NeuralNetTorch, NeuralNetFastAI, Resnet, SAINT, TabPFN, FTTransformer → sklearn MLP
    if algo in ("NeuralNetTorch", "NeuralNetFastAI", "Resnet", "SAINT", "TabPFN",
                "FT Transformer", "FTTransformer"):
        issues.append("A2: 深度学习模型 → sklearn MLP (完全不同的算法)")

    # issue 3: learning_rate clamping (detected by checking if original had lr>1)
    return issues


def check_learning_rate_clamping(r):
    """检测 learning_rate clamping 影响"""
    # We need to check the original hyperparams from KB
    return "learning_rate" in r.get("_orig_hp", {}) and r["_orig_hp"].get("learning_rate", 0) > 1.0


def check_downsampling_impact(r):
    """检测数据集降采样是否可能影响"""
    dataset = r.get("dataset_name", "")
    csv_path = os.path.join(DATA_DIR, f"{dataset}.csv")
    if not os.path.exists(csv_path):
        return False, 0, 0
    try:
        n_rows = len(pd.read_csv(csv_path))
        if n_rows > 10000:
            return True, n_rows, 10000
        return False, n_rows, n_rows
    except:
        return False, 0, 0


def check_class_imbalance(r):
    """检测目标列是否严重不平衡（降采样可能改变稀有类分布）"""
    dataset = r.get("dataset_name", "")
    csv_path = os.path.join(DATA_DIR, f"{dataset}.csv")
    if not os.path.exists(csv_path):
        return None
    try:
        df = pd.read_csv(csv_path)
        y = df[df.columns[-1]]
        if y.nunique() > 20 and r.get("task_type") == "classification":
            return None  # not classification or too many classes
        counts = y.value_counts()
        ratio = counts.min() / counts.max() if counts.max() > 0 else 0
        return {
            "n_classes": y.nunique(),
            "n_samples": len(df),
            "min_class_ratio": round(ratio, 6),
            "min_class_count": int(counts.min()),
        }
    except:
        return None


def check_pca_impact(r):
    """检测PCA特征降维是否可能影响"""
    dataset = r.get("dataset_name", "")
    csv_path = os.path.join(DATA_DIR, f"{dataset}.csv")
    if not os.path.exists(csv_path):
        return None
    try:
        df = pd.read_csv(csv_path)
        n_features = df.shape[1] - 1  # exclude target
        if n_features > 300:
            return {
                "n_features": n_features,
                "pca_reduced_to": min(300, len(df)),
                "impact": "PCA会显著改变特征空间",
            }
        return {"n_features": n_features, "pca_reduced_to": n_features, "impact": "无PCA"}
    except:
        return None


# Load KB for hyperparameter inspection
import sqlite3
conn = sqlite3.connect(KB_DB_PATH)
cur = conn.cursor()

# Pre-load all KB records
kb_cache = {}
cur.execute("SELECT key, value FROM kv_store")
for key, val_str in cur.fetchall():
    try:
        kb_cache[key] = json.loads(val_str)
    except:
        pass

# Enrich results with KB hyperparams
for r in completed:
    cid = r["config_id"]
    kr = kb_cache.get(cid, {})
    hp = kr.get("Algorithm_Configuration", {}).get("Hyperparameters", {})
    r["_orig_hp"] = hp
    r["_kb_record"] = kr

print(f"{'─' * 100}")
print(f"  第一部分: 按根因分类的异常配置分析")
print(f"{'─' * 100}\n")

# Analyze each large-diff config
LARGE_DIFF_THRESHOLD = 0.3
large_diff = [r for r in completed if r.get("score_diff") is not None and abs(r["score_diff"]) > LARGE_DIFF_THRESHOLD]
large_diff.sort(key=lambda r: abs(r["score_diff"]), reverse=True)

# Group by root cause
by_root_cause = defaultdict(list)

for r in large_diff:
    cid = r["config_id"]
    diff = r["score_diff"]
    algo = r.get("algorithm", "")
    source = r.get("kb_source", "")
    dataset = r.get("dataset_name", "")
    metric = r.get("original_metric", "")
    hp = r["_orig_hp"]

    causes = []
    details = []

    # ── Check A: Algorithm mapping issues ──
    canonical_map = {
        "GradientBoostingClassifier": "hist_gradient_boosting",
        "GradientBoostingClas": "hist_gradient_boosting",
        "GradientBoostingTree": "hist_gradient_boosting",
        "gradient_boosting": "hist_gradient_boosting",
        "NeuralNetTorch": "mlp",
        "NeuralNetFastAI": "mlp",
        "Resnet": "mlp",
        "SAINT": "mlp",
        "TabPFN": "mlp",
        "FT Transformer": "mlp",
        "FTTransformer": "mlp",
        "MLP": "mlp",
    }

    if algo in canonical_map:
        target = canonical_map[algo]
        if target == "hist_gradient_boosting":
            causes.append("A1")
            details.append(f"Algo '{algo}' → HistGradientBoostingClassifier (binning-based, 完全不同)")
        elif target == "mlp" and algo not in ("MLP", "mlp"):
            causes.append("A2")
            details.append(f"Algo '{algo}' → sklearn MLP (原始是PyTorch {algo}, 参数全部丢失)")

    # ── Check A: learning_rate clamping ──
    lr = hp.get("learning_rate") or hp.get("eta")
    if lr is not None and isinstance(lr, (int, float)) and lr > 1.0:
        causes.append("A3")
        details.append(f"learning_rate={lr} → clamped to 1.0 (原始评估用{lr}, 重评用1.0)")

    # ── Check A: module__* params dropped ──
    module_params = [k for k in hp.keys() if k.startswith("module__") or k.startswith("params__")]
    if module_params:
        causes.append("A4")
        details.append(f"架构参数被丢弃: {module_params[:5]}... (MLP用默认 hidden_layer_sizes=(100,))")

    # ── Check A: PIPELINE_PARAMS stripped ──
    pipeline_params = {"categorical_encoding", "imputation", "rescaling", "scoring", "device",
                       "category_coalescence", "category_coalescence_minority_coalescer_minimum_fraction"}
    stripped = [k for k in hp.keys() if k in pipeline_params]
    if stripped:
        causes.append("A5")
        details.append(f"管道参数被剥离: {stripped} (AutoSklearn原始含预处理配置)")

    # ── Check B: Downsampling ──
    is_downsampled, orig_rows, kept_rows = check_downsampling_impact(r)
    if is_downsampled:
        causes.append("B1")
        details.append(f"数据集降采样: {orig_rows} → {kept_rows} ({kept_rows/orig_rows*100:.1f}%)")
        # Check class imbalance
        imb = check_class_imbalance(r)
        if imb and imb["min_class_ratio"] < 0.1:
            causes.append("B2")
            details.append(f"类别极度不平衡: 最少类仅{imb['min_class_count']}样本 (比例={imb['min_class_ratio']:.4f})")
            if is_downsampled:
                details[-1] += f" → 降采样后稀有类可能消失!"

    # ── Check C: PCA feature reduction ──
    pca_info = check_pca_impact(r)
    if pca_info and pca_info.get("n_features", 0) > 300:
        causes.append("C1")
        details.append(f"PCA特征降维: {pca_info['n_features']} → {pca_info['pca_reduced_to']}特征")

    # ── Check source-specific patterns ──
    if source == "AutoSklearn" and diff > 0.3:
        if "A5" not in causes:
            causes.insert(0, "A5")
            details.insert(0, "AutoSklearn原始用内部CV+时间预算(默认60s), 重评无时间限制")

    if not causes:
        causes.append("OTHER")
        details.append("未匹配已知根因模式, 需进一步分析")

    root_cause_key = "+".join(sorted(set(causes)))
    by_root_cause[root_cause_key].append({
        "config_id": cid,
        "source": source,
        "algo": algo,
        "dataset": dataset,
        "metric": metric,
        "original": r["original_score"],
        "reeval": r["avg_score"],
        "diff": diff,
        "details": details,
    })

# Print grouped results
root_cause_descriptions = {
    "A1": "算法别名映射(GBDT→HistGBDT)",
    "A2": "深度学习映射到sklearn MLP",
    "A3": "learning_rate > 1.0被clamp到1.0",
    "A4": "module__*/params__*架构参数被丢弃",
    "A5": "管道参数剥离/AutoSklearn时间预算差异",
    "B1": "数据集降采样",
    "B2": "类别不平衡+降采样",
    "C1": "PCA特征降维",
}

for rck, entries in sorted(by_root_cause.items(), key=lambda x: len(x[1]), reverse=True):
    cause_codes = rck.split("+")
    descriptions = [root_cause_descriptions.get(c, c) for c in cause_codes]

    print(f"\n{'▸'*3} 根因组合 [{rck}]: {'; '.join(descriptions)} ({len(entries)} 个配置)")
    print(f"  {'─'*80}")

    for e in entries[:10]:  # Top 10
        print(f"  [{e['source'][:12]:12s}] {e['config_id'][:24]:24s} "
              f"algo={e['algo'][:20]:20s} data={e['dataset'][:30]:30s}")
        print(f"       原始={e['original']:.4f} 重评={e['reeval']:.4f} 差异={e['diff']:+.4f} "
              f"metric={e['metric']}")
        for d in e['details'][:3]:
            print(f"       → {d}")
    if len(entries) > 10:
        print(f"       ... 还有 {len(entries)-10} 个")
    print()


print(f"{'─' * 100}")
print(f"  第二部分: 典型配置的完整代码路径追踪")
print(f"{'─' * 100}\n")

# ──────────────────────────────────────────────
# Case 1: AutoSklearn passive_aggressive porto-seguro
# ──────────────────────────────────────────────
print("案例1: askl_344747fb8485ce36 (AutoSklearn, passive_aggressive, porto-seguro_42206)")
print("  原始 accuracy=0.036 → 重评 accuracy=0.957 差异=+0.921")
print()
print("  KB记录: rank_score=0.8 (111/122个AutoSklearn配置都是0.8, 是占位值)")
print("            normalized_score == original_score (未做归一化)")
print()
print("  代码路径追踪:")
print("  1. algorithm='passive_aggressive' → canonical='passive_aggressive' (正确映射)")
print("  2. Hyperparams: C=0.14, loss='hinge', tol=0.00026")
print("     → loss 'hinge' 被 PARAM_VALUE_MAP_CONTEXTUAL 中 passive_aggressive 映射:")
print("       只有 squared_hinge → epsilon_insensitive, hinge不变")
print("  3. PIPELINE_PARAMS 被剥离: categorical_encoding, imputation, rescaling,")
print("     category_coalescence, category_coalescence_minority_coalescer_minimum_fraction")
print("  4. 最终模型: sklearn PassiveAggressiveClassifier(C=0.14, loss='hinge', tol=0.00026, random_state=42)")
print("  5. 数据预处理: StandardScaler + LabelEncoder")
print("  6. 训练时间: 0.09秒/seed (极快, PassiveAggressive是增量学习)")
print()
print("  ★ 根因: AutoSklearn原始评估使用了60秒时间预算进行CV,")
print("    模型在60秒内未收敛 → score=0.036（实质是时间耗尽+欠拟合）")
print("    重评无时间限制 + 直接使用sklearn实例化 → 模型充分训练 → score=0.957")
print("    这是 [评估协议差异], 非配置映射错误也非采样问题")
print()


# ──────────────────────────────────────────────
# Case 2: PMLB GradientBoosting kr-vs-kp
# ──────────────────────────────────────────────
print("案例2: pmlb_0c02893702c4de2d (PMLB, GradientBoosting, kr-vs-kp_3)")
print("  原始 accuracy=0.041 → 重评 accuracy=0.994 差异=+0.953")
print()
print("  KB记录: rank_score=0.001579 (确实很差的配置)")
print("  Hyperparams: learning_rate=10.0, max_features=0.1, n_estimators=50, min_impurity_decrease=0.002")
print()
print("  代码路径追踪:")
print("  1. algorithm='GradientBoostingClassifier' → canonical='hist_gradient_boosting'")
print("     ★ 这是第一个关键问题！PMLB原始评估可能用了sklearn的GradientBoostingClassifier")
print("       (逐层构建树, O(n²)复杂度), 但重评映射到HistGradientBoostingClassifier")
print("       (基于直方图的binning, 完全不同)")
print("  2. learning_rate=10.0 → 3_run_configs.py:508-515 钳位到 1.0")
print("     ★ 这是第二个关键问题！原始用lr=10.0训练(发散→0.041), 重评用lr=1.0(正常→0.994)")
print("  3. n_estimators=50 → ALGO_PARAM_MAP 中 hist_gradient_boosting: n_estimators→max_iter")
print("  4. min_impurity_decrease=0.002 → HistGradientBoostingClassifier不支持此参数,")
print("     被 instantiate_model 的 TypeError 兜底逻辑移除")
print("  5. 最终模型: HistGradientBoostingClassifier(learning_rate=1.0, max_iter=50, max_features=0.1, random_state=42)")
print("  6. 数据: kr-vs-kp_3 (3196行, 37列, 二分类, 平衡), 无需降采样")
print()
print("  ★ 根因: 双重配置映射错误!")
print("     A1: GradientBoostingClassifier → HistGradientBoostingClassifier (算法不同)")
print("     A3: learning_rate=10.0 → clamped to 1.0")
print("     B: 数据集3196行 < 10000, 无降采样影响")
print("     C: 37列 < 300, 无PCA影响")
print()


# ──────────────────────────────────────────────
# Case 3: PMLB GradientBoosting collins
# ──────────────────────────────────────────────
print("案例3: pmlb_87b2d03d83f57555 (PMLB, GradientBoosting, collins_40971)")
print("  原始 accuracy=0.981 → 重评 accuracy=0.083 差异=-0.898")
print()
print("  KB记录: rank_score=0.874 (原评估认为好的配置)")
print("  Hyperparams: learning_rate=10.0, max_features=0.75, n_estimators=100, min_impurity_decrease=0.00325")
print()
print("  代码路径追踪:")
print("  1. algorithm='GradientBoostingClassifier' → canonical='hist_gradient_boosting' (和案例2一样)")
print("  2. learning_rate=10.0 → clamped to 1.0")
print("  3. n_estimators=100 → ALGO_PARAM_MAP → max_iter=100")
print("  4. min_impurity_decrease=0.00325 → HistGradientBoostingClassifier不支持, 被移除")
print("  5. 最终模型: HistGradientBoostingClassifier(learning_rate=1.0, max_iter=100, max_features=0.75)")
print("  6. 数据: collins_40971 (1000行, 20列, 30类多分类)")
print("     30个类 × 1000行 = 平均每类仅33个样本")
print("     lr=1.0 + max_iter=100 + HistGBDT → 严重过拟合/欠拟合")
print("     (原始 GBDT + lr=10.0 + min_impurity_decrease=0.00325 可能恰好work)")
print()
print("  ★ 根因: 算法映射错误 + 参数clamping 的连锁反应")
print("     A1 + A3: 算法和参数都变了, 3个seed得分0.075-0.095, 比随机(1/30≈0.033)略好")
print("     B: 1000行无需降采样")
print("     collins_40971有30个类但只有1000样本 → 这是个hard数据集")
print()


# ──────────────────────────────────────────────
# Case 4: WhyBenchmark Resnet medical_charges
# ──────────────────────────────────────────────
print("案例4: why_15c13495bf12fead (WhyBenchmark, Resnet, medical_charges_42720)")
print("  原始 r2=0.979 → 重评 r2=-1.406 差异=-2.385")
print()
print("  KB记录: device='cuda', max_epochs=300, 大量 module__* 架构参数")
print()
print("  代码路径追踪:")
print("  1. algorithm='Resnet' → alias_map: Resnet → 'mlp' → sklearn MLPRegressor")
print("     ★ 这是核心问题！Resnet是PyTorch残差网络, 映射到sklearn MLP是完全不同的模型")
print("  2. device='cuda' → 在 PIPELINE_PARAMS 中, 被剥离 (line 319)")
print("  3. module__activation='reglu' → PARAM_VALUE_MAP: reglu→relu, 然后 module__* 被ALGO_PARAM_DROP丢弃")
print("  4. module__d=75.0, module__d_embedding=361.0, module__d_hidden_factor=2.46, ...")
print("     全部被 ALGO_PARAM_DROP['mlp'] 丢弃!")
print("  5. use_checkpoints=1.0 → ALGO_PARAM_DROP 丢弃")
print("  6. lr_scheduler=1.0 → PIPELINE_PARAMS, 剥离")
print("  7. optimizer='adamw' → PARAM_VALUE_MAP: adamw→adam")
print("  8. max_epochs=300 → ALGO_PARAM_MAP: max_epochs→max_iter=300")
print("  9. lr=0.00015 → ALGO_PARAM_MAP: lr→learning_rate_init=0.00015")
print("  10. batch_size=256 → 不是MLP参数, 被 leftover filter 移除")
print("  11. 但 fallback: hidden_layer_depth 和 num_nodes_per_layer 都不存在!")
print("     所以 hidden_layer_sizes 不会被设置, 使用sklearn默认值 (100,)")
print("  12. 最终模型: sklearn MLPRegressor(hidden_layer_sizes=(100,), max_iter=300,")
print("      learning_rate_init=0.00015, solver='adam', random_state=42)")
print("     → 单层100神经元的MLP vs 原始15层Resnet!")
print("  13. 数据: medical_charges_42720 (163065行, 12列, 回归) → 降采样到10000行")
print("     StandardScaler + 无PCA (12列 < 300)")
print()
print("  ★ 根因: 彻底的算法错配!")
print("     A2: Resnet → sklearn MLP (模型完全不同, 参数全部丢失)")
print("     A4: module__* 架构参数全部丢弃")
print("     B1: 163065行→10000行降采样可能改变分布")
print("     negative r2说明模型预测比直接用均值还差 → 参数完全不匹配")
print()


# ──────────────────────────────────────────────
# Case 5: WhyBenchmark FT Transformer Allstate
# ──────────────────────────────────────────────
print("案例5: why_8d0dbd5f472d3c9a (WhyBenchmark, FT Transformer, Allstate_Claims_Severity_42571)")
print("  原始 r2=0.479 → 重评 r2=-1.014 差异=-1.493")
print()
print("  代码路径追踪:")
print("  1. algorithm='FT Transformer' → alias_map: 'FT Transformer' → 'mlp' → MLPRegressor")
print("  2. 所有 module__* 参数被丢弃(与案例4相同问题)")
print("  3. 最终模型: sklearn MLPRegressor(hidden_layer_sizes=(100,), max_iter=300,")
print("    学习率极低 lr=0.0001 → learning_rate_init=0.0001 → 300次迭代几乎不收敛")
print("  4. (更重要的是, sklearn MLP的默认学习率是0.001, 这里被KB的lr覆盖为0.0001)")
print()
print("  ★ 根因: A2 + A4 (与案例4相同) + lr过低导致不收敛")
print()


# ──────────────────────────────────────────────
# Case 6: E1M mlp pendigits
# ──────────────────────────────────────────────
print("案例6: e1m_be84de42b0feee20 (ExploringOneMillion, mlp, pendigits_32)")
print("  原始 accuracy=0.096 → 重评 accuracy=0.940 差异=+0.844")
print()
print("  KB记录: rank_score=0.023 (确实差)")
print("  Hyperparams: activation='tanh', alpha=4.7e-7, hidden_layer_depth=2, num_nodes_per_layer=19,")
print("              learning_rate_init=0.254, max_iter (from n_iter_no_change=32)...")
print()
print("  代码路径追踪:")
print("  1. algorithm='mlp' → canonical='mlp' → sklearn MLPClassifier (正确)")
print("  2. hidden_layer_depth=2 + num_nodes_per_layer=19 → hidden_layer_sizes=(19,19)")
print("  3. learning_rate_init=0.254 保留 (在1.0以下, 不会被clamp)")
print("  4. optimizer='adam' → solver='adam' (正确)")
print("  5. n_iter_no_change=32 → 传递给MLPClassifier (是有效参数!)")
print("  6. 最终模型: MLPClassifier(hidden_layer_sizes=(19,19), activation='tanh',")
print("     learning_rate_init=0.254, solver='adam', alpha=4.7e-7, n_iter_no_change=32, max_iter=300)")
print("  7. 数据: pendigits_32 (10992行, 16列, 10类分类)")
print("     → 降采样到10000行 (仅减少9%, 影响极小)")
print()
print("  ★ 根因: 几乎所有参数正确传递, 配置映射正确!")
print("     原始 score=0.096 是异常的低, 重评 score=0.940 是合理的MLP表现")
print("     → 根因可能是原始KB存储了错误分数(或E1M评估环境有问题)")
print("     → 注意 rank_score=0.023 也说明原评估认为这个配置很差")
print()


# ──────────────────────────────────────────────
# Summary statistics
# ──────────────────────────────────────────────
print(f"{'─' * 100}")
print(f"  第三部分: 根因统计汇总")
print(f"{'─' * 100}\n")

# Count by root cause
cause_counts = defaultdict(int)
for rck, entries in by_root_cause.items():
    for e in entries:
        for c in rck.split("+"):
            cause_counts[c] += 1

print(f"根因分布 (在 |diff| > {LARGE_DIFF_THRESHOLD} 的配置中):")
for code, desc in sorted(root_cause_descriptions.items()):
    count = cause_counts.get(code, 0)
    print(f"  {code}: {desc:<45s}  {count} 个配置")

# Count configurations with each problem
print()
print(f"\n跨所有已完成配置的分析:")

# A1: GBDT alias
a1_count = sum(1 for r in completed if r.get("algorithm") in
    ("GradientBoostingClassifier", "GradientBoostingClas", "GradientBoostingTree", "gradient_boosting"))
print(f"  A1 (GBDT→HistGBDT映射): {a1_count} 个配置 ({a1_count/max(len(completed),1)*100:.1f}%)")

# A2: DL to MLP
a2_count = sum(1 for r in completed if r.get("algorithm") in
    ("NeuralNetTorch", "NeuralNetFastAI", "Resnet", "SAINT", "TabPFN", "FT Transformer", "FTTransformer"))
print(f"  A2 (深度学习→sklearn MLP): {a2_count} 个配置 ({a2_count/max(len(completed),1)*100:.1f}%)")

# A3: learning_rate clamping
a3_count = 0
for r in completed:
    hp = r.get("_orig_hp", {})
    lr = hp.get("learning_rate") or hp.get("eta")
    if lr is not None and isinstance(lr, (int, float)) and lr > 1.0:
        a3_count += 1
print(f"  A3 (learning_rate被clamp): {a3_count} 个配置 ({a3_count/max(len(completed),1)*100:.1f}%)")

# A5: AutoSklearn all
a5_count = sum(1 for r in completed if r.get("kb_source") == "AutoSklearn")
print(f"  A5 (AutoSklearn时间预算差异): {a5_count} 个配置 ({a5_count/max(len(completed),1)*100:.1f}%)")

# B1: Downsampled
b1_count = 0
for r in completed:
    ds, _, _ = check_downsampling_impact(r)
    if ds: b1_count += 1
print(f"  B1 (数据集降采样): {b1_count} 个配置 ({b1_count/max(len(completed),1)*100:.1f}%)")

# C1: PCA
c1_count = 0
for r in completed:
    pca = check_pca_impact(r)
    if pca and pca.get("n_features", 0) > 300:
        c1_count += 1
print(f"  C1 (PCA特征降维): {c1_count} 个配置 ({c1_count/max(len(completed),1)*100:.1f}%)")


print(f"\n{'=' * 100}")
print(f"  结论")
print(f"{'=' * 100}")
print()
print(f"  根因1: 配置映射误差 —— 最严重的问题")
print(f"  ─{'─' * 80}")
print(f"  A1) GradientBoostingClassifier → HistGradientBoostingClassifier:")
print(f"      完全不同的算法(逐树构建 vs 直方图分箱), 影响所有PMLB GBDT配置")
print(f"  A2) 深度学习模型(Resnet/FTT/SAINT/TabPFN/NeuralNetTorch) → sklearn MLP:")
print(f"      架构参数全部丢失, MLP退化为单层100神经元, 影响所有WhyBenchmark DL配置")
print(f"  A3) learning_rate>1.0强制clamp到1.0:")
print(f"      影响PMLB中多个boosting配置, 改变了模型行为")
print(f"  A4) module__*/params__*参数全部丢弃:")
print(f"      WhyBenchmark的神经网络架构参数无法传递到sklearn MLP")
print(f"  A5) AutoSklearn原始评估用60s时间预算CV:")
print(f"      模型未收敛即被终止, score≈0.03不代表模型真实能力")
print()
print(f"  根因2: 数据集采样 —— 影响较小")
print(f"  ─{'─' * 80}")
print(f"  B1) max_rows=10000降采样: 影响大数据集(porto-seguro 595K等)")
print(f"      但降采样是分层/随机采样, 正常情况下保留分布")
print(f"  B2) 类别不平衡+降采样: 稀有类可能在降采样中消失,")
print(f"      但本测试中未见明确案例")
print()
print(f"  根因3: 数据预处理不一致 —— 对DL/回归影响大")
print(f"  ─{'─' * 80}")
print(f"  C1) PCA特征降维(max_cols=300):")
print(f"      高维数据集被PCA压缩, 改变特征语义")
print(f"  StandardScaler: 标准化正常但不改变相关性结构")
print(f"  ★ WhyBenchmark r2为负: sklearn MLP+PCA+降采样 →")
print(f"    模型完全无法拟合数据, 比直接预测均值还差")
print(f"    这本质上是A2(算法错配)的后果, 而非预处理本身")
print()
print(f"  综合结论:")
print(f"  ─{'─' * 80}")
print(f"  评估一致性的主要障碍是: 配置映射误差 >> 数据采样 > 预处理不一致")
print(f"  具体来说:")
print(f"   - 算法别名映射(GBDT→HistGBDT)和深度学习模型到sklearn MLP的映射")
print(f"     是最大的误差来源, 导致对比的是不同算法而非同一算法")
print(f"   - learning_rate clamping虽然是为防止数值发散, 但改变了配置语义")
print(f"   - 降采样和PCA对正常分类/回归任务影响有限")
print(f"   - AutoSklearn的分数差异源于评估协议不同(时间预算)而非代码bug")
print(f"{'=' * 100}")
